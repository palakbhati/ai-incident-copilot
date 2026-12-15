# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: PostgreSQL + pgvector instead of Oracle 26ai.
# Modified by palak: pool checks connections on checkout (Neon closes idle ones).
# Modified by palak: direct connection per call by default (DB_USE_POOL), connect_timeout,
#   dict rows, connect-time logging.
"""PostgreSQL connection helpers, with pgvector types registered and rows as dicts.

DB_USE_POOL picks how connection() gets a connection:

- "false" (default): a new connection per call, closed on exit. Use this on Cloud Run.
  Cloud Run throttles CPU between requests, which freezes psycopg_pool's background
  threads, and Neon closes idle connections when it scales to zero; together they leave
  the pool unable to hand out a connection (PoolTimeout, with no connection error logged).
- "true": a psycopg_pool ConnectionPool shared by the process. For a long-running
  process with CPU always allocated.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

load_dotenv()

log = logging.getLogger(__name__)

CONNECT_TIMEOUT_S = 10


def use_pool() -> bool:
    return os.environ.get("DB_USE_POOL", "false").strip().lower() in {"1", "true", "yes", "on"}


def conninfo() -> str:
    """DATABASE_URL with connect_timeout=10 added, unless the URL already sets one.

    The URL is parsed into its parameters, so query parameters it already has
    (sslmode, channel_binding, ...) are kept.
    """
    params = conninfo_to_dict(os.environ["DATABASE_URL"])
    params.setdefault("connect_timeout", str(CONNECT_TIMEOUT_S))
    return make_conninfo(**params)


def _configure(conn: psycopg.Connection) -> None:
    # Needs the `vector` extension to exist — run `python -m copilot.db.init_db` first.
    register_vector(conn)
    # register_vector queries the catalog; the pool rejects connections that
    # configure() leaves inside a transaction.
    conn.commit()


@lru_cache(maxsize=1)
def get_pool() -> ConnectionPool:
    return ConnectionPool(
        conninfo=conninfo(),
        min_size=1,
        max_size=4,
        kwargs={"row_factory": dict_row},
        configure=_configure,
        # Test each connection before handing it out: Neon suspends idle computes and
        # closes their connections, which would otherwise surface as a failed request.
        check=ConnectionPool.check_connection,
        open=True,
    )


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    """A connection with dict rows. Commits on clean exit, rolls back on exception."""
    start = time.perf_counter()
    if use_pool():
        with get_pool().connection() as conn:
            log.info("db.connect mode=pool duration=%.3fs", time.perf_counter() - start)
            yield conn
        return

    try:
        conn = psycopg.connect(conninfo(), row_factory=dict_row)
    except Exception:
        log.warning("db.connect mode=direct failed after %.3fs", time.perf_counter() - start)
        raise
    # psycopg's context manager commits or rolls back, then closes.
    with conn:
        _configure(conn)
        log.info(
            "db.connect mode=direct host=%s duration=%.3fs",
            conn.info.host, time.perf_counter() - start,
        )
        yield conn
