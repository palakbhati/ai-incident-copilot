# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: PostgreSQL + pgvector instead of Oracle 26ai.
# Modified by palak: pool checks connections on checkout (Neon closes idle ones).
"""PostgreSQL connection helpers — psycopg 3 pool with pgvector types registered."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

load_dotenv()


def _configure(conn: psycopg.Connection) -> None:
    # Needs the `vector` extension to exist — run `python -m copilot.db.init_db` first.
    register_vector(conn)
    # register_vector queries the catalog; the pool rejects connections that
    # configure() leaves inside a transaction.
    conn.commit()


@lru_cache(maxsize=1)
def get_pool() -> ConnectionPool:
    return ConnectionPool(
        conninfo=os.environ["DATABASE_URL"],
        min_size=1,
        max_size=4,
        configure=_configure,
        # Test each connection before handing it out: Neon suspends idle computes and
        # closes their connections, which would otherwise surface as a failed request.
        check=ConnectionPool.check_connection,
        open=True,
    )


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    # Commits on clean exit, rolls back on exception, then returns to the pool.
    with get_pool().connection() as conn:
        yield conn
