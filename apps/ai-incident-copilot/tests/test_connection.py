"""db/connection.py: conninfo building and DB_USE_POOL routing.

The unit tests stub psycopg and the pool. The requires_db test at the end opens a
real connection to DATABASE_URL.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from copilot.db import connection as db

NEON_URL = (
    "postgresql://neondb_owner:pw@ep-x-y.us-east-2.aws.neon.tech/neondb"
    "?sslmode=require&channel_binding=require"
)


def test_conninfo_adds_connect_timeout_and_keeps_query_params(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", NEON_URL)
    params = conninfo_to_dict(db.conninfo())
    assert params["connect_timeout"] == "10"
    assert params["sslmode"] == "require"
    assert params["channel_binding"] == "require"
    assert params["host"] == "ep-x-y.us-east-2.aws.neon.tech"
    assert params["dbname"] == "neondb"
    assert params["user"] == "neondb_owner"
    assert params["password"] == "pw"


def test_conninfo_without_query_params(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://copilot:copilot@localhost:5433/copilot")
    params = conninfo_to_dict(db.conninfo())
    assert params["connect_timeout"] == "10"
    assert params["port"] == "5433"


def test_conninfo_keeps_a_connect_timeout_already_in_the_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", NEON_URL + "&connect_timeout=3")
    assert conninfo_to_dict(db.conninfo())["connect_timeout"] == "3"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), ("false", False), ("", False), ("0", False),
     ("true", True), ("TRUE", True), ("1", True), ("yes", True)],
)
def test_use_pool(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("DB_USE_POOL", raising=False)
    else:
        monkeypatch.setenv("DB_USE_POOL", value)
    assert db.use_pool() is expected


class _FakeConn:
    def __init__(self):
        self.closed = False
        self.committed = False
        self.rolled_back = False
        self.info = type("Info", (), {"host": "fakehost"})()

    def commit(self):
        self.committed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.committed = True
        else:
            self.rolled_back = True
        self.closed = True


@pytest.fixture
def direct(monkeypatch):
    """DB_USE_POOL unset; psycopg.connect and register_vector stubbed."""
    monkeypatch.delenv("DB_USE_POOL", raising=False)
    monkeypatch.setenv("DATABASE_URL", NEON_URL)
    calls: dict = {"registered": []}

    def fake_connect(conninfo, **kwargs):
        calls["conninfo"] = conninfo
        calls["kwargs"] = kwargs
        calls["conn"] = _FakeConn()
        return calls["conn"]

    def no_pool():
        raise AssertionError("the pool must not be used when DB_USE_POOL is false")

    monkeypatch.setattr(db.psycopg, "connect", fake_connect)
    monkeypatch.setattr(db, "register_vector", calls["registered"].append)
    monkeypatch.setattr(db, "get_pool", no_pool)
    return calls


def test_direct_connection_per_call(direct):
    with db.connection() as conn:
        assert conn is direct["conn"]
        assert not conn.closed
    assert direct["kwargs"] == {"row_factory": dict_row}
    params = conninfo_to_dict(direct["conninfo"])
    assert params["connect_timeout"] == "10"
    assert params["channel_binding"] == "require"
    assert direct["registered"] == [conn]
    assert conn.closed and conn.committed and not conn.rolled_back


def test_direct_connection_rolls_back_and_closes_on_error(direct):
    with pytest.raises(RuntimeError), db.connection():
        raise RuntimeError("boom")
    conn = direct["conn"]
    assert conn.closed and conn.rolled_back


def test_pool_used_when_enabled(monkeypatch):
    monkeypatch.setenv("DB_USE_POOL", "true")
    pooled = _FakeConn()

    class FakePool:
        @contextmanager
        def connection(self):
            yield pooled

    monkeypatch.setattr(db, "get_pool", FakePool)

    def no_connect(*a, **k):
        raise AssertionError("no direct connection when DB_USE_POOL is true")

    monkeypatch.setattr(db.psycopg, "connect", no_connect)
    with db.connection() as conn:
        assert conn is pooled


@pytest.mark.requires_db
def test_real_direct_connection_returns_dict_rows_with_vectors(monkeypatch):
    monkeypatch.delenv("DB_USE_POOL", raising=False)
    import numpy as np

    with db.connection() as conn:
        row = conn.execute(
            "SELECT 1 AS one, %s::vector AS v", (np.array([1, 2, 3], dtype=np.float32),),
        ).fetchone()
    assert row["one"] == 1
    v = row["v"]  # pgvector.Vector (or ndarray, in older pgvector), so the type is registered
    assert list(v.to_list() if hasattr(v, "to_list") else v) == [1.0, 2.0, 3.0]
    assert conn.closed
