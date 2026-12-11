"""Apply schema.sql to the database at DATABASE_URL.

Uses a plain connection (not the pool in connection.py), because the pool's
configure callback calls pgvector's register_vector, which fails until the
`vector` extension exists.

Usage:
    python -m copilot.db.init_db
"""

from __future__ import annotations

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def main() -> None:
    load_dotenv()
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        # No parameters, so psycopg sends the whole script as one simple query.
        conn.execute(SCHEMA_PATH.read_text())
    print(f"[init_db] applied {SCHEMA_PATH.name}")


if __name__ == "__main__":
    main()
