"""Apply schema.sql to the database at DATABASE_URL.

Uses a plain connection (not the pool in connection.py), because the pool's
configure callback calls pgvector's register_vector, which fails until the
`vector` extension exists.

Creates the `vector` extension, then drops and recreates the tables. Works against
any PostgreSQL with pgvector, including Neon: put sslmode=require in DATABASE_URL.

Usage:
    python -m copilot.db.init_db
    DATABASE_URL='postgresql://...neon.tech/neondb?sslmode=require' python -m copilot.db.init_db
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
        target = f"{conn.info.host}/{conn.info.dbname}"
    print(f"[init_db] applied {SCHEMA_PATH.name} to {target}")


if __name__ == "__main__":
    main()
