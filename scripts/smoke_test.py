"""Smoke test: prove the venv can reach PostgreSQL and that pgvector is installed.

Run from the repo root with the venv active:
    python scripts/smoke_test.py
"""
import os
import sys

import psycopg

DSN = os.environ.get("DATABASE_URL", "postgresql://copilot:copilot@localhost:5433/copilot")

with psycopg.connect(DSN) as conn:
    print(f"psycopg  {psycopg.__version__}")

    with conn.cursor() as cur:
        cur.execute("SHOW server_version")
        print("postgres:", cur.fetchone()[0])

        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        row = cur.fetchone()
        if row is None:
            print("pgvector: not installed — run `python -m copilot.db.init_db`")
            sys.exit(1)
        print("pgvector:", row[0])

print("OK")
