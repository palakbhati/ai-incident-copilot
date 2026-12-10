#!/usr/bin/env bash
# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: PostgreSQL + pgvector instead of Oracle 26ai.
#
# Idempotent: start the PostgreSQL + pgvector container from docker-compose.yml,
# wait until it accepts TCP connections, then apply schema.sql via init_db.
# Safe to re-run — note that init_db drops and recreates the tables.

set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

echo "[setup_db] starting service 'db' (pgvector/pgvector:pg17)"
docker compose up -d db

echo "[setup_db] waiting for pg_isready..."
# -h 127.0.0.1: the image's first-start init server listens only on the unix
# socket, so probing TCP avoids reporting "ready" before init has finished.
MAX_WAIT_S="${MAX_WAIT_S:-120}"
deadline=$(( $(date +%s) + MAX_WAIT_S ))
until docker compose exec -T db pg_isready -h 127.0.0.1 -U copilot -d copilot >/dev/null 2>&1; do
    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo "[setup_db] timed out after ${MAX_WAIT_S}s waiting for PostgreSQL" >&2
        echo "[setup_db] last 20 log lines:" >&2
        docker compose logs --tail 20 db >&2 || true
        exit 1
    fi
    sleep 2
done

# init_db reads DATABASE_URL (it also loads .env). Fall back to the compose
# defaults only when neither the environment nor a .env file provides one.
if [ -z "${DATABASE_URL:-}" ] && [ ! -f .env ]; then
    export DATABASE_URL="postgresql://copilot:copilot@localhost:5433/copilot"
fi

echo "[setup_db] applying schema"
PYTHONPATH="$APP_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON:-python}" -m copilot.db.init_db

echo "[setup_db] ready — postgresql://copilot@localhost:5433/copilot"
