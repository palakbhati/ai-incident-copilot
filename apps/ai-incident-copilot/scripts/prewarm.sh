#!/usr/bin/env bash
# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: Mistral API instead of Ollama; Oracle container step removed.
#
# Idempotent prewarm — run ~30 s before pressing record.
# One throwaway /diagnose call warms the Python agent path: MiniLM model load,
# langgraph compile, PostgreSQL connection pool, and the Mistral API client.
#
# Safe to re-run. Exits non-zero only on a real failure (a missing dep / dead service),
# never on a cache-already-warm condition. Note: this uses Mistral API requests.

set -euo pipefail

API_URL="${COPILOT_API_URL:-http://127.0.0.1:8000}"

echo "[prewarm] agent graph (MiniLM + langgraph + Postgres pool + Mistral client)"
# A throwaway POST that exercises every cold-cacheable thing in the agent path.
http_code=$(curl -sS -o /tmp/prewarm_diag.json -w "%{http_code}" \
    -X POST "$API_URL/diagnose" \
    -H "Content-Type: application/json" \
    -d '{"query":"warm"}')
if [ "$http_code" != "200" ]; then
    echo "[prewarm] /diagnose returned $http_code (is uvicorn up at $API_URL?)" >&2
    cat /tmp/prewarm_diag.json >&2 || true
    exit 1
fi
echo "  ok"

echo "[prewarm] done."
