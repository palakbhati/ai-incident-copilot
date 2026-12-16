<div align="center">

# AI Incident Copilot

**Your on-call assistant, grounded in your team's own incident history.**

A Retrieval-Augmented Generation agent that turns a 3 AM page into a cited answer:
the closest past incident, the runbook the team followed last time, and the on-call handle to wake up next.
Vector search runs in PostgreSQL + pgvector on your machine, embeddings are computed locally,
and the answer is written by a hosted LLM: Google Gemini by default, Mistral as an option.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776ab.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PostgreSQL 17 + pgvector](https://img.shields.io/badge/PostgreSQL%2017-pgvector-4169e1.svg?style=flat-square&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![LangChain](https://img.shields.io/badge/LangChain-1.x-1c3c3c.svg?style=flat-square)](https://python.langchain.com/)
[![Gemini API](https://img.shields.io/badge/LLM-Gemini%20API-8e75b2.svg?style=flat-square&logo=googlegemini&logoColor=white)](https://ai.google.dev/gemini-api/docs)
[![Mistral API](https://img.shields.io/badge/optional-Mistral%20API-fa520f.svg?style=flat-square)](https://docs.mistral.ai/)
[![License: UPL](https://img.shields.io/badge/license-UPL--1.0-2ea44f.svg?style=flat-square)](https://oss.oracle.com/licenses/upl/)

</div>

> This is a modified version of [rahulwagh/ai-incident-copilot](https://github.com/rahulwagh/ai-incident-copilot).
> See [Changes from the original](#changes-from-the-original).

---

## Why This Exists

It's 3 AM. PagerDuty fires.

> *payment-service p99 latency spiked to 8s, started 14:32 UTC, only us-east*

You don't want to start from scratch. You want your on-call assistant to immediately ask:
*"have we seen something like this before, and is there a runbook that already covers it?"*

The catch: past incidents and runbooks almost never use the same words as your new alert.
A `LIKE '%checkout%'` query finds nothing. Keyword search hits the wall.

This project replaces keyword search with **vector search** in **PostgreSQL + pgvector**,
so structured filters (service, region, category) and semantic similarity live in the
*same* SQL query. A **LangChain agent** drives an LLM through four tools over that data
and writes the answer, citing the incidents and runbooks it used.

---

## What It Does

You type a free-text alert. The agent grounds itself in your team's history,
not the public internet, and writes back a cited answer.

This is a **real run** with `gemini-4-hydrogen` for the alert above, as returned by
`POST /diagnose`. The answer is Markdown, shown here rendered, as the UI displays it:

> **Likely Cause:** Based on past single-region latency incident **incident_id 8** (`payment-service` latency in `us-east`), a regional p99 spike like this is typically caused by thread-pool saturation, exhausted downstream connection pools (p99 spikes with flat CPU), or GC heap pressure (>500ms pauses).
>
> **Next Steps** (from runbooks **Diagnose p99 latency spike (single-region)** and **Tune connection pools for downstream services**):
> 1. Confirm the spike is isolated to `us-east` using the per-region latency dashboard, then check thread-pool saturation, downstream connection-pool metrics, and GC pause times (>500ms correlated with recent deploys).
> 2. If a downstream dependency is the bottleneck, double its client connection pool size in steps (observing for 5 minutes between increases) and add a fast-fail threshold above your p99 SLO.
> 3. Perform a rolling restart of affected pods in `us-east` to clear any stuck connections.
> 4. Once mitigated, persist any connection pool changes in `deploy.yaml` and the runbook.
>
> **Who to Page:** Page **payments-core** via **@payments-oncall** (tier 0 owner of `payment-service`).

The tool calls the agent made in that run, in order:

```json
[
  {"name": "find_similar_incidents_filtered", "args": {"service_name": "payment-service", "category": "latency", "query": "p99 latency spiked to 8s", "region": "us-east"}},
  {"name": "get_service_owner", "args": {"service_name": "payment-service"}},
  {"name": "get_runbooks_for_incident", "args": {"incident_id": 8}}
]
```

It pulled the service, category and region out of the alert for a filtered vector search,
looked up the service owner, fetched the runbooks linked to the closest past incident, and
cited every fact it used. Wording and tool order can differ between runs and models.

---

<details>
<summary><b>Table of Contents</b></summary>

- [Architecture](#architecture)
- [The Stack](#the-stack)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [Project Layout](#project-layout)
- [Sample Queries](#sample-queries)
- [Configuration](#configuration)
- [API](#api)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Changes from the original](#changes-from-the-original)
- [License](#license)

</details>

---

## Architecture

```text
  user (browser)
        |
        v
  +---------------------------------+
  |  Streamlit UI          :8501    |
  +---------------------------------+
        |  HTTP
        v
  +---------------------------------+
  |  FastAPI  /diagnose    :8000    |
  |           /health(z)            |
  +---------------------------------+
        |  invoke
        v
  +-------------------------------------------------+
  |  LangChain agent (create_agent, ReAct loop)     |------ HTTPS ------ Gemini API (default)
  |                                                 |                    or Mistral API,
  |  tools:                                         |                    chosen by LLM_PROVIDER
  |    find_similar_incidents                       |
  |    find_similar_incidents_filtered              |
  |    get_runbooks_for_incident                    |
  |    get_service_owner                            |
  |                                                 |
  |  query embedding: MiniLM via fastembed          |
  |  (ONNX Runtime, runs locally, 384 dims)         |
  +-------------------------------------------------+
        |  SQL (psycopg 3 pool)
        v
  +-------------------------------------------------+
  |  PostgreSQL 17 + pgvector  (Docker)   :5433     |
  |                                                 |
  |  incidents.embedding   vector(384) + HNSW       |
  |  runbooks.embedding    vector(384) + HNSW       |
  |  services              relational metadata      |
  |  incident_runbooks     join table               |
  +-------------------------------------------------+
```

Everything except the LLM runs on your machine. The LLM call goes over the internet to
the selected provider, so the prompt (your alert text plus the retrieved incidents and
runbooks) is sent to that provider.

---

## The Stack

| Layer        | Tool                                    | Role in this project                                                 |
| ------------ | --------------------------------------- | -------------------------------------------------------------------- |
| Database     | **PostgreSQL 17 + pgvector**            | Vector search and relational filters in one SQL query                |
| DB driver    | **psycopg 3** + `psycopg-pool`          | Connection pool; `pgvector.psycopg` adapts numpy arrays to `vector`  |
| Orchestrator | **LangChain** 1.x (`create_agent`)      | Agent loop, tool routing, prompt composition                         |
| LLM          | **Gemini API** (`gemini-4-hydrogen`)    | Default provider, via `langchain-google-genai`                       |
| LLM (option) | **Mistral API** (`mistral-small-latest`)| Alternative provider, via `langchain-mistralai`                      |
| Embeddings   | **fastembed** (ONNX Runtime)            | `all-MiniLM-L6-v2`, 384 dims, computed locally on CPU, no PyTorch    |
| API          | **FastAPI** + **Uvicorn**               | `POST /diagnose`, `GET /health` (alias `GET /healthz`)              |
| UI           | **Streamlit**                           | Browser surface for the demo                                         |

---

## Quick Start

> Prereqs: Docker with Compose v2, Python 3.10+, about 1.5 GB free disk (about 1 GB of
> Python packages, the 486 MB pgvector image and the 87 MB embedding model; no PyTorch),
> and an API key for the LLM provider you use:
> a [Gemini API key](https://aistudio.google.com/apikey) (default) or a
> [Mistral API key](https://console.mistral.ai).

All commands run from `apps/ai-incident-copilot/`, with `PYTHONPATH=src` for the Python modules.
For a longer walkthrough with a check after every step, see
[installation-instructions.md](../../installation-instructions.md).

```bash
cd apps/ai-incident-copilot
```

### 1. Start PostgreSQL + pgvector

```bash
docker compose up -d
docker compose ps          # wait until the "db" service shows (healthy)
```

This starts `pgvector/pgvector:pg17` as the `db` service on `localhost:5433`
(user, password and database are all `copilot`) with data on a named volume.

### 2. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Embeddings run on ONNX Runtime through fastembed, so nothing in `requirements.txt` installs
PyTorch and no GPU is needed.

### 3. Configure

```bash
cp .env.example .env
```

Open `.env` and set `GEMINI_API_KEY`. To use Mistral instead, set `LLM_PROVIDER=mistral`
and `MISTRAL_API_KEY`. Everything else works with the defaults. See [Configuration](#configuration).

### 4. Apply the schema

```bash
PYTHONPATH=src python -m copilot.db.init_db
```

Creates the `vector` extension, then drops and recreates the four tables and their indexes.

`bash scripts/setup_db.sh` does steps 1 and 4 in one go: it runs `docker compose up -d db`,
waits for `pg_isready`, then runs `init_db`.

### 5. Seed the demo data

```bash
PYTHONPATH=src python -m copilot.db.seed
```

Embeds and inserts **50 incidents, 15 runbooks, 20 services and 107 incident-runbook links**,
ending with `[seed] done: 20 services, 50 incidents, 15 runbooks, links built by category.`
The first run downloads the MiniLM ONNX model (87 MB) into fastembed's cache, which is
`/tmp/fastembed_cache` unless `FASTEMBED_CACHE_PATH` is set. `/tmp` is usually cleared on
reboot, so set `FASTEMBED_CACHE_PATH` (for example to `~/.cache/fastembed`) to keep the model.
Re-running is safe: it truncates the tables and starts again from id 1.

### 6. Run it

```bash
# Terminal 1: FastAPI backend
PYTHONPATH=src uvicorn copilot.api.main:app --reload --port 8000

# Terminal 2: Streamlit UI
PYTHONPATH=src streamlit run src/copilot/ui/app.py --server.port 8501
```

Check the backend: `curl -s http://127.0.0.1:8000/healthz` should return
`{"status":"ok","llm_key":true}`. If `llm_key` is `false`, the API key for the
selected provider is missing (the API also logs a warning at startup).

Open <http://localhost:8501>, click a sample query, press **Diagnose**, and watch the agent show its work.

---

## How It Works

There are two distinct flows, and confusing them is the most common RAG misconception.
**Nothing here trains a model.** The LLM's weights never change. The agent puts the right
context into the prompt at query time.

### Ingestion: fill the cabinet

You run this once, or whenever you have new documents.

```mermaid
sequenceDiagram
    autonumber
    participant Docs as Source docs<br/>(incidents, runbooks)
    participant Loader as Loader script<br/>(seed.py)
    participant Embed as Embedding model<br/>(MiniLM, local)
    participant DB as PostgreSQL + pgvector

    Docs->>Loader: read text
    Loader->>Embed: embed(body)
    Embed-->>Loader: vector [0.13, -0.87, ...]
    Loader->>DB: INSERT (text, vector, service, severity, ...)
    Note over DB: HNSW index (vector_cosine_ops)<br/>keeps nearest neighbours fast
```

### Query: pull pages, write the answer

This runs every time someone presses **Diagnose**. The database is never updated here.

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant UI as Streamlit UI
    participant API as FastAPI
    participant Agent as LangChain agent
    participant LLM as Gemini or Mistral API
    participant Embed as Embedding model
    participant DB as PostgreSQL + pgvector

    User->>UI: types alert
    UI->>API: POST /diagnose
    API->>Agent: invoke
    Agent->>LLM: system prompt + question + tool definitions
    LLM-->>Agent: call find_similar_incidents_filtered(...)
    Agent->>Embed: embed(question)
    Agent->>DB: SELECT ... ORDER BY embedding <=> query LIMIT k
    DB-->>Agent: nearest incidents
    Agent->>LLM: tool results
    LLM-->>Agent: call get_runbooks_for_incident / get_service_owner
    Agent->>DB: plain SQL lookups
    Agent->>LLM: tool results
    LLM-->>Agent: cited answer
    Agent-->>API: answer, tool_calls, tool_results
    API-->>UI: JSON
    UI-->>User: answer, tool trace, incidents, runbooks, owner
```

The UI shows every step the agent took: which tool it called, with which arguments,
and what came back, so nothing is hidden behind the answer.

A typical run makes 2 to 4 LLM calls. Each provider has a client-side rate limiter sized
for its free tier: about 0.15 requests per second for Gemini (one call every 6.7 seconds,
so a run takes roughly 15 to 30 seconds) and 0.9 per second for Mistral.

### Why one database instead of two

A common pattern is a relational database for filters plus a separate vector database for
similarity, joined in application code. With pgvector, both happen in one SQL query.
This is the query behind `find_similar_incidents_filtered`:

```sql
SELECT incident_id, service_name, category, region, summary,
       embedding <=> %(v)s AS distance            -- cosine distance (pgvector)
FROM   incidents
WHERE  service_name = %(svc)s                     -- relational filter
  AND  region       = %(reg)s                     -- relational filter
  AND  category     = %(cat)s                     -- relational filter
ORDER BY embedding <=> %(v)s                      -- vector ordering
LIMIT  %(k)s;
```

One transaction, one source of truth, no app-level joins and no two-database sync problem.
Every value is a bound parameter, and `region` and `category` are checked against a whitelist
before the query runs, so text chosen by the LLM never becomes SQL.

---

## Project Layout

```text
apps/ai-incident-copilot/
|-- README.md                   this file (same as the repo-root README)
|-- requirements.txt            Python dependencies
|-- docker-compose.yml          "db" service: pgvector/pgvector:pg17 on port 5433
|-- Dockerfile                  packages the FastAPI app
|-- .env.example                config template (the real .env is gitignored)
|
|-- scripts/
|   |-- setup_db.sh             docker compose up, wait for pg_isready, run init_db
|   `-- prewarm.sh              one throwaway /diagnose call to warm everything up
|
|-- src/copilot/
|   |-- db/
|   |   |-- schema.sql          4 tables, 2 HNSW vector indexes, 3 B-tree indexes
|   |   |-- init_db.py          applies schema.sql (python -m copilot.db.init_db)
|   |   |-- connection.py       psycopg 3 pool, pgvector types registered per connection
|   |   `-- seed.py             50 incidents + 15 runbooks + 20 services
|   |-- rag/
|   |   `-- embedder.py         fastembed wrapper (MiniLM, 384 dims, L2-normalized)
|   |-- agent/
|   |   |-- tools.py            4 @tool functions, each with a plain _impl for tests
|   |   `-- copilot.py          provider selection (Gemini / Mistral), create_agent, system prompt
|   |-- api/main.py             FastAPI: /diagnose, /health, /healthz, LLM error mapping
|   `-- ui/app.py               Streamlit UI
|
`-- tests/
    |-- test_smoke.py           imports + schema sanity (no database needed)
    `-- test_retrieval.py       5 golden retrieval tests (seeded database, no LLM)
```

At the repo root, `scripts/smoke_test.py` checks that Python can reach the database and
prints the PostgreSQL and pgvector versions.

---

## Sample Queries

These three are one-click buttons in the UI.

| Button                              | Query                                                                                    | What the agent typically does                                                                                     |
| ----------------------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| 1. Canonical (payment / us-east)    | `payment-service p99 latency spiked to 8s, started 14:32 UTC, only us-east`              | Pulls service, region and category out of the text, calls `find_similar_incidents_filtered`, then the runbooks and the owner. |
| 2. Auth: JWKS rotation (eu-west)    | `auth-service OIDC login failures spiked after a JWKS rotation in eu-west around 10:00 UTC` | Filtered or plain semantic search lands on auth incidents, then the JWKS cache TTL runbook.                        |
| 3. Ownership: checkout-service      | `Who owns checkout-service and who do I page?`                                           | A single relational tool, `get_service_owner`. No vector search needed.                                          |

For the canonical query, the closest match is the us-east payment-service latency incident
(`incident_id` 8 on a fresh seed, cosine distance about 0.27). The exact tool sequence
depends on the model, so try variations and look at the tool trace.

---

## Configuration

All configuration is environment-driven. Copy `.env.example` to `.env` in
`apps/ai-incident-copilot/` and edit it. The API, the seeder, `init_db` and the UI all load it
(`setup_db.sh` too, through `init_db`).

| Variable           | Default in `.env.example`                                 | Notes                                                                                                   |
| ------------------ | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `DATABASE_URL`     | `postgresql://copilot:copilot@localhost:5433/copilot`     | Required. Matches `docker-compose.yml`.                                                                 |
| `LLM_PROVIDER`     | `gemini`                                                  | `gemini` or `mistral`. Defaults to `gemini` if unset. Any other value makes `/diagnose` fail with a clear error. |
| `GEMINI_API_KEY`   | (empty)                                                   | Required when `LLM_PROVIDER=gemini`. Get one at <https://aistudio.google.com/apikey>.                   |
| `GEMINI_MODEL`     | `gemini-4-hydrogen`                                       | Any Gemini model your key can use.                                                                      |
| `GEMINI_FALLBACK_MODEL` | (empty)                                              | Optional second Gemini model, asked when `GEMINI_MODEL` fails a call with 503, a deadline or 429. |
| `GROQ_API_KEY`     | (empty)                                                   | Optional. Groq becomes the last fallback, after both Gemini models (`LLM_PROVIDER=gemini` only). Get one at <https://console.groq.com/keys>. |
| `GROQ_MODEL`       | `openai/gpt-oss-120b`                                     | Groq model used for the fallback.                                                                       |
| `GEMINI_COOLDOWN_S` | `300`                                                    | Circuit breaker: seconds a Gemini model is skipped after it fails a call (503, deadline, timeout, 429). |
| `MISTRAL_API_KEY`  | (empty)                                                   | Required when `LLM_PROVIDER=mistral`. Get one at <https://console.mistral.ai>.                          |
| `MISTRAL_MODEL`    | `mistral-small-latest`                                    | Any Mistral chat model with tool calling.                                                               |
| `EMBEDDING_MODEL`  | `sentence-transformers/all-MiniLM-L6-v2`                  | A model name fastembed supports. Must produce 384-dim vectors to match the `vector(384)` columns (the embedder raises an error otherwise). Re-seed after changing it. |
| `EMBEDDING_DIM`    | `384`                                                     | Informational only: no code reads it. The dimension is fixed by `schema.sql`.                          |

Only the selected provider's key is needed. The app passes `GEMINI_API_KEY` to the Gemini
client explicitly, so a `GOOGLE_API_KEY` in your shell is not used for requests.

With Gemini, each LLM call goes down a fallback chain: `GEMINI_MODEL`, then
`GEMINI_FALLBACK_MODEL` (if set), then `GROQ_MODEL` (if `GROQ_API_KEY` is set). A call moves to
the next model on `503 UNAVAILABLE`, `DEADLINE_EXCEEDED` or a timeout (after one retry), and
straight away on `429 RESOURCE_EXHAUSTED`.

A circuit breaker keeps later calls from waiting on a failing model: a Gemini model that
fails a call that way is skipped, on its own, for the rest of that run and for
`GEMINI_COOLDOWN_S` (default 300 seconds), and calls go straight to the next model. A 429
that asks to retry after more than 120 seconds means that model's daily quota is used up: it
is skipped for 10 minutes instead. A daily-quota 429 from `GEMINI_MODEL` still tries
`GEMINI_FALLBACK_MODEL` before Groq, since Google counts quotas per model. Each switch is
logged as `llm.fallback from=... to=... reason=...`, each skip as
`llm.skip model=... reason=cooldown until=HH:MM:SS`, and `"model"` in the response (shown in
the UI under the answer) is the model that gave the final answer.

Optional variables that are not in `.env.example`:

| Variable                      | Default                  | Used by                                                      |
| ----------------------------- | ------------------------ | ------------------------------------------------------------ |
| `COPILOT_API_URL`             | `http://127.0.0.1:8000`  | Streamlit UI and `prewarm.sh`: where the FastAPI backend is  |
| `COPILOT_DIAGNOSE_TIMEOUT_S`  | `180`                    | Streamlit UI: HTTP timeout for `/diagnose`                   |
| `API_SHARED_SECRET`           | (unset)                  | API: when set, `POST /diagnose` needs header `X-API-Key` with this value |
| `COPILOT_API_KEY`             | (unset)                  | Streamlit UI: sent as `X-API-Key`; set it to `API_SHARED_SECRET` |
| `FASTEMBED_CACHE_PATH`        | `/tmp/fastembed_cache`   | fastembed: where the embedding model is downloaded and kept  |
| `MAX_WAIT_S`                  | `120`                    | `setup_db.sh`: how long to wait for PostgreSQL               |
| `PYTHON`                      | `python`                 | `setup_db.sh`: interpreter used to run `init_db`             |

The UI reads its settings from `st.secrets` first (Streamlit Community Cloud), then the
environment. For deploying to Neon, Cloud Run and Streamlit Community Cloud, see
[DEPLOY.md](DEPLOY.md).

Model settings that are fixed in `src/copilot/agent/copilot.py`: temperature 0 for both
providers, `max_retries` 2 for Gemini (total attempts, so one retry; 429 is not retried, it
moves to the next model), 3 for Mistral (network errors only) and 2 for Groq (retries after
the first attempt),
and the rate limits described in [How It Works](#how-it-works). Groq has its own limiter, about
0.4 requests per second.

---

## API

| Endpoint          | Response                                                                                                  |
| ----------------- | --------------------------------------------------------------------------------------------------------- |
| `GET /health`     | `{"status": "ok", "llm_key": true}`. `llm_key` is `false` if the selected provider's key is missing.      |
| `GET /healthz`    | Same as `/health`. For local use only: Cloud Run reserves paths ending in `z` and returns its own 404 for them. |
| `POST /diagnose`  | Body `{"query": "..."}`. Needs header `X-API-Key` if `API_SHARED_SECRET` is set. Returns `{"model": ..., "answer": ..., "tool_calls": [...], "tool_results": [...]}`; `model` is the LLM that gave the answer.           |

Errors from `/diagnose` come back as JSON with a `detail` message, which the UI shows as is:

| Status | When                                                                                                         |
| ------ | ------------------------------------------------------------------------------------------------------------ |
| 401    | `API_SHARED_SECRET` is set and the `X-API-Key` header is missing or wrong.                                   |
| 429    | The LLM provider rate-limited the request (HTTP 429, or `RESOURCE_EXHAUSTED` from Gemini) and no fallback model answered. The message says whether the daily Gemini quota or a per-minute limit was hit. `Retry-After` is set when the provider gives one. |
| 502    | Any other error from the LLM API (bad key, unknown model, provider outage) or the API could not be reached. The message names the provider. |
| 500    | Everything else, including a missing API key or an invalid `LLM_PROVIDER`. Check the API logs.               |

---

## Testing

```bash
PYTHONPATH=src pytest                        # all tests; needs the seeded database
PYTHONPATH=src pytest -m "not integration"   # no database needed (smoke tests only)
ruff check --select E4,E7,E9,F src tests     # lint, same rules as CI
```

`test_retrieval.py` has 5 golden tests that call the tools' `_impl` functions directly
against the seeded database. They load the embedding model but never call an LLM, so they
need no API key. The markers `integration` and `requires_db` are not registered in a pytest
config, so pytest prints an "unknown mark" warning for them; it is harmless.

CI (`.github/workflows/ai_incident_copilot_smoke.yml`) starts a `pgvector/pgvector:pg17`
service container, installs the dependencies, runs ruff, `init_db` and the seeder, then runs
pytest with `-m "not requires_llm"`, so any future test that needs an LLM API key is skipped.

---

## Troubleshooting

<details>
<summary><b>Port 5433 is already in use</b></summary>

`docker compose up` fails with `Bind for 0.0.0.0:5433 failed: port is already allocated`.
Find what holds the port:

```bash
docker ps --format '{{.Names}}  {{.Ports}}' | grep 5433
sudo lsof -iTCP:5433 -sTCP:LISTEN          # macOS / Linux, for non-Docker processes
```

Stop that process, or move this project to another port: change `"5433:5432"` in
`docker-compose.yml` (for example to `"5434:5432"`) and the port in `DATABASE_URL` in `.env`
to match. `setup_db.sh` and the root `scripts/smoke_test.py` assume 5433 unless
`DATABASE_URL` is set.

</details>

<details>
<summary><b>Database container not running (PoolTimeout, connection refused)</b></summary>

Symptoms: `psycopg_pool.PoolTimeout: couldn't get a connection after 30.00 sec` from the API
or the seeder, or `connection refused` on port 5433. The container stops when Docker
restarts or the machine reboots.

```bash
docker compose ps -a              # is "db" exited?
docker compose up -d              # start it again; data is kept in the volume
docker compose logs --tail 20 db  # if it does not become healthy
```

If the error says `type "vector" does not exist` or `relation "incidents" does not exist`,
the schema was never applied to this volume: run `PYTHONPATH=src python -m copilot.db.init_db`
and then the seeder.

</details>

<details>
<summary><b>Gemini returns 429 (rate limit, RESOURCE_EXHAUSTED)</b></summary>

The UI shows one of these, when no fallback model could answer either:

- `/diagnose failed (HTTP 429): Gemini API per-minute rate limit reached (RESOURCE_EXHAUSTED).`,
  often with `Retry after N s`.
- `/diagnose failed (HTTP 429): Daily Gemini quota used up, resets at midnight Pacific time.`

Free-tier keys have per-minute and per-day request limits, and one diagnosis makes several
LLM calls. Set `GROQ_API_KEY` to let Groq answer when Gemini is rate-limited.

- Wait for the time shown and retry.
- Avoid pressing **Diagnose** repeatedly; the built-in limiter already spaces calls about 6.7 s apart.
- If the per-day quota is used up, wait for the reset, switch to `LLM_PROVIDER=mistral`, or use
  a key with higher limits.

</details>

<details>
<summary><b>Wrong or unavailable GEMINI_MODEL</b></summary>

The UI shows `/diagnose failed (HTTP 502): Gemini API returned NOT_FOUND (HTTP 404).`
The model name in `GEMINI_MODEL` does not exist or your key cannot use it. Check the exact
model id in the [Gemini API model list](https://ai.google.dev/gemini-api/docs/models) or in
Google AI Studio, set it in `.env`, and restart the API (the model is created once per process).
The UI caption shows the model name it read from `.env`.

</details>

<details>
<summary><b>Empty or missing .env</b></summary>

Symptoms:
- `/health` returns `"llm_key": false`, and uvicorn prints this at startup:
  `WARNING:  GEMINI_API_KEY is not set (LLM_PROVIDER=gemini): /diagnose will return HTTP 500 until it is. Add it to .env (see .env.example) and restart the API.`
- `/diagnose` returns HTTP 500.
- The seeder or `init_db` fails with `KeyError: 'DATABASE_URL'`.

Fix: create `.env` in `apps/ai-incident-copilot/` (`cp .env.example .env`), fill in
`DATABASE_URL` and the key for your provider, and restart the API. The code looks for `.env`
starting from its own folder (`src/copilot/...`) and moving up, so the file must be in
`apps/ai-incident-copilot/` (or a parent folder), not wherever you run the command from.
Values exported in your shell take precedence over `.env`.

</details>

---

## Changes from the original

This project is based on [rahulwagh/ai-incident-copilot](https://github.com/rahulwagh/ai-incident-copilot),
Copyright (c) 2026 Oracle and/or its affiliates, licensed under the
[Universal Permissive License v1.0](https://oss.oracle.com/licenses/upl/) (UPL-1.0).
Credit for the original design, the agent, the tools, the seed data and the UI goes to that project.

Modified by palak. Source files that were changed keep their original copyright header and
add a `Modified by palak` line under it. Table names, column names, tool names and function
signatures are unchanged.

| Change | Why |
| ------ | --- |
| **Oracle Database 26ai replaced with PostgreSQL 17 + pgvector.** `schema.sql` rewritten (`vector(384)`, HNSW with `vector_cosine_ops`), `connection.py` uses a psycopg 3 pool, the tools use `<=>`, `LIMIT` and `%(name)s` parameters. | The `pgvector/pgvector:pg17` image is small and ready in seconds, with no special user, tablespace or vector-memory setup. PostgreSQL and pgvector are open source and widely available. |
| **New `init_db.py`; `setup_db.sh` and `docker-compose.yml` rewritten.** | One command applies the schema. `init_db` creates the `vector` extension before the connection pool registers the pgvector types. |
| **Seeder uses `TRUNCATE ... RESTART IDENTITY` and timezone-aware timestamps (`timestamptz`).** | Re-seeding gives the same ids every time; times are stored and shown in UTC. |
| **Ollama (Llama 3.1 8B) replaced with hosted LLM APIs: Gemini by default, Mistral via `LLM_PROVIDER`.** | No local model to download or run (no 5 GB model, no GPU or large RAM needed), and both providers offer free tiers. Trade-off: an API key and internet access are needed, and prompts are sent to the provider. |
| **sentence-transformers replaced with fastembed (ONNX Runtime) for the MiniLM embeddings; no PyTorch.** | Same model and the same vectors (cosine similarity 1.000000 with the old ones on all seed texts), so stored embeddings stay valid. In one measured setup, the removed packages took 858 MB versus 122 MB added, and the API's peak memory after one `/diagnose` fell from 617 MB to 294 MB (148 MB instead of 528 MB after startup). |
| **Client-side rate limiters, retries and error mapping (429 / 502) in the API.** | Free tiers allow only a few requests per second or minute; users get a clear message and `Retry-After` instead of a stack trace. |
| **Final answers from Gemini converted to plain text in the agent.** | Gemini 3+ models return content as blocks, which would otherwise show up as a raw list in the answer. |
| **`/healthz` reports `llm_key`; the API warns at startup if the selected provider's key is missing.** | A missing key is visible before the first request fails. |
| **`GET /health` added with the same response as `/healthz`; the UI checks `/health`.** | Cloud Run reserves paths ending in `z`, so `/healthz` gets Google's 404 there. |
| **Streamlit UI shows the API's error message and the active model; it says when the API is not running.** | Errors are readable, and the caption no longer names the old stack. |
| **Removed `rag/vectorstore.py` and the `oracledb` / `langchain-oracledb` / `langchain-ollama` dependencies.** | Nothing imported the vector-store wrapper, and the Oracle and Ollama packages are no longer used. |
| **`prewarm.sh` reduced to the API warm-up call.** | The Oracle container and Ollama steps no longer apply. |
| **CI runs against a pgvector service container: ruff, `init_db`, seed, pytest.** | The retrieval tests now run in CI instead of only locally. |
| **Docs rewritten; the old screenshots and architecture images were removed.** | They showed the Oracle / Ollama stack. |

---

## License

Copyright (c) 2026 Oracle and/or its affiliates.

Licensed under the Universal Permissive License v 1.0
as shown at <https://oss.oracle.com/licenses/upl/>.

Modifications by palak are described in [Changes from the original](#changes-from-the-original).
