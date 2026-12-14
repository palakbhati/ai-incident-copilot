# Installation Instructions: AI Incident Copilot (PostgreSQL + pgvector, Gemini / Mistral)

A step-by-step setup guide, from an empty machine to a working UI. Each step ends with a
check, so if something breaks you know which layer to look at.

The stack: **PostgreSQL 17 + pgvector** in Docker for storage and vector search,
**MiniLM** (run with fastembed on ONNX Runtime, no PyTorch) for local embeddings, a **LangChain** agent, and a hosted
LLM: the **Gemini API** by default or the **Mistral API**, chosen with `LLM_PROVIDER`.
**FastAPI** serves the agent and **Streamlit** is the UI.

For an overview of the project, see [README.md](README.md).

---

## 0. Prerequisites

| Need | Version / notes |
| ---- | --------------- |
| Docker | Docker Engine or Docker Desktop with Compose v2 (`docker compose version`) |
| Python | 3.10 or newer (`python3 --version`) |
| Disk | About 1.5 GB: roughly 1 GB of Python packages (no PyTorch), the 486 MB pgvector image and the 87 MB embedding model |
| LLM API key | A [Gemini API key](https://aistudio.google.com/apikey) (default provider), or a [Mistral API key](https://console.mistral.ai) if you use `LLM_PROVIDER=mistral` |
| Network | Needed to pull the image, install packages, download the MiniLM model once, and for every LLM call |

Port **5433** must be free on your machine (the database), and **8000** and **8501**
(API and UI).

---

## 1. Get the code

```bash
git clone <your fork or copy of this repo> ai-incident-copilot
cd ai-incident-copilot/apps/ai-incident-copilot
```

**Every command from here on runs in `apps/ai-incident-copilot/`** unless a step says
otherwise, and Python modules are run with `PYTHONPATH=src`.

---

## 2. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
```

Then install the project dependencies:

```bash
pip install -r requirements.txt
```

This installs psycopg 3, psycopg-pool, pgvector, numpy, LangChain with the Gemini and Mistral
integrations, fastembed (with ONNX Runtime), FastAPI, Uvicorn and Streamlit. Nothing in
`requirements.txt` installs PyTorch, and no GPU is needed.

**Check:**

```bash
python -c "import psycopg, pgvector, langchain_google_genai, langchain_mistralai, fastembed; print('ok')"
pip show torch            # should print "WARNING: Package(s) not found: torch"
```

---

## 3. Start PostgreSQL + pgvector

```bash
docker compose up -d
docker compose ps
```

`docker-compose.yml` defines one service, `db`:

- image `pgvector/pgvector:pg17` (PostgreSQL 17 with the pgvector extension available)
- user, password and database all `copilot`
- host port **5433** mapped to container port 5432
- data on the named volume `copilot-pgdata`, so it survives restarts
- a `pg_isready` healthcheck

Wait until `docker compose ps` shows the `db` service as `(healthy)`. The first start pulls the
image and initialises the data directory, which takes a few seconds.

**Check** with the smoke test at the repo root (two folders up). It connects with psycopg and
prints the psycopg and PostgreSQL versions:

```bash
python ../../scripts/smoke_test.py
```

The `vector` extension is only created in step 5, so at this point the expected output is
(versions may differ):

```text
psycopg  3.3.10
postgres: 17.12 (Debian 17.12-1.pgdg13+1)
pgvector: not installed, run `python -m copilot.db.init_db`
```

and the script exits with status 1. Run it again after step 5; the last two lines become:

```text
pgvector: 1.0.0
OK
```

---

## 4. Configure `.env`

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
# PostgreSQL + pgvector (docker-compose.yml service "db", host port 5433)
DATABASE_URL=postgresql://copilot:copilot@localhost:5433/copilot

# LLM provider: "gemini" or "mistral". Only the selected provider's key is required.
LLM_PROVIDER=gemini

# Google Gemini API
GEMINI_API_KEY=your-gemini-key
GEMINI_MODEL=gemini-4-hydrogen

# Mistral API
MISTRAL_API_KEY=
MISTRAL_MODEL=mistral-small-latest

# Embedding model (runs locally with fastembed / ONNX Runtime; must be 384-dim)
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIM=384
```

Notes:

- `.env` is gitignored. Never commit it; `.env.example` is the template that is tracked.
- The code finds `.env` by searching upward from its own folder, so keep the file in
  `apps/ai-incident-copilot/`. Variables exported in your shell take precedence.
- `EMBEDDING_DIM` is informational: no code reads it. The dimension is fixed at 384 by
  `schema.sql`, so `EMBEDDING_MODEL` must be a 384-dimension model.
- The full variable reference is in the README under
  [Configuration](README.md#configuration).

---

## 5. Apply the schema

```bash
PYTHONPATH=src python -m copilot.db.init_db
```

```text
[init_db] applied schema.sql
```

`init_db` uses a plain connection (not the app's pool), runs
`CREATE EXTENSION IF NOT EXISTS vector`, then applies `src/copilot/db/schema.sql`:

| Object | Details |
| ------ | ------- |
| `services` | service catalog: name, owner team, on-call handle, tier (0 to 3) |
| `incidents` | service, category, severity (0 to 3), region, `occurred_at timestamptz`, summary, body, `embedding vector(384)` |
| `runbooks` | title, category, body, `embedding vector(384)` |
| `incident_runbooks` | many-to-many link between incidents and runbooks |
| `incidents_embedding_hnsw`, `runbooks_embedding_hnsw` | HNSW indexes `USING hnsw (embedding vector_cosine_ops)` |
| `incidents_service_idx`, `incidents_category_idx`, `runbooks_category_idx` | B-tree indexes for the filters |

Re-running `init_db` drops and recreates the tables (`DROP TABLE IF EXISTS ... CASCADE`),
so it also deletes the data. Seed again afterwards.

Shortcut: `bash scripts/setup_db.sh` runs steps 3 and 5 together. It starts the `db` service,
waits until `pg_isready` succeeds over TCP, then runs `init_db`. Set `PYTHON=...` if your
interpreter is not called `python`.

The order matters: the app's connection pool registers the pgvector types on every new
connection, which fails until the `vector` extension exists. That is why `init_db` does not
use the pool.

---

## 6. Seed the demo data

### 6.1. The mental model: we index, we don't train

- The LLM is **not** trained or fine-tuned. Its weights never change.
- The seeder runs each incident and runbook body through a small local **embedding model**
  (`all-MiniLM-L6-v2`, 384 dimensions) and stores the vector next to the text.
- At query time the same model embeds the question, PostgreSQL finds the nearest vectors,
  and only then does the LLM read the retrieved rows and write the answer.

### 6.2. Run the seeder

```bash
PYTHONPATH=src python -m copilot.db.seed
```

```text
[seed] embedding 50 incidents + 15 runbooks…
[seed] embeddings ready; writing to PostgreSQL…
[seed] done: 20 services, 50 incidents, 15 runbooks, links built by category.
```

The first run downloads the MiniLM ONNX model (87 MB) into fastembed's cache:
`/tmp/fastembed_cache`, or the folder in `FASTEMBED_CACHE_PATH` if you set it. `/tmp` is
usually cleared on reboot, so to keep the model between reboots set, for example,
`export FASTEMBED_CACHE_PATH=~/.cache/fastembed`. After the download, seeding takes about
4 seconds on a laptop CPU.

The embeddings come from fastembed (ONNX Runtime) and are L2-normalized. They match the
vectors sentence-transformers produces for the same model (cosine similarity 1.000000 on all
seed texts), so a database seeded with the older setup does not need re-seeding.

It is idempotent: it runs `TRUNCATE ... RESTART IDENTITY CASCADE` first, so ids start at 1
on every run and the data is the same each time (fixed random seed).

### 6.3. Verify the row counts

```bash
docker compose exec -T db psql -U copilot -d copilot -c "
SELECT (SELECT count(*) FROM services)          AS services,
       (SELECT count(*) FROM incidents)         AS incidents,
       (SELECT count(*) FROM runbooks)          AS runbooks,
       (SELECT count(*) FROM incident_runbooks) AS links;"
```

Expected: **20, 50, 15, 107**.

| Table | Rows | Notes |
| ----- | ---- | ----- |
| `services` | 20 | catalog metadata with fixed owners and handles |
| `incidents` | 50 | includes an anchor block of 12 `payment-service` incidents (one per category plus 5 extra latency ones), with one latency incident pinned to `us-east` so the canonical filtered query always has a hit |
| `runbooks` | 15 | at least 2 per category, 7 categories |
| `incident_runbooks` | 107 | each incident linked to the runbooks of its category |

---

## 7. Smoke-test retrieval without the LLM

Test the database half on its own first. If both the LLM and the database are involved and
something fails, you won't know which one to debug.

```bash
PYTHONPATH=src python -c "
from copilot.agent.tools import _find_similar_incidents_impl, _find_similar_incidents_filtered_impl
q = 'payment-service p99 latency spiked to 8s, started 14:32 UTC, only us-east'
for h in _find_similar_incidents_impl(q, top_k=5):
    print(h['incident_id'], h['service_name'], h['category'], h['region'], round(h['distance'], 3))
print('filtered:')
for h in _find_similar_incidents_filtered_impl(q, service_name='payment-service', region='us-east', category='latency'):
    print(h['incident_id'], h['service_name'], h['category'], h['region'], round(h['distance'], 3))
"
```

Expected on a fresh seed: five `payment-service` latency incidents with cosine distances
around 0.27 to 0.30, the first being `incident_id` 8 (the pinned us-east anchor). The filtered
search returns only that us-east incident.

The SQL behind the filtered tool, with every value bound as a parameter:

```sql
SELECT incident_id, service_name, category, severity, region,
       TO_CHAR(occurred_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI') AS occurred_at,
       summary,
       embedding <=> %(v)s AS distance
FROM   incidents
WHERE  service_name = %(svc)s AND region = %(reg)s AND category = %(cat)s
ORDER BY embedding <=> %(v)s
LIMIT  %(k)s;
```

`<=>` is pgvector's cosine distance operator. The query vector is passed as a numpy
`float32` array; `pgvector.psycopg.register_vector` (called for every pooled connection)
converts it to the `vector` type.

---

## 8. The agent: four tools and an LLM

### 8.1. What lives in `src/copilot/agent/`

```text
src/copilot/agent/
|-- tools.py      4 @tool functions, each with a plain _impl function for tests
`-- copilot.py    LLM provider selection, langchain.agents.create_agent, system prompt
                  public function: diagnose(query) returns {answer, tool_calls, tool_results}
```

### 8.2. The four tools

| Tool | In plain English | Backed by |
| ---- | ---------------- | --------- |
| `find_similar_incidents(query, top_k=5)` | "Five past incidents that look like this one." | pgvector cosine distance over `incidents.embedding` |
| `find_similar_incidents_filtered(query, service_name, region, category, top_k=5)` | "Same, but only for this service, region or category." | the same vector ordering plus `WHERE` filters, in one SQL query |
| `get_runbooks_for_incident(incident_id)` | "Show me the playbook linked to that incident." | plain SQL join on `incident_runbooks` |
| `get_service_owner(service_name)` | "Who do I page?" | plain SQL on `services` |

The LLM decides which tools to call and with which arguments, based on the question and the
tool descriptions. `top_k` is capped at 20.

**Security:** `region` must be one of `us-east`, `us-west`, `eu-west`, `ap-south`, and
`category` one of `latency`, `error_rate`, `saturation`, `availability`, `data_quality`,
`auth`, `deploy_rollback`. Anything else returns an empty result before reaching the database.
All values are bound parameters, so text chosen by the LLM never becomes SQL.

### 8.3. LLM providers

`copilot.py` builds the chat model from `LLM_PROVIDER`:

| | Gemini (default) | Mistral |
| - | ---------------- | ------- |
| Class | `ChatGoogleGenerativeAI` (`langchain-google-genai`) | `ChatMistralAI` (`langchain-mistralai`) |
| Key / model | `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-4-hydrogen`) | `MISTRAL_API_KEY`, `MISTRAL_MODEL` (default `mistral-small-latest`) |
| Temperature | 0 | 0 |
| Retries | `max_retries=2` (total attempts; a 429 is retried once by the Google client) | `max_retries=3` (network errors only; a 429 is not retried) |
| Rate limiter | about 0.15 requests/s (one call every 6.7 s) | about 0.9 requests/s |

The rate limiters keep a run inside the free-tier limits. They are shared by all requests in
one API process, and they also delay the first call, so with Gemini a diagnosis takes roughly
15 to 30 seconds (2 to 4 LLM calls).

If the selected provider's key is missing, the first call fails with a message naming the
variable to set. An unknown `LLM_PROVIDER` value fails the same way.

With Gemini 3 and later models, LangChain returns the message content as a list of blocks.
A small step in the agent turns the final answer into plain text, while the earlier tool-call
messages keep their blocks (Gemini needs the signatures in them).

### 8.4. Smoke-test the agent in Python

Needs the API key from step 4.

```bash
PYTHONPATH=src python -c "
from copilot.agent.copilot import diagnose
r = diagnose('payment-service p99 latency spiked to 8s, started 14:32 UTC, only us-east')
print('--- tool calls ---')
for tc in r['tool_calls']:
    print(' ', tc['name'], tc['args'])
print('--- answer ---')
print(r['answer'])
"
```

In a real run with `gemini-4-hydrogen`, the agent made these three calls:

```text
find_similar_incidents_filtered {'service_name': 'payment-service', 'category': 'latency', 'query': 'p99 latency spiked to 8s', 'region': 'us-east'}
get_service_owner {'service_name': 'payment-service'}
get_runbooks_for_incident {'incident_id': 8}
```

and answered with the likely cause citing `incident_id 8`, four next steps from the runbooks
"Diagnose p99 latency spike (single-region)" and "Tune connection pools for downstream
services", and who to page: payments-core via @payments-oncall. The full answer is in the
README under [What It Does](README.md#what-it-does). Wording and tool order can differ
between runs and models.

### 8.5. Golden retrieval tests

Five tests call the tools' `_impl` functions against the seeded database. They need no API key.

```bash
PYTHONPATH=src pytest tests/test_retrieval.py -v
```

---

## 9. Start the FastAPI backend

In a dedicated terminal (it keeps running), with the venv active:

```bash
cd apps/ai-incident-copilot
PYTHONPATH=src uvicorn copilot.api.main:app --host 127.0.0.1 --port 8000
```

Wait for `Application startup complete`. If the selected provider's key is missing, uvicorn
prints a warning just before it, for example:

```text
WARNING:  GEMINI_API_KEY is not set (LLM_PROVIDER=gemini): /diagnose will return HTTP 500 until it is. Add it to .env (see .env.example) and restart the API.
```

Add `--reload` while editing code; leave it out for demos.

### 9.1. Check `/healthz`

```bash
curl -s http://127.0.0.1:8000/healthz
```

```json
{"status":"ok","llm_key":true}
```

`llm_key` is `false` if the key for the selected provider is not set.

### 9.2. Check `/diagnose`

```bash
curl -sS -X POST http://127.0.0.1:8000/diagnose \
  -H 'Content-Type: application/json' \
  -d '{"query":"payment-service p99 latency spiked to 8s, started 14:32 UTC, only us-east"}' \
  | python3 -m json.tool
```

The response has three keys: `answer`, `tool_calls` and `tool_results`. Errors come back as
`{"detail": "..."}`:

| Status | Meaning |
| ------ | ------- |
| 429 | The provider rate-limited the request (Gemini HTTP 429 / `RESOURCE_EXHAUSTED`, or Mistral 429). `Retry-After` is set when the provider supplies one. |
| 502 | Any other LLM API error (invalid key, unknown model, provider outage) or the API was unreachable. The message names the provider. |
| 500 | Anything else, such as a missing key or an invalid `LLM_PROVIDER`; see the uvicorn log. |

---

## 10. Start the Streamlit UI

In a third terminal (keep the API running), with the venv active:

```bash
cd apps/ai-incident-copilot
PYTHONPATH=src streamlit run src/copilot/ui/app.py --server.port 8501
```

Open <http://127.0.0.1:8501>.

### 10.1. Layout

Top to bottom, with no sidebar:

- A caption with the stack and the active model, for example
  `PostgreSQL + pgvector · LangChain · gemini-4-hydrogen (Gemini API)`.
- A live `/healthz` indicator (green when the API is reachable).
- Three sample-query buttons: canonical (payment / us-east), auth (JWKS rotation, eu-west),
  ownership (checkout-service). They fill the text box.
- The query box and the **Diagnose** button.
- Result panels: answer, tool calls, retrieved incidents table, runbooks, service owner.

If a request fails, the UI shows the API's `detail` message and the `Retry-After` value when
there is one. If nothing is listening on the API URL, it says `API is not running on <API_URL>`.

### 10.2. UI settings

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `COPILOT_API_URL` | `http://127.0.0.1:8000` | where the FastAPI backend is |
| `COPILOT_DIAGNOSE_TIMEOUT_S` | `180` | HTTP timeout for `/diagnose` |

The caption reads `LLM_PROVIDER` and `GEMINI_MODEL` / `MISTRAL_MODEL` from the same `.env`.

### 10.3. End-to-end test

1. Click **1. Canonical (payment / us-east)**.
2. Click **Diagnose**.
3. Wait: with Gemini, 15 to 30 seconds is normal because of the rate limiter.
4. Check the answer, the tool calls (three calls is typical), the retrieved incidents
   (top row `incident_id` 8) and the service owner.

---

## 11. Optional: prewarm before a demo

```bash
bash scripts/prewarm.sh
```

Sends one throwaway `/diagnose` request so the MiniLM model, the agent graph, the database
pool and the LLM client are loaded before you start. It uses LLM requests from your quota.
Set `COPILOT_API_URL` if the API is not on `http://127.0.0.1:8000`.

---

## 12. Switching to Mistral

1. Set `LLM_PROVIDER=mistral` and `MISTRAL_API_KEY` in `.env` (optionally `MISTRAL_MODEL`).
2. Restart the API (the model is created once per process) and reload the UI.
3. Check `curl -s http://127.0.0.1:8000/healthz` shows `"llm_key":true`, and the UI caption
   shows `mistral-small-latest (Mistral API)`.

Nothing else changes: the database, tools and UI are the same for both providers.

---

## 13. Tests, linting and CI

```bash
PYTHONPATH=src pytest                        # all 7 tests; needs the seeded database
PYTHONPATH=src pytest -m "not integration"   # smoke tests only, no database
pip install ruff
ruff check --select E4,E7,E9,F src tests     # the rules CI uses
```

pytest prints an "unknown mark" warning for `integration` and `requires_db`, because the
markers are not registered in a config file. It does not affect the results.

The workflow `.github/workflows/ai_incident_copilot_smoke.yml` runs on pushes to `main` and on
pull requests that touch the app or the workflow:

1. Starts a `pgvector/pgvector:pg17` service container (same credentials and port 5433 as
   `docker-compose.yml`) and waits for its healthcheck.
2. Installs `requirements.txt`, pytest and ruff, and fails the job if PyTorch got installed.
   The fastembed model is cached between runs (`FASTEMBED_CACHE_PATH`).
3. Runs `ruff check --select E4,E7,E9,F src tests`: the classic rule set (syntax errors,
   undefined names, unused imports and variables).
4. Runs `init_db` and the seeder against the service container.
5. Runs `pytest -m "not requires_llm"`. No test needs an LLM key today; any future test that
   calls the LLM should be marked `requires_llm` so CI skips it.

---

## 14. Troubleshooting

### Port 5433 is already in use

`docker compose up` fails with `port is already allocated`. Find the owner:

```bash
docker ps --format '{{.Names}}  {{.Ports}}' | grep 5433
sudo lsof -iTCP:5433 -sTCP:LISTEN
```

Stop it, or change `"5433:5432"` in `docker-compose.yml` (for example `"5434:5432"`) and the
port in `DATABASE_URL` to match. `setup_db.sh` and `scripts/smoke_test.py` fall back to 5433
when `DATABASE_URL` is not set.

### Database container not running

Symptoms: `psycopg_pool.PoolTimeout: couldn't get a connection after 30.00 sec`, or
`connection refused` on port 5433. The container stops when Docker or the machine restarts.

```bash
docker compose ps -a
docker compose up -d
docker compose logs --tail 20 db
```

Data is kept in the `copilot-pgdata` volume. If you see `type "vector" does not exist` or
`relation "incidents" does not exist`, the schema was never applied to this volume: run
`init_db` (step 5) and the seeder (step 6).

### Gemini returns 429 (RESOURCE_EXHAUSTED)

The UI shows `/diagnose failed (HTTP 429): Gemini API rate limit reached (RESOURCE_EXHAUSTED)`,
usually with `Retry after N s`. Free-tier keys have per-minute and per-day limits, and each
diagnosis makes several calls. Wait for the time shown and retry; don't press **Diagnose**
repeatedly. If the daily quota is used up, wait for the reset, switch to Mistral (step 12),
or use a key with higher limits.

### Wrong or unavailable GEMINI_MODEL

The UI shows `/diagnose failed (HTTP 502): Gemini API returned NOT_FOUND (HTTP 404).`
The model id is wrong or not available to your key. Check the
[Gemini model list](https://ai.google.dev/gemini-api/docs/models) or Google AI Studio, set
`GEMINI_MODEL` in `.env`, and restart the API.

### Empty or missing `.env`

- `/healthz` returns `"llm_key": false`, the API logs that the key is not set, and
  `/diagnose` returns HTTP 500.
- `init_db` or the seeder fails with `KeyError: 'DATABASE_URL'`.

Create `apps/ai-incident-copilot/.env` from `.env.example` (step 4), fill in `DATABASE_URL`
and the key for your provider, and restart the API.

### `GOOGLE_API_KEY` warning in the logs

If `GOOGLE_API_KEY` is also set in your shell, the Google client may log that it found both
variables. The app passes `GEMINI_API_KEY` explicitly, and that is the key used for requests.

---

## 15. Stopping and resetting

```bash
docker compose stop          # stop the database, keep the data
docker compose down          # remove the container, keep the volume
docker compose down -v       # remove the container and the data volume (start over at step 3)
```
