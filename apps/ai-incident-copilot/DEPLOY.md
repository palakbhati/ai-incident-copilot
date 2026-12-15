# Deploying the AI Incident Copilot

Three hosted pieces:

| Piece    | Host                       | What runs there                                    |
| -------- | -------------------------- | -------------------------------------------------- |
| Database | Neon (PostgreSQL)          | The schema and seeded data, with pgvector          |
| API      | Google Cloud Run           | FastAPI from this folder's `Dockerfile`            |
| UI       | Streamlit Community Cloud  | `src/copilot/ui/app.py`                            |

The UI calls the API over HTTPS. The API is public on Cloud Run, so `POST /diagnose` is
protected by a shared secret: the API reads it from `API_SHARED_SECRET`, and the UI sends it
as the `X-API-Key` header from `COPILOT_API_KEY`. `GET /health` stays open.

Use `/health`, not `/healthz`, on Cloud Run: Cloud Run reserves paths ending in `z`, so
`/healthz` returns Google's own 404 page there and never reaches the app. `/healthz` still
works locally and in `docker run`.

Every command below runs from `apps/ai-incident-copilot/` unless it says otherwise.

## Prerequisites

- A Neon account: <https://neon.tech>
- A Google Cloud project with billing enabled, and the `gcloud` CLI installed and logged in
  (`gcloud auth login`)
- A GitHub repository with this project pushed to it (Streamlit Community Cloud deploys from
  GitHub)
- A Gemini API key: <https://aistudio.google.com/apikey>
- The project's Python virtualenv on your laptop, with `requirements.txt` installed (see
  README, Quick Start, step 2)

## 1. Neon: create the database

1. In the Neon console, create a project. Pick PostgreSQL 17 and a US region close to
   Cloud Run's `us-central1`, for example AWS US East 2 (Ohio).
2. Open **Connect** on the project dashboard. Choose the default branch, the `neondb`
   database and its owner role.
3. Turn **Connection pooling** off and copy the connection string. It looks like:

   ```
   postgresql://neondb_owner:PASSWORD@ep-xxxx-yyyy.us-east-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require
   ```

   Use the direct string, not the pooled one (host with `-pooler`): the direct endpoint
   avoids PgBouncer's limits on prepared statements. Make sure the string ends with
   `sslmode=require`; add `?sslmode=require` if it does not.

The app opens a new database connection for each query and closes it afterwards
(`DB_USE_POOL=false`, the default). It does not keep a connection pool on Cloud Run because:

- Cloud Run throttles the CPU between requests, which freezes `psycopg_pool`'s background
  threads.
- Neon suspends an idle compute after a few minutes and closes its connections.

Together these left the pool unable to hand out a connection: requests failed with
`PoolTimeout` after 30 seconds, with no connection error in the logs. A new connection to
Neon takes tens of milliseconds once the compute is awake; the first request after a pause
is slower while it wakes up. Each connection attempt gives up after 10 seconds
(`connect_timeout=10`, added to `DATABASE_URL` unless the URL already sets one).

`DB_USE_POOL=true` brings the pool back, for a host with the CPU always allocated.

## 2. Create the schema and seed data in Neon (from your laptop)

`init_db` creates the `vector` extension, then drops and recreates the tables. `seed`
embeds the demo incidents and runbooks locally with MiniLM and writes them. Both read
`DATABASE_URL`; a value set in your shell takes precedence over the one in `.env`.

```bash
cd apps/ai-incident-copilot
source ../../venv/bin/activate      # or your own virtualenv

export DATABASE_URL='postgresql://neondb_owner:PASSWORD@ep-xxxx-yyyy.us-east-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require'

PYTHONPATH=src python -m copilot.db.init_db
PYTHONPATH=src python -m copilot.db.seed
```

Both commands print the host they wrote to. Check that it is your Neon host
(`ep-....neon.tech`) and not `localhost`.

Optional check: run the retrieval tests against Neon (no LLM key needed):

```bash
PYTHONPATH=src pytest -m integration tests/test_retrieval.py
```

Then clear the variable so later local commands use `.env` again:

```bash
unset DATABASE_URL
```

Re-running `init_db` against Neon deletes all data there. Run `seed` again after it.

## 3. Google Cloud: project setup

```bash
export PROJECT_ID=your-project-id
export REGION=us-central1

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
    artifactregistry.googleapis.com secretmanager.googleapis.com
```

Create a service account for the API to run as:

```bash
gcloud iam service-accounts create copilot-api --display-name "AI Incident Copilot API"
export RUN_SA="copilot-api@${PROJECT_ID}.iam.gserviceaccount.com"
```

## 4. Secret Manager: store the secrets

Three secrets: the Neon connection string, the Gemini key, and the shared secret for
`X-API-Key`. `printf '%s'` writes each value without a trailing newline. Prefix each command
with a space, or clear your shell history afterwards, so the values do not stay in it.

```bash
# Neon connection string from step 1
printf '%s' 'postgresql://neondb_owner:PASSWORD@ep-xxxx-yyyy.us-east-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require' \
    | gcloud secrets create copilot-database-url --data-file=-

# Gemini API key
printf '%s' 'YOUR_GEMINI_API_KEY' \
    | gcloud secrets create copilot-gemini-api-key --data-file=-

# Shared secret for X-API-Key: generate it and keep a copy for step 6
export API_SHARED_SECRET="$(openssl rand -hex 32)"
printf '%s' "$API_SHARED_SECRET" \
    | gcloud secrets create copilot-api-shared-secret --data-file=-
```

Let the API's service account read them:

```bash
for s in copilot-database-url copilot-gemini-api-key copilot-api-shared-secret; do
  gcloud secrets add-iam-policy-binding "$s" \
      --member "serviceAccount:${RUN_SA}" \
      --role roles/secretmanager.secretAccessor
done
```

To change a secret later, add a new version and redeploy (step 5) so new instances read it:

```bash
printf '%s' 'NEW_VALUE' | gcloud secrets versions add copilot-gemini-api-key --data-file=-
```

## 5. Cloud Run: deploy the API

`--source .` uploads this folder to Cloud Build, which builds the `Dockerfile` and pushes the
image to Artifact Registry (gcloud offers to create the `cloud-run-source-deploy` repository
the first time; answer yes). `.gcloudignore` keeps `.env`, the virtualenv and the tests out of
the upload.

The image already contains the MiniLM embedding model (downloaded during the build into
`/app/.fastembed_cache`), so cold starts do not download it.

```bash
gcloud run deploy copilot-api \
    --source . \
    --region "$REGION" \
    --service-account "$RUN_SA" \
    --allow-unauthenticated \
    --memory 512Mi \
    --cpu 1 \
    --min-instances 0 \
    --max-instances 1 \
    --timeout 300 \
    --set-env-vars LLM_PROVIDER=gemini,GEMINI_MODEL=gemini-3.8-flash \
    --set-secrets DATABASE_URL=copilot-database-url:latest,GEMINI_API_KEY=copilot-gemini-api-key:latest,API_SHARED_SECRET=copilot-api-shared-secret:latest
```

Notes:

- `--allow-unauthenticated` is needed because Streamlit Community Cloud cannot send Google
  identity tokens. `X-API-Key` protects `/diagnose` instead. If your organization policy
  blocks public services, this step fails with a policy error; use a project outside that
  organization.
- Cloud Run sets `PORT` (8080); the container listens on it.
- `--min-instances 0` means no cost while idle, and a cold start of several seconds on the
  first request after idle.
- `--timeout 300` is Cloud Run's limit for one request. The app stops an agent run after
  240 seconds (`AGENT_TIMEOUT_S`) and answers HTTP 504 itself, so the client gets an
  error message instead of a dropped connection. Keep `AGENT_TIMEOUT_S` below `--timeout`.
- Optional: a second Gemini model for calls the main model fails because it is overloaded
  (see [Timeouts](#timeouts)). Set it on the deployed service, which keeps the other
  settings:

  ```bash
  gcloud run services update copilot-api --region "$REGION" \
      --update-env-vars GEMINI_FALLBACK_MODEL=FALLBACK_MODEL_NAME
  ```

  Use a different model from `GEMINI_MODEL`, one your API key can call. To remove it:
  `--remove-env-vars GEMINI_FALLBACK_MODEL`.
- If the build fails with a permissions error on the Cloud Build or compute service account,
  grant it the builder role and deploy again:

  ```bash
  PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
      --member "serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
      --role roles/run.builder
  ```

### Check the deployed API

```bash
export API_URL=$(gcloud run services describe copilot-api --region "$REGION" --format='value(status.url)')

curl -sS "$API_URL/health"
# {"status":"ok","llm_key":true}

# Without the key: expect HTTP 401
curl -sS -o /dev/null -w '%{http_code}\n' -X POST "$API_URL/diagnose" \
    -H 'Content-Type: application/json' -d '{"query":"test"}'

# With the key: expect a JSON answer. "model" is the model that gave the final answer.
curl -sS -X POST "$API_URL/diagnose" \
    -H 'Content-Type: application/json' \
    -H "X-API-Key: $API_SHARED_SECRET" \
    -d '{"query":"payment-service p99 latency spiked to 8s, started 14:32 UTC, only us-east"}'
```

Logs:

```bash
gcloud run services logs read copilot-api --region "$REGION" --limit 50
```

The app logs each `/diagnose` request to stdout at INFO. Every line carries the request's
id (`req=...`), so lines from concurrent requests can be told apart. For example
(timestamps left out; durations vary):

```
INFO copilot.api [req=9e11b391] diagnose.start query_chars=89
INFO copilot.agent.copilot [req=9e11b391] agent.start provider=gemini budget=240s
INFO copilot.agent.copilot [req=9e11b391] llm.start call=1 model=gemini-3.8-flash messages=2
INFO copilot.agent.copilot [req=9e11b391] llm.end model=gemini-3.8-flash duration=2.41s next=find_similar_incidents_filtered,get_service_owner tokens_in=1074 tokens_out=253
INFO copilot.agent.copilot [req=9e11b391] tool.start name=get_service_owner input={'service_name': 'payment-service'}
INFO copilot.db.connection [req=9e11b391] db.connect mode=direct host=localhost duration=0.167s
INFO copilot.agent.copilot [req=9e11b391] tool.end name=get_service_owner duration=0.17s
...
INFO copilot.agent.copilot [req=9e11b391] agent.end duration=9.80s llm_calls=3 tool_calls=3 model=gemini-3.8-flash
INFO copilot.api [req=9e11b391] diagnose.end status=200 duration=9.81s
```

- `llm.end model` is the model that answered that call; `agent.end model` is the one that
  gave the final answer, also returned as `"model"` in the response.
- `llm.end duration` includes the wait in the client-side rate limiter (about 7 seconds
  between Gemini calls), and any retry inside the client.
- `llm.fallback from=... to=... reason=UNAVAILABLE|DEADLINE_EXCEEDED` (WARNING) means the
  main model failed that call and the fallback model was asked instead.
- `diagnose.end status` is the HTTP status returned: 200, 429 (LLM rate limit), 502 (LLM API
  error or timeout), 504 (time budget spent) or 500 (anything else, with a traceback).
- `LOG_LEVEL=WARNING` keeps only errors, timeouts and failed calls.

### Timeouts

| Limit                      | Value | What happens when it is reached                          |
| -------------------------- | ----- | -------------------------------------------------------- |
| Database connect           | 10 s  | The query fails; `/diagnose` returns HTTP 500             |
| One LLM HTTP request       | 20 s  | Retried: 3 attempts in all, then the fallback model (if set), then HTTP 502 |
| Whole agent run            | 240 s | HTTP 504; the run stops at its next LLM or tool call      |
| Cloud Run request          | 300 s | Cloud Run drops the connection (the app answers first)    |

`LLM_TIMEOUT_S` changes the 20 seconds and `AGENT_TIMEOUT_S` the 240.

An overloaded Gemini model often holds a request until its deadline, then answers the retry
within a few seconds. Gemini sends the 20-second limit to Google as the request deadline, so
such a request fails with `504 DEADLINE_EXCEEDED` after about 20 seconds and the client tries
again, up to 3 attempts. An `llm.end duration=22s` line means the second attempt answered.

If all 3 attempts fail with `503 UNAVAILABLE` or `DEADLINE_EXCEEDED` (about 65 seconds) and
`GEMINI_FALLBACK_MODEL` is set, that one call is sent to the fallback model, with the same
timeout and attempts. The next call goes to the main model again. Rate limits (429) and
other errors do not fall back. A call that falls back and fails again takes about 130
seconds; two of those in one run reach the 240-second budget.

### If Cloud Run logs "memory limit exceeded"

The instance ran out of its 512 MiB. Redeploy with `--memory 1Gi`: run the deploy command
from step 5 again with `--memory 1Gi` in place of `--memory 512Mi`. Or change only the memory,
which deploys a new revision with the other settings kept:

```bash
gcloud run services update copilot-api --region "$REGION" --memory 1Gi
```

## 6. Streamlit Community Cloud: deploy the UI

The UI needs only `streamlit` and `requests`. They are listed in
`src/copilot/ui/requirements.txt`, next to `app.py`, which is where Streamlit Community Cloud
looks first. The UI does not install the API's dependencies.

1. Push the repository to GitHub.
2. Go to <https://share.streamlit.io>, choose **Create app**, then **Deploy a public app from
   GitHub**.
3. Fill in:
   - Repository: your repository
   - Branch: `main`
   - Main file path: `apps/ai-incident-copilot/src/copilot/ui/app.py`
4. Open **Advanced settings**. Choose Python 3.11 and paste these secrets (TOML), with the
   Cloud Run URL from step 5 and the shared secret from step 4:

   ```toml
   COPILOT_API_URL = "https://copilot-api-xxxxxxxxxx-uc.a.run.app"
   COPILOT_API_KEY = "the API_SHARED_SECRET value"
   LLM_PROVIDER = "gemini"
   GEMINI_MODEL = "gemini-3.8-flash"
   ```

   `LLM_PROVIDER` and `GEMINI_MODEL` only set the caption under the title. No LLM key or
   database URL goes here: the UI never talks to them.
5. Choose **Deploy**.

The UI reads each setting from `st.secrets` first, then from environment variables. To change
secrets later: the app's menu, **Settings**, **Secrets**. The app restarts with the new values.

When the API has scaled to zero, the UI's health check waits up to 30 seconds for the cold
start, so the first page load after idle can be slow. A red "unreachable" status usually means
a wrong `COPILOT_API_URL`. An HTTP 401 on **Diagnose** means `COPILOT_API_KEY` does not match
the `copilot-api-shared-secret` secret.

## Testing the image locally

Build and run the same image against the local Docker PostgreSQL (from
`docker-compose.yml`, port 5433). `--network host` lets the container reach it on
`localhost` (Linux only):

```bash
docker build -t ai-incident-copilot-api:local .
docker run --rm --network host \
    -e PORT=8080 \
    -e DATABASE_URL=postgresql://copilot:copilot@localhost:5433/copilot \
    -e LLM_PROVIDER=gemini -e GEMINI_API_KEY \
    ai-incident-copilot-api:local
curl -sS http://localhost:8080/health
```
