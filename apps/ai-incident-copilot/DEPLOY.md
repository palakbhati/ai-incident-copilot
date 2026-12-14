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

   Use the direct string, not the pooled one (host with `-pooler`): the app keeps its own
   small connection pool, and the direct endpoint avoids PgBouncer's limits on prepared
   statements. Make sure the string ends with `sslmode=require`; add `?sslmode=require`
   if it does not.

Neon suspends an idle compute after a few minutes and drops its connections. The app's pool
tests each connection before use, so the first request after a pause reconnects instead of
failing. That first request is a little slower while the compute wakes up.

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

# With the key: expect a JSON answer
curl -sS -X POST "$API_URL/diagnose" \
    -H 'Content-Type: application/json' \
    -H "X-API-Key: $API_SHARED_SECRET" \
    -d '{"query":"payment-service p99 latency spiked to 8s, started 14:32 UTC, only us-east"}'
```

Logs:

```bash
gcloud run services logs read copilot-api --region "$REGION" --limit 50
```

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
