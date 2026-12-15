# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: Mistral API errors mapped to HTTP 429 / 502.
# Modified by palak: Gemini API errors mapped to HTTP 429 / 502; key check per LLM_PROVIDER.
# Modified by palak: optional shared-secret check on /diagnose (API_SHARED_SECRET, X-API-Key).
# Modified by palak: GET /health alias, since Cloud Run reserves paths ending in "z".
# Modified by palak: HTTP 504 when the agent passes its time budget; request logging to stdout.
"""FastAPI surface for the Incident Copilot."""

from __future__ import annotations

import logging
import math
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from google.genai import errors as genai_errors
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError, GoogleRateLimitError
from pydantic import BaseModel

# Importing copilot.agent.copilot also loads .env, so the key check below sees it.
from copilot.agent.copilot import (
    LLM_MAX_ATTEMPTS,
    PROVIDER_KEY_ENV,
    AgentTimeoutError,
    fallback_model_name,
    llm_provider,
    llm_timeout_s,
)
from copilot.agent.copilot import diagnose as run_agent
from copilot.log import configure_logging, request_id

configure_logging()
log = logging.getLogger("copilot.api")


def _llm_key_present() -> bool:
    """True if the API key for the selected LLM_PROVIDER is set."""
    try:
        key_env = PROVIDER_KEY_ENV[llm_provider()]
    except RuntimeError:  # invalid LLM_PROVIDER
        return False
    return bool(os.environ.get(key_env, "").strip())


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        provider = llm_provider()
    except RuntimeError as e:
        log.warning("%s /diagnose will return HTTP 500 until it is fixed.", e)
    else:
        if not _llm_key_present():
            log.warning(
                "%s is not set (LLM_PROVIDER=%s): /diagnose will return HTTP 500 until it is. "
                "Add it to .env (see .env.example) and restart the API.",
                PROVIDER_KEY_ENV[provider], provider,
            )
        log.info(
            "LLM provider=%s fallback_model=%s request_timeout=%.0fs attempts=%d",
            provider, fallback_model_name() or "none", llm_timeout_s(), LLM_MAX_ATTEMPTS,
        )
    if not os.environ.get("API_SHARED_SECRET", "").strip():
        log.info("API_SHARED_SECRET is not set: /diagnose accepts requests without X-API-Key.")
    yield


app = FastAPI(title="AI Incident Copilot", version="0.1.0", lifespan=lifespan)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """401 unless X-API-Key matches API_SHARED_SECRET. No check when the secret is unset."""
    expected = os.environ.get("API_SHARED_SECRET", "").strip()
    if not expected:
        return
    if x_api_key is None or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


class DiagnoseRequest(BaseModel):
    query: str


# /health for Cloud Run, which reserves paths ending in "z" (its frontend answers /healthz
# with its own 404). /healthz stays for local use.
@app.get("/health")
@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "llm_key": _llm_key_present()}


# LLM API hosts -> provider name used in error messages.
_LLM_HOSTS = {"mistral.ai": "Mistral", "generativelanguage.googleapis.com": "Gemini"}


def _llm_provider_for(exc: httpx.HTTPError) -> str | None:
    """Provider name if the failed request went to an LLM API, else None.

    ChatMistralAI raises plain httpx errors, and the Google SDK lets network
    errors through as httpx errors; the host check keeps httpx failures from
    other code (e.g. a model download) from being reported as LLM errors.
    """
    try:
        host = exc.request.url.host
    except RuntimeError:  # httpx error with no request attached
        return None
    for domain, name in _LLM_HOSTS.items():
        if host == domain or host.endswith("." + domain):
            return name
    return None


def _genai_api_error(exc: BaseException) -> genai_errors.APIError | None:
    """The Google SDK error, either exc itself or the one LangChain wrapped."""
    for e in (exc, exc.__cause__):
        if isinstance(e, genai_errors.APIError):
            return e
    return None


def _gemini_retry_after(api_err: genai_errors.APIError | None) -> str | None:
    """Seconds from the google.rpc.RetryInfo detail ("retryDelay": "33s"), if any."""
    body: Any = api_err.details if api_err else None
    if not isinstance(body, dict):
        return None
    err = body.get("error", body)
    for d in err.get("details") or []:
        if isinstance(d, dict) and str(d.get("@type", "")).endswith("RetryInfo"):
            try:
                return str(math.ceil(float(str(d.get("retryDelay", "")).rstrip("s"))))
            except ValueError:
                return None
    return None


@app.post("/diagnose", dependencies=[Depends(require_api_key)])
def diagnose(req: DiagnoseRequest) -> dict:
    token = request_id.set(uuid.uuid4().hex[:8])
    start = time.perf_counter()
    status = 500  # anything not mapped below reaches the client as a 500
    log.info("diagnose.start query_chars=%d", len(req.query))
    try:
        result = _diagnose(req.query)
        status = 200
        return result
    except HTTPException as exc:
        status = exc.status_code
        raise
    finally:
        log.info("diagnose.end status=%d duration=%.2fs", status, time.perf_counter() - start)
        request_id.reset(token)


def _diagnose(query: str) -> dict:
    """Run the agent, turning LLM API failures and the time budget into HTTP errors."""
    try:
        return run_agent(query)
    except AgentTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=f"The diagnosis did not finish within {exc.budget_s:.0f}s and was stopped. "
                   "The LLM API may be slow or rate-limiting; retry in a minute.",
        ) from exc
    except httpx.HTTPStatusError as exc:
        provider = _llm_provider_for(exc)
        if provider is None:
            raise
        if exc.response.status_code == 429:
            retry_after = exc.response.headers.get("Retry-After")
            raise HTTPException(
                status_code=429,
                detail=f"{provider} API rate limit reached. Wait a few seconds and retry.",
                headers={"Retry-After": retry_after} if retry_after else None,
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"{provider} API returned HTTP {exc.response.status_code}.",
        ) from exc
    except httpx.RequestError as exc:
        provider = _llm_provider_for(exc)
        if provider is None:
            raise
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach the {provider} API ({type(exc).__name__}).",
        ) from exc
    except (ChatGoogleGenerativeAIError, genai_errors.APIError) as exc:
        api_err = _genai_api_error(exc)
        code = api_err.code if api_err else None
        status = api_err.status if api_err else None
        if isinstance(exc, GoogleRateLimitError) or code == 429 or "RESOURCE_EXHAUSTED" in str(exc):
            retry_after = _gemini_retry_after(api_err)
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit reached (RESOURCE_EXHAUSTED). "
                       "Wait and retry; the free tier has per-minute limits.",
                headers={"Retry-After": retry_after} if retry_after else None,
            ) from exc
        what = f"{status or 'error'} (HTTP {code})" if code else type(exc).__name__
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API returned {what}.",
        ) from exc
