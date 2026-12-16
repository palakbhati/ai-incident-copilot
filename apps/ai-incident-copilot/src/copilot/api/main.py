# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: Mistral API errors mapped to HTTP 429 / 502.
# Modified by palak: Gemini API errors mapped to HTTP 429 / 502; key check per LLM_PROVIDER.
# Modified by palak: optional shared-secret check on /diagnose (API_SHARED_SECRET, X-API-Key).
# Modified by palak: GET /health alias, since Cloud Run reserves paths ending in "z".
# Modified by palak: HTTP 504 when the agent passes its time budget; request logging to stdout.
# Modified by palak: Groq fallback errors; 429 says daily Gemini quota vs per-minute limit.
"""FastAPI surface for the Incident Copilot."""

from __future__ import annotations

import logging
import math
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager

import groq
import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from google.genai import errors as genai_errors
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError,
    GoogleRateLimitError,
)
from pydantic import BaseModel

# Importing copilot.agent.copilot also loads .env, so the key check below sees it.
from copilot.agent.copilot import (
    GEMINI_MAX_ATTEMPTS,
    LLM_MAX_ATTEMPTS,
    PROVIDER_KEY_ENV,
    RESOURCE_EXHAUSTED,
    AgentTimeoutError,
    LLMUnavailableError,
    fallback_model_name,
    gemini_cooldown_s,
    groq_model_name,
    is_gemini_daily_quota,
    llm_provider,
    llm_timeout_s,
    retry_delay_s,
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
            "LLM provider=%s fallback_model=%s groq_model=%s request_timeout=%.0fs "
            "attempts=%d gemini_cooldown=%.0fs",
            provider, fallback_model_name() or "none", groq_model_name() or "none",
            llm_timeout_s(), GEMINI_MAX_ATTEMPTS if provider == "gemini" else LLM_MAX_ATTEMPTS,
            gemini_cooldown_s(),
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
_LLM_HOSTS = {
    "mistral.ai": "Mistral",
    "generativelanguage.googleapis.com": "Gemini",
    "groq.com": "Groq",
}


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


def _retry_after_header(delays: list[float | None]) -> dict[str, str] | None:
    """Retry-After from the shortest delay a provider gave, if any."""
    known = [d for d in delays if d is not None]
    return {"Retry-After": str(math.ceil(min(known)))} if known else None


DAILY_QUOTA_DETAIL = "Daily Gemini quota used up, resets at midnight Pacific time."
PER_MINUTE_DETAIL = (
    "Gemini API per-minute rate limit reached (RESOURCE_EXHAUSTED). Wait a minute and retry."
)


def _rate_limit_error(exc: LLMUnavailableError) -> HTTPException:
    """HTTP 429 for a call every model failed, at least one with a rate limit."""
    gemini = [f for f in exc.failures if f.provider == "gemini"]
    per_minute = [f for f in gemini if f.reason == RESOURCE_EXHAUSTED and not f.daily_quota]
    parts = []
    # Each Gemini model has its own quota: one can be out for the day, the other
    # rate-limited per minute.
    if exc.gemini_daily_quota:
        parts.append(DAILY_QUOTA_DETAIL)
    if per_minute:
        parts.append(PER_MINUTE_DETAIL)
    if not parts:
        parts.extend(f"Gemini model {f.model} failed ({f.reason})." for f in gemini)
    for f in exc.failures:
        if f.provider == "groq":
            what = "per-minute rate limit reached" if f.reason == RESOURCE_EXHAUSTED else f.reason
            parts.append(f"Groq fallback {f.model} also failed: {what}.")
    rate_limited = [f for f in exc.failures if f.reason == RESOURCE_EXHAUSTED and not f.daily_quota]
    return HTTPException(
        status_code=429,
        detail=" ".join(parts),
        headers=_retry_after_header([retry_delay_s(f.error) for f in rate_limited]),
    )


def _llm_http_error(exc: BaseException) -> HTTPException | None:
    """The HTTP error for an LLM API failure, or None if exc is not one."""
    if isinstance(exc, LLMUnavailableError):
        return _rate_limit_error(exc) if exc.rate_limited else _llm_http_error(exc.last)
    if isinstance(exc, httpx.HTTPStatusError):
        provider = _llm_provider_for(exc)
        if provider is None:
            return None
        if exc.response.status_code == 429:
            retry_after = exc.response.headers.get("Retry-After")
            return HTTPException(
                status_code=429,
                detail=f"{provider} API rate limit reached. Wait a few seconds and retry.",
                headers={"Retry-After": retry_after} if retry_after else None,
            )
        return HTTPException(
            status_code=502,
            detail=f"{provider} API returned HTTP {exc.response.status_code}.",
        )
    if isinstance(exc, httpx.RequestError):
        provider = _llm_provider_for(exc)
        if provider is None:
            return None
        return HTTPException(
            status_code=502,
            detail=f"Could not reach the {provider} API ({type(exc).__name__}).",
        )
    if isinstance(exc, groq.APIStatusError):
        if exc.status_code == 429:
            return HTTPException(
                status_code=429,
                detail="Groq API rate limit reached. Wait a few seconds and retry.",
                headers=_retry_after_header([retry_delay_s(exc)]),
            )
        return HTTPException(status_code=502, detail=f"Groq API returned HTTP {exc.status_code}.")
    if isinstance(exc, groq.APIConnectionError):  # timeouts included
        return HTTPException(
            status_code=502, detail=f"Could not reach the Groq API ({type(exc).__name__}).",
        )
    if isinstance(exc, (ChatGoogleGenerativeAIError, genai_errors.APIError)):
        api_err = _genai_api_error(exc)
        code = api_err.code if api_err else None
        status = api_err.status if api_err else None
        if isinstance(exc, GoogleRateLimitError) or code == 429 or "RESOURCE_EXHAUSTED" in str(exc):
            daily = is_gemini_daily_quota(exc)
            return HTTPException(
                status_code=429,
                detail=DAILY_QUOTA_DETAIL if daily else PER_MINUTE_DETAIL,
                headers=None if daily else _retry_after_header([retry_delay_s(exc)]),
            )
        what = f"{status or 'error'} (HTTP {code})" if code else type(exc).__name__
        return HTTPException(status_code=502, detail=f"Gemini API returned {what}.")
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
    except Exception as exc:
        http_error = _llm_http_error(exc)
        if http_error is None:
            raise
        raise http_error from exc
