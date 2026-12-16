# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: Mistral API (ChatMistralAI) instead of Ollama.
# Modified by palak: Google Gemini as a second LLM provider (LLM_PROVIDER).
# Modified by palak: LLM request timeout (LLM_TIMEOUT_S), per-call logging, total time budget (504).
# Modified by palak: GEMINI_FALLBACK_MODEL for calls the main model fails with 503 / deadline.
# Modified by palak: Groq (ChatGroq) as the last fallback; 429 falls back; per-model
# daily-quota skip.
# Modified by palak: circuit breaker (GEMINI_COOLDOWN_S); Gemini makes 2 attempts.
"""LangChain agent wiring — ChatMistralAI or ChatGoogleGenerativeAI + the four retrieval tools.

The provider is chosen by LLM_PROVIDER ("gemini" by default, or "mistral").
With Gemini, each LLM call goes through a fallback chain: GEMINI_MODEL, then
GEMINI_FALLBACK_MODEL (if set), then Groq's GROQ_MODEL (if GROQ_API_KEY is set).
A call moves to the next model on 503 UNAVAILABLE, DEADLINE_EXCEEDED, a timeout or
429 RESOURCE_EXHAUSTED (429 without retrying the same model).

Circuit breaker: a Gemini model that fails a call that way is skipped, on its own,
for the rest of the run and for GEMINI_COOLDOWN_S (default 300s), so later calls go
straight to the next model instead of waiting on it again. A daily-quota 429 skips
the model for GEMINI_DAILY_QUOTA_SKIP_S (600s) instead. Skips are in memory.

Public surface:
    diagnose(query: str) -> dict
        Run the agent end-to-end and return a structured result the API/UI
        can render: final answer, the model that gave it, ordered list of tool
        calls, tool results.
        Raises AgentTimeoutError when the run passes AGENT_TIMEOUT_S (default 240).
"""

from __future__ import annotations

import contextvars
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from uuid import UUID

import groq
import httpx
from dotenv import load_dotenv
from google.genai import errors as genai_errors
from google.genai.types import HttpOptions, HttpRetryOptions
from langchain.agents import create_agent
from langchain.agents.middleware import after_model, wrap_model_call
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI

from copilot.agent.tools import ALL_TOOLS
from copilot.log import demote_to_debug

load_dotenv()

log = logging.getLogger(__name__)

# Expected once Groq has answered a call: its reasoning is not replayed to Gemini.
demote_to_debug("langchain_google_genai.chat_models", "Dropping reasoning block")

DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_MISTRAL_MODEL = "mistral-small-latest"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

# Provider name -> env var holding its API key.
PROVIDER_KEY_ENV = {"mistral": "MISTRAL_API_KEY", "gemini": "GEMINI_API_KEY"}

# Per HTTP request to the LLM API, overridable with LLM_TIMEOUT_S. An overloaded Gemini
# model often holds the first attempt until the deadline and answers the retry in ~2.5s,
# so a short timeout with more attempts beats one long wait. Gemini sends the timeout to
# Google as the request deadline (504 DEADLINE_EXCEEDED); Mistral raises
# httpx.ReadTimeout. Both reach the API as HTTP 502 once the attempts run out.
DEFAULT_LLM_TIMEOUT_S = 20.0

# Total attempts per call, timeouts included (Mistral).
LLM_MAX_ATTEMPTS = 3

# Total attempts per call for Gemini: one retry, so a stuck model costs at most about
# 2 x LLM_TIMEOUT_S before the call moves on (and the circuit breaker skips it).
GEMINI_MAX_ATTEMPTS = 2

# Groq SDK retries (extra attempts after the first), as langchain-groq counts them.
GROQ_MAX_RETRIES = 2

# HTTP codes the Gemini SDK retries on the same model. 429 is left out: a rate-limited
# call goes straight to the next model in the fallback chain instead.
GEMINI_RETRY_HTTP_CODES = (408, 500, 502, 503, 504)

# A Gemini 429 whose retry delay is longer than this means the daily quota is used up
# (a per-minute limit asks for seconds). That model is then skipped for this long.
DAILY_QUOTA_RETRY_DELAY_S = 120.0
GEMINI_DAILY_QUOTA_SKIP_S = 600.0

# Circuit breaker: how long a Gemini model that failed a call (503, deadline, timeout,
# 429) is skipped. Overridable with GEMINI_COOLDOWN_S.
DEFAULT_GEMINI_COOLDOWN_S = 300.0

# Total time for one agent run. Stays under Cloud Run's 300s request timeout so the
# API can answer 504 itself instead of Cloud Run cutting the connection.
DEFAULT_AGENT_TIMEOUT_S = 240.0

SYSTEM_PROMPT = """\
You are an AI on-call assistant for a software engineering team. The user
will paste an alert or describe a live production symptom. Your job is to
ground your answer in the team's incident history and runbooks, not in
general knowledge.

You have four tools. Use them like this:

1. If the user names a specific service, region, or category, use
   `find_similar_incidents_filtered` with those filters. Otherwise use
   `find_similar_incidents` to scan all history.
2. After you find a likely-similar past incident, call
   `get_runbooks_for_incident` with that incident_id to retrieve the
   actual playbook the team used last time.
3. If the user asks who to page or who owns the service, call
   `get_service_owner`.
4. Combine the retrieved facts into a short, actionable answer:
   - 1 sentence on the most likely cause (cite the incident_id).
   - The 2–4 concrete next steps from the runbook(s).
   - Who to page (team + on-call handle), if applicable.

Cite incident_ids and runbook titles in your final answer. If a tool
returns no results, say so explicitly — do NOT invent incidents.
"""


def llm_provider() -> str:
    """The selected provider from LLM_PROVIDER, validated."""
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower() or DEFAULT_LLM_PROVIDER
    if provider not in PROVIDER_KEY_ENV:
        raise RuntimeError(
            f"LLM_PROVIDER must be 'mistral' or 'gemini', got {provider!r}. Fix it in .env."
        )
    return provider


def llm_timeout_s() -> float:
    raw = os.environ.get("LLM_TIMEOUT_S", "").strip()
    return float(raw) if raw else DEFAULT_LLM_TIMEOUT_S


def gemini_cooldown_s() -> float:
    raw = os.environ.get("GEMINI_COOLDOWN_S", "").strip()
    return float(raw) if raw else DEFAULT_GEMINI_COOLDOWN_S


def _mistral_model() -> ChatMistralAI:
    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "MISTRAL_API_KEY is not set (LLM_PROVIDER=mistral). Create a key at "
            "https://console.mistral.ai and put it in .env (see .env.example) or "
            "export it in your shell."
        )
    return ChatMistralAI(
        api_key=api_key,
        model=os.environ.get("MISTRAL_MODEL", DEFAULT_MISTRAL_MODEL),
        temperature=0.0,
        # ChatMistralAI takes whole seconds.
        timeout=math.ceil(llm_timeout_s()),
        # Total attempts. Retries cover network errors, timeouts included; a 429 is
        # raised straight away (the API maps it to an HTTP 429 response).
        max_retries=LLM_MAX_ATTEMPTS,
        # Free tier allows 1 request/second. Every LLM call in an agent run goes
        # through this limiter, and _model() is cached, so it is shared by all requests.
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=0.9,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        ),
    )


class _GeminiChat(ChatGoogleGenerativeAI):
    """ChatGoogleGenerativeAI whose SDK retries leave out 429 (GEMINI_RETRY_HTTP_CODES).

    langchain-google-genai turns max_retries into HttpRetryOptions(attempts=...), which
    retries 429 as well; a per-request http_options with retry_options takes its place.
    """

    def _prepare_request(self, messages, **kwargs):
        kwargs.setdefault(
            "http_options",
            HttpOptions(retry_options=HttpRetryOptions(
                attempts=self.max_retries,
                http_status_codes=list(GEMINI_RETRY_HTTP_CODES),
            )),
        )
        return super()._prepare_request(messages, **kwargs)


def _gemini_model(model: str | None = None) -> ChatGoogleGenerativeAI:
    """The Gemini chat model: GEMINI_MODEL, or `model` (used for the fallback)."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set (LLM_PROVIDER=gemini). Create a key at "
            "https://aistudio.google.com/apikey and put it in .env (see .env.example) "
            "or export it in your shell."
        )
    return _GeminiChat(
        # Passed explicitly so GEMINI_API_KEY wins over any GOOGLE_API_KEY in the env.
        api_key=api_key,
        model=model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        temperature=0.0,
        timeout=llm_timeout_s(),
        # Total attempts, not extra retries (Google SDK): 2 means one retry. The SDK
        # retries 5xx and timeouts, then raises; 429 is not retried (see _GeminiChat).
        max_retries=GEMINI_MAX_ATTEMPTS,
        # ~9 requests/minute keeps an agent run (several LLM calls) inside the free
        # tier's per-minute limit, which Google counts per model. Shared by all
        # requests, as _model() and _fallback_model() are cached.
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=0.15,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        ),
    )


@lru_cache(maxsize=1)
def _model() -> BaseChatModel:
    if llm_provider() == "gemini":
        return _gemini_model()
    return _mistral_model()


def fallback_model_name() -> str | None:
    """GEMINI_FALLBACK_MODEL, if set and LLM_PROVIDER is gemini."""
    name = os.environ.get("GEMINI_FALLBACK_MODEL", "").strip()
    if not name:
        return None
    if llm_provider() != "gemini":
        log.warning("GEMINI_FALLBACK_MODEL=%s is ignored: LLM_PROVIDER is not gemini.", name)
        return None
    return name


@lru_cache(maxsize=1)
def _fallback_model() -> BaseChatModel | None:
    name = fallback_model_name()
    return _gemini_model(name) if name else None


def groq_model_name() -> str | None:
    """GROQ_MODEL (default openai/gpt-oss-120b) if GROQ_API_KEY is set and LLM_PROVIDER is gemini."""
    if not os.environ.get("GROQ_API_KEY", "").strip():
        return None
    if llm_provider() != "gemini":
        log.warning("GROQ_API_KEY is ignored: the Groq fallback is used with LLM_PROVIDER=gemini.")
        return None
    return os.environ.get("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL


@lru_cache(maxsize=1)
def _groq_model() -> BaseChatModel | None:
    """The Groq chat model, last in the fallback chain, or None if GROQ_API_KEY is unset."""
    name = groq_model_name()
    if name is None:
        return None
    return ChatGroq(
        api_key=os.environ["GROQ_API_KEY"].strip(),
        model=name,
        temperature=0.0,
        timeout=llm_timeout_s(),
        # Extra attempts after the first (Groq SDK): network errors, timeouts, 429, 5xx.
        max_retries=GROQ_MAX_RETRIES,
        # Its own bucket, separate from Gemini's: ~24 requests/minute.
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=0.4,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        ),
    )


# Fallback reasons: why a call moved on to the next model.
UNAVAILABLE = "UNAVAILABLE"
DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"
RESOURCE_EXHAUSTED = "RESOURCE_EXHAUSTED"
GEMINI_DAILY_QUOTA = "GEMINI_DAILY_QUOTA"
_REASON_BY_CODE = {503: UNAVAILABLE, 504: DEADLINE_EXCEEDED, 429: RESOURCE_EXHAUSTED}


def _error_chain(exc: BaseException, depth: int = 5):
    """exc and its __cause__s: langchain-google-genai re-raises the SDK's errors."""
    seen: BaseException | None = exc
    for _ in range(depth):
        if seen is None:
            return
        yield seen
        seen = seen.__cause__


def _fallback_reason(exc: BaseException) -> str | None:
    """UNAVAILABLE, DEADLINE_EXCEEDED or RESOURCE_EXHAUSTED if exc should move the call to
    the next model, else None (request errors and other failures another model would
    not fix). A client-side timeout counts as DEADLINE_EXCEEDED.
    """
    for e in _error_chain(exc):
        if isinstance(e, genai_errors.APIError):
            if e.status in (UNAVAILABLE, DEADLINE_EXCEEDED, RESOURCE_EXHAUSTED):
                return e.status
            return _REASON_BY_CODE.get(e.code)
        if isinstance(e, groq.APIStatusError):
            return _REASON_BY_CODE.get(e.status_code)
        if isinstance(e, (httpx.TimeoutException, groq.APITimeoutError)):
            return DEADLINE_EXCEEDED
    return None


def retry_delay_s(exc: BaseException) -> float | None:
    """The retry delay the provider gave with a 429, in seconds, if any.

    Gemini: the google.rpc.RetryInfo detail ("retryDelay": "33s"). Groq: Retry-After.
    """
    for e in _error_chain(exc):
        if isinstance(e, genai_errors.APIError):
            body: Any = e.details
            if not isinstance(body, dict):
                return None
            for d in body.get("error", body).get("details") or []:
                if isinstance(d, dict) and str(d.get("@type", "")).endswith("RetryInfo"):
                    try:
                        return float(str(d.get("retryDelay", "")).rstrip("s"))
                    except ValueError:
                        return None
            return None
        if isinstance(e, groq.APIStatusError):
            try:
                return float(e.response.headers.get("retry-after", ""))
            except ValueError:
                return None
    return None


def is_gemini_daily_quota(exc: BaseException) -> bool:
    """A Gemini 429 with a retry delay over DAILY_QUOTA_RETRY_DELAY_S: the daily quota."""
    if not any(isinstance(e, genai_errors.APIError) for e in _error_chain(exc)):
        return False
    delay = retry_delay_s(exc)
    return (
        _fallback_reason(exc) == RESOURCE_EXHAUSTED
        and delay is not None
        and delay > DAILY_QUOTA_RETRY_DELAY_S
    )


@dataclass(frozen=True)
class ModelFailure:
    """One model's failed attempt at a call, in the fallback chain."""

    model: str
    provider: str  # "gemini" or "groq"
    reason: str  # UNAVAILABLE, DEADLINE_EXCEEDED or RESOURCE_EXHAUSTED
    error: BaseException
    daily_quota: bool = False


class LLMUnavailableError(RuntimeError):
    """Every model in the fallback chain failed a call (503, deadline, timeout or 429)."""

    def __init__(self, failures: list[ModelFailure], skipped: dict[str, str] | None = None):
        self.failures = failures
        # Gemini models not tried, by why they were skipped: SKIP_DAILY_QUOTA or SKIP_COOLDOWN.
        self.skipped = skipped or {}
        # None when every model was skipped and none was called.
        self.last = failures[-1].error if failures else None
        summary = ", ".join(
            [f"{m}: skipped ({why})" for m, why in self.skipped.items()]
            + [f"{f.model}: {f.reason}" for f in failures]
        )
        super().__init__(f"Every LLM failed this call ({summary}).")

    @property
    def gemini_daily_quota(self) -> bool:
        return SKIP_DAILY_QUOTA in self.skipped.values() or any(
            f.daily_quota for f in self.failures
        )

    @property
    def rate_limited(self) -> bool:
        return self.gemini_daily_quota or any(
            f.reason == RESOURCE_EXHAUSTED for f in self.failures
        )


# Why a Gemini model is skipped (the reason= of llm.skip).
SKIP_COOLDOWN = "cooldown"
SKIP_DAILY_QUOTA = "daily_quota"


@dataclass(frozen=True)
class _Skip:
    until: float  # time.monotonic()
    daily_quota: bool


# Circuit breaker state, per Gemini model name: process-wide skips that last until a
# time, and per agent run (in _run_state) the models skipped for the rest of the run.
_gemini_skip_until: dict[str, _Skip] = {}
_gemini_skip_lock = threading.Lock()
_run_state: contextvars.ContextVar[dict | None] = contextvars.ContextVar("llm_run_state", default=None)


def _clock(until: float) -> str:
    """A time.monotonic() deadline as local wall-clock HH:MM:SS."""
    return time.strftime("%H:%M:%S", time.localtime(time.time() + until - time.monotonic()))


def _skip_state(name: str) -> tuple[str, str] | None:
    """(reason, until) if Gemini model `name` is skipped now, else None."""
    with _gemini_skip_lock:
        skip = _gemini_skip_until.get(name)
    if skip is not None and time.monotonic() < skip.until:
        return (SKIP_DAILY_QUOTA if skip.daily_quota else SKIP_COOLDOWN), _clock(skip.until)
    run = _run_state.get()
    if run is not None and name in run["skip"]:
        return (SKIP_DAILY_QUOTA if run["skip"][name] else SKIP_COOLDOWN), "end_of_run"
    return None


def _open_breaker(name: str, reason: str, daily_quota: bool) -> None:
    """Skip Gemini model `name` for the rest of the run and for its cooldown."""
    seconds = GEMINI_DAILY_QUOTA_SKIP_S if daily_quota else gemini_cooldown_s()
    run = _run_state.get()
    if run is not None:
        run["skip"][name] = run["skip"].get(name, False) or daily_quota
    now = time.monotonic()
    with _gemini_skip_lock:
        old = _gemini_skip_until.get(name)
        if old is not None and old.until > now + seconds:
            return  # already skipped for longer (a daily quota outlasts a cooldown)
        skip = _Skip(until=now + seconds, daily_quota=daily_quota)
        _gemini_skip_until[name] = skip
    log.warning(
        "llm.cooldown model=%s reason=%s seconds=%.0f until=%s",
        name, GEMINI_DAILY_QUOTA if daily_quota else reason, seconds, _clock(skip.until),
    )


def _model_name(model: BaseChatModel) -> str:
    return str(getattr(model, "model", None) or getattr(model, "model_name", None) or "?")


def _as_plain_text(messages: list[Any]) -> list[Any]:
    """AI messages with Gemini content blocks turned into plain text, for Groq.

    Gemini 3+ answers in content blocks with extra fields (thought signatures) that
    Groq's OpenAI-style API does not take; tool calls are kept as they are.
    """
    return [
        m.model_copy(update={"content": str(m.text)})
        if isinstance(m, AIMessage) and isinstance(m.content, list)
        else m
        for m in messages
    ]


def _fallback_middleware(gemini_fallback: BaseChatModel | None, groq_model: BaseChatModel | None):
    """Run each model call down the chain: main model, Gemini fallback, Groq."""

    def request_for(request, model):
        if model is groq_model:
            return request.override(model=model, messages=_as_plain_text(request.messages))
        if model is request.model:
            return request
        return request.override(model=model)

    @wrap_model_call
    def _fallback_chain(request, handler):
        models = [m for m in (request.model, gemini_fallback, groq_model) if m is not None]
        chain = []
        skipped: dict[str, str] = {}
        for m in models:
            state = None if m is groq_model else _skip_state(_model_name(m))
            if state is None:
                chain.append(m)
                continue
            skipped[_model_name(m)] = state[0]
            log.info("llm.skip model=%s reason=%s until=%s", _model_name(m), *state)
        if not chain:
            # Only Gemini models, all skipped. One merely cooling down is still tried
            # (better a slow answer than none); one out of daily quota is not.
            chain = [m for m in models if skipped[_model_name(m)] == SKIP_COOLDOWN]
            for m in chain:
                log.warning("llm.skip_ignored model=%s reason=no_other_model", _model_name(m))
                del skipped[_model_name(m)]
        if not chain:
            log.warning("llm.unavailable skipped=%s", ",".join(skipped))
            raise LLMUnavailableError([], skipped)
        if skipped and chain[0] is not request.model:
            first = next(iter(skipped))
            log.warning(
                "llm.fallback from=%s to=%s reason=%s",
                first, _model_name(chain[0]),
                GEMINI_DAILY_QUOTA if skipped[first] == SKIP_DAILY_QUOTA else "COOLDOWN",
            )
        failures: list[ModelFailure] = []
        for i, model in enumerate(chain):
            try:
                return handler(request_for(request, model))
            except Exception as exc:
                reason = _fallback_reason(exc)
                if reason is None:
                    raise
                is_groq = model is groq_model
                daily = not is_groq and is_gemini_daily_quota(exc)
                failures.append(ModelFailure(
                    model=_model_name(model), provider="groq" if is_groq else "gemini",
                    reason=reason, error=exc, daily_quota=daily,
                ))
                if not is_groq:
                    _open_breaker(_model_name(model), reason, daily)  # this model only
                if i + 1 == len(chain):
                    raise LLMUnavailableError(failures, skipped) from exc
                log.warning(
                    "llm.fallback from=%s to=%s reason=%s",
                    _model_name(model), _model_name(chain[i + 1]),
                    GEMINI_DAILY_QUOTA if daily else reason,
                )
        raise AssertionError("unreachable")

    return _fallback_chain


@lru_cache(maxsize=1)
def _agent():
    middleware = []
    if llm_provider() == "gemini":
        # Also with no fallback model: a failure is then raised as LLMUnavailableError,
        # which tells the API whether a 429 is the daily or the per-minute limit.
        middleware.append(_fallback_middleware(_fallback_model(), _groq_model()))
    middleware.append(_final_answer_as_text)
    return create_agent(
        model=_model(),
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
    )


@after_model
def _final_answer_as_text(state, runtime) -> dict | None:
    """Turn a final answer given as content blocks into plain text.

    Gemini 3+ models return AIMessage.content as a list of blocks
    ([{"type": "text", "text": ...}]), which _flatten() would str() into a raw
    list. Only the final answer (no tool calls) is rewritten: earlier messages
    keep their blocks, which carry the signatures Gemini needs on tool-call turns.
    Mistral returns plain strings, so this is a no-op there.
    """
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and not last.tool_calls and isinstance(last.content, list):
        # Same id, so the messages reducer replaces the message instead of appending.
        return {"messages": [last.model_copy(update={"content": str(last.text)})]}
    return None


def _flatten(messages: list[Any]) -> dict:
    """Pull final answer + tool-call trace out of the agent's message log."""
    tool_calls: list[dict] = []
    tool_results: list[dict] = []
    final_answer = ""
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in getattr(m, "tool_calls", []) or []:
                tool_calls.append({"name": tc.get("name"), "args": tc.get("args")})
            if m.content and not getattr(m, "tool_calls", None):
                final_answer = m.content if isinstance(m.content, str) else str(m.content)
        elif isinstance(m, ToolMessage):
            tool_results.append({"name": m.name, "result": m.content})
    return {
        "answer": final_answer,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
    }


class AgentTimeoutError(RuntimeError):
    """The agent run passed its time budget (AGENT_TIMEOUT_S)."""

    def __init__(self, budget_s: float):
        super().__init__(f"Agent run passed its {budget_s:.0f}s budget.")
        self.budget_s = budget_s


def agent_timeout_s() -> float:
    raw = os.environ.get("AGENT_TIMEOUT_S", "").strip()
    return float(raw) if raw else DEFAULT_AGENT_TIMEOUT_S


def _truncate(value: Any, limit: int = 200) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


class _LogCallbacks(BaseCallbackHandler):
    """Logs each LLM call and tool call with its duration. One instance per run."""

    def __init__(self) -> None:
        self._started: dict[UUID, float] = {}
        self._tool_names: dict[UUID, str] = {}
        self._llm_models: dict[UUID, str] = {}
        self.llm_calls = 0
        self.tool_calls = 0
        # The model of the last call that answered: the one that gave the final answer.
        self.answered_by: str | None = None

    def _elapsed(self, run_id: UUID) -> float:
        return time.perf_counter() - self._started.pop(run_id, time.perf_counter())

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        self.llm_calls += 1
        self._started[run_id] = time.perf_counter()
        model = (metadata or {}).get("ls_model_name", "?")
        self._llm_models[run_id] = model
        log.info(
            "llm.start call=%d model=%s messages=%d",
            self.llm_calls, model, len(messages[0]) if messages else 0,
        )

    def on_llm_end(self, response, *, run_id, **kwargs):
        # Includes any wait in the client-side rate limiter.
        elapsed = self._elapsed(run_id)
        model = self._llm_models.pop(run_id, "?")
        self.answered_by = model
        message = getattr(response.generations[0][0], "message", None) if response.generations else None
        tool_calls = [tc["name"] for tc in getattr(message, "tool_calls", None) or []]
        usage = getattr(message, "usage_metadata", None) or {}
        log.info(
            "llm.end model=%s duration=%.2fs next=%s tokens_in=%s tokens_out=%s",
            model, elapsed, ",".join(tool_calls) if tool_calls else "final_answer",
            usage.get("input_tokens", "?"), usage.get("output_tokens", "?"),
        )

    def on_llm_error(self, error, *, run_id, **kwargs):
        log.warning(
            "llm.error model=%s duration=%.2fs error=%s: %s",
            self._llm_models.pop(run_id, "?"), self._elapsed(run_id),
            type(error).__name__, _truncate(error),
        )

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self.tool_calls += 1
        name = (serialized or {}).get("name") or kwargs.get("name") or "?"
        self._started[run_id] = time.perf_counter()
        self._tool_names[run_id] = name
        log.info("tool.start name=%s input=%s", name, _truncate(input_str))

    def on_tool_end(self, output, *, run_id, **kwargs):
        name = self._tool_names.pop(run_id, "?")
        log.info("tool.end name=%s duration=%.2fs", name, self._elapsed(run_id))

    def on_tool_error(self, error, *, run_id, **kwargs):
        name = self._tool_names.pop(run_id, "?")
        log.warning(
            "tool.error name=%s duration=%.2fs error=%s: %s",
            name, self._elapsed(run_id), type(error).__name__, _truncate(error),
        )


class _Deadline(BaseCallbackHandler):
    """Stops the run at its next LLM or tool call once the budget is spent.

    diagnose() stops waiting at the deadline; this makes the abandoned run stop
    spending LLM quota instead of carrying on in the background.
    """

    raise_error = True  # let AgentTimeoutError out of the callback manager

    def __init__(self, deadline: float, budget_s: float) -> None:
        self._deadline = deadline
        self._budget_s = budget_s

    def _check(self) -> None:
        if time.monotonic() >= self._deadline:
            raise AgentTimeoutError(self._budget_s)

    def on_chat_model_start(self, *args, **kwargs):
        self._check()

    def on_tool_start(self, *args, **kwargs):
        self._check()


# Runs agents off the request thread, so diagnose() can stop waiting at the deadline
# while an LLM call is still in flight. Sized for Cloud Run's default concurrency.
_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="agent")


def _run_agent(query: str, callbacks: list[BaseCallbackHandler]) -> list[Any]:
    _run_state.set({"skip": {}})  # this worker's context: one run (model -> daily quota)
    result = _agent().invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"callbacks": callbacks},
    )
    return result.get("messages", [])


def diagnose(query: str, budget_s: float | None = None) -> dict:
    """Run the agent on a free-text incident description, return structured trace + answer.

    "model" in the result is the model that gave the final answer: the main model,
    GEMINI_FALLBACK_MODEL or GROQ_MODEL, whichever answered the last call.

    Raises AgentTimeoutError if the run takes longer than budget_s
    (default: AGENT_TIMEOUT_S, or 240s).
    """
    budget = agent_timeout_s() if budget_s is None else budget_s
    start = time.monotonic()
    logs = _LogCallbacks()
    callbacks = [logs, _Deadline(start + budget, budget)]
    log.info("agent.start provider=%s budget=%.0fs", llm_provider(), budget)
    # copy_context so the worker thread's log lines keep this request's id.
    future = _executor.submit(contextvars.copy_context().run, _run_agent, query, callbacks)
    # wait() rather than result(timeout=): on 3.11+ futures' TimeoutError is the builtin
    # one, so a TimeoutError raised inside the run would look like the budget running out.
    wait([future], timeout=budget)
    if not future.done():
        log.warning(
            "agent.timeout after %.2fs (budget %.0fs) llm_calls=%d tool_calls=%d; "
            "the run stops at its next LLM or tool call",
            time.monotonic() - start, budget, logs.llm_calls, logs.tool_calls,
        )
        raise AgentTimeoutError(budget)
    try:
        messages = future.result()
    except AgentTimeoutError:
        log.warning("agent.timeout after %.2fs (budget %.0fs)", time.monotonic() - start, budget)
        raise
    log.info(
        "agent.end duration=%.2fs llm_calls=%d tool_calls=%d model=%s",
        time.monotonic() - start, logs.llm_calls, logs.tool_calls, logs.answered_by,
    )
    return {"model": logs.answered_by, **_flatten(messages)}


__all__ = ["SYSTEM_PROMPT", "AgentTimeoutError", "LLMUnavailableError", "diagnose"]
