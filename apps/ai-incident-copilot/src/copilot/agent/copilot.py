# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: Mistral API (ChatMistralAI) instead of Ollama.
# Modified by palak: Google Gemini as a second LLM provider (LLM_PROVIDER).
# Modified by palak: LLM request timeout (LLM_TIMEOUT_S), per-call logging, total time budget (504).
# Modified by palak: GEMINI_FALLBACK_MODEL for calls the main model fails with 503 / deadline.
"""LangChain agent wiring — ChatMistralAI or ChatGoogleGenerativeAI + the four retrieval tools.

The provider is chosen by LLM_PROVIDER ("gemini" by default, or "mistral").
With Gemini, GEMINI_FALLBACK_MODEL (optional) answers a call that the main model
fails with 503 UNAVAILABLE or a deadline, after the client's own retries.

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
import time
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from typing import Any
from uuid import UUID

import httpx
from dotenv import load_dotenv
from google.genai import errors as genai_errors
from langchain.agents import create_agent
from langchain.agents.middleware import after_model, wrap_model_call
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI

from copilot.agent.tools import ALL_TOOLS

load_dotenv()

log = logging.getLogger(__name__)

DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_MISTRAL_MODEL = "mistral-small-latest"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

# Provider name -> env var holding its API key.
PROVIDER_KEY_ENV = {"mistral": "MISTRAL_API_KEY", "gemini": "GEMINI_API_KEY"}

# Per HTTP request to the LLM API, overridable with LLM_TIMEOUT_S. An overloaded Gemini
# model often holds the first attempt until the deadline and answers the retry in ~2.5s,
# so a short timeout with more attempts beats one long wait. Gemini sends the timeout to
# Google as the request deadline (504 DEADLINE_EXCEEDED); Mistral raises
# httpx.ReadTimeout. Both reach the API as HTTP 502 once the attempts run out.
DEFAULT_LLM_TIMEOUT_S = 20.0

# Total attempts per call, timeouts included, in both clients: with the default timeout
# one call gives up after ~65s, or ~130s when a Gemini fallback model also fails.
LLM_MAX_ATTEMPTS = 3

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


def _gemini_model(model: str | None = None) -> ChatGoogleGenerativeAI:
    """The Gemini chat model: GEMINI_MODEL, or `model` (used for the fallback)."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set (LLM_PROVIDER=gemini). Create a key at "
            "https://aistudio.google.com/apikey and put it in .env (see .env.example) "
            "or export it in your shell."
        )
    return ChatGoogleGenerativeAI(
        # Passed explicitly so GEMINI_API_KEY wins over any GOOGLE_API_KEY in the env.
        api_key=api_key,
        model=model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        temperature=0.0,
        timeout=llm_timeout_s(),
        # Total attempts, not extra retries (Google SDK). The SDK retries 429, 5xx and
        # timeouts, then raises (the API maps 429 to HTTP 429, the rest to HTTP 502).
        max_retries=LLM_MAX_ATTEMPTS,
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


def _overload_reason(exc: BaseException) -> str | None:
    """"UNAVAILABLE" or "DEADLINE_EXCEEDED" if exc means the model is overloaded, else None.

    Looks through the __cause__ chain: langchain-google-genai re-raises the SDK's
    errors. A client-side timeout counts as DEADLINE_EXCEEDED. Rate limits (429) and
    request errors (4xx) do not count: another model would not help with those.
    """
    seen: BaseException | None = exc
    for _ in range(5):
        if seen is None:
            break
        if isinstance(seen, genai_errors.APIError):
            if seen.code == 503 or seen.status == "UNAVAILABLE":
                return "UNAVAILABLE"
            if seen.code == 504 or seen.status == "DEADLINE_EXCEEDED":
                return "DEADLINE_EXCEEDED"
            return None
        if isinstance(seen, httpx.TimeoutException):
            return "DEADLINE_EXCEEDED"
        seen = seen.__cause__
    return None


def _model_name(model: BaseChatModel) -> str:
    return str(getattr(model, "model", None) or getattr(model, "model_name", None) or "?")


def _fallback_middleware(fallback: BaseChatModel):
    """Retry one model call with `fallback` when the main model is overloaded."""

    @wrap_model_call
    def _fallback_on_overload(request, handler):
        try:
            return handler(request)
        except Exception as exc:
            reason = _overload_reason(exc)
            if reason is None:
                raise
            log.warning(
                "llm.fallback from=%s to=%s reason=%s",
                _model_name(request.model), _model_name(fallback), reason,
            )
            return handler(request.override(model=fallback))

    return _fallback_on_overload


@lru_cache(maxsize=1)
def _agent():
    middleware = []
    fallback = _fallback_model()
    if fallback is not None:
        middleware.append(_fallback_middleware(fallback))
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
    result = _agent().invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"callbacks": callbacks},
    )
    return result.get("messages", [])


def diagnose(query: str, budget_s: float | None = None) -> dict:
    """Run the agent on a free-text incident description, return structured trace + answer.

    "model" in the result is the model that gave the final answer: the main model,
    or GEMINI_FALLBACK_MODEL if that last call fell back.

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


__all__ = ["AgentTimeoutError", "diagnose", "SYSTEM_PROMPT"]
