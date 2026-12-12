# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: Mistral API (ChatMistralAI) instead of Ollama.
# Modified by palak: Google Gemini as a second LLM provider (LLM_PROVIDER).
"""LangChain agent wiring — ChatMistralAI or ChatGoogleGenerativeAI + the four retrieval tools.

The provider is chosen by LLM_PROVIDER ("gemini" by default, or "mistral").

Public surface:
    diagnose(query: str) -> dict
        Run the agent end-to-end and return a structured result the API/UI
        can render: final answer, ordered list of tool calls, tool results.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import after_model
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI

from copilot.agent.tools import ALL_TOOLS

load_dotenv()

DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_MISTRAL_MODEL = "mistral-small-latest"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

# Provider name -> env var holding its API key.
PROVIDER_KEY_ENV = {"mistral": "MISTRAL_API_KEY", "gemini": "GEMINI_API_KEY"}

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
        # Retries cover network errors only; a 429 is raised straight away
        # (the API maps it to an HTTP 429 response).
        max_retries=3,
        # Free tier allows 1 request/second. Every LLM call in an agent run goes
        # through this limiter, and _model() is cached, so it is shared by all requests.
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=0.9,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        ),
    )


def _gemini_model() -> ChatGoogleGenerativeAI:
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
        model=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        temperature=0.0,
        # Total attempts, not extra retries (Google SDK); a 429 is retried once
        # by the SDK and then raised (the API maps it to an HTTP 429 response).
        max_retries=2,
        # ~9 requests/minute keeps an agent run (several LLM calls) inside the
        # free tier's per-minute limit. Shared by all requests, as _model() is cached.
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


@lru_cache(maxsize=1)
def _agent():
    return create_agent(
        model=_model(),
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=[_final_answer_as_text],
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


def diagnose(query: str) -> dict:
    """Run the agent on a free-text incident description, return structured trace + answer."""
    result = _agent().invoke({"messages": [HumanMessage(content=query)]})
    return _flatten(result.get("messages", []))


__all__ = ["diagnose", "SYSTEM_PROMPT"]
