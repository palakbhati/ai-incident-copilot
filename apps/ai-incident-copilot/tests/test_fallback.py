"""GEMINI_FALLBACK_MODEL: one model call falls back when the main model is overloaded.

The agent is the real create_agent graph with the middleware, but both models are
fakes: no Gemini API call, no DB (the fake models answer without calling tools).
"""

from __future__ import annotations

import logging

import httpx
import pytest
from google.genai import errors as genai_errors
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_google_genai.chat_models import GoogleAPIError
from pydantic import ConfigDict, Field

from copilot.agent import copilot


def _err(code: int, status: str, cls=genai_errors.ServerError):
    return cls(code, {"error": {"code": code, "message": status.lower(), "status": status}}, None)


def unavailable():
    return _err(503, "UNAVAILABLE")


def deadline():
    # What langchain-google-genai raises after the SDK's retries.
    return _err(504, "DEADLINE_EXCEEDED", GoogleAPIError)


def rate_limited():
    return _err(429, "RESOURCE_EXHAUSTED", genai_errors.ClientError)


def read_timeout():
    url = "https://generativelanguage.googleapis.com/v1beta/models/x:generateContent"
    return httpx.ReadTimeout("timed out", request=httpx.Request("POST", url))


class FakeModel(BaseChatModel):
    """Raises `errors` in order, then answers with `answer`. Counts its calls."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    answer: str = "an answer"
    errors: list = Field(default_factory=list)
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.answer))])


@pytest.fixture
def models(monkeypatch, caplog):
    """Install a fake main model and (by default) a fake fallback model in the agent."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(logging.getLogger("copilot"), "propagate", True)
    caplog.set_level(logging.INFO, logger="copilot")
    main = FakeModel(model="main-model", answer="from main")
    fallback = FakeModel(model="fallback-model", answer="from fallback")
    monkeypatch.setattr(copilot, "_model", lambda: main)
    monkeypatch.setattr(copilot, "_fallback_model", lambda: fallback)
    copilot._agent.cache_clear()
    yield main, fallback
    copilot._agent.cache_clear()


def test_main_model_answers_without_fallback(models):
    main, fallback = models
    result = copilot.diagnose("q", budget_s=30)
    assert result["model"] == "main-model"
    assert result["answer"] == "from main"
    assert (main.calls, fallback.calls) == (1, 0)


@pytest.mark.parametrize(
    ("error", "reason"),
    [(unavailable, "UNAVAILABLE"), (deadline, "DEADLINE_EXCEEDED"), (read_timeout, "DEADLINE_EXCEEDED")],
)
def test_overloaded_main_model_falls_back(models, caplog, error, reason):
    main, fallback = models
    main.errors = [error()]
    result = copilot.diagnose("q", budget_s=30)
    assert result["model"] == "fallback-model"
    assert result["answer"] == "from fallback"
    assert (main.calls, fallback.calls) == (1, 1)
    lines = [r.getMessage() for r in caplog.records]
    assert f"llm.fallback from=main-model to=fallback-model reason={reason}" in lines
    assert any(m.startswith("llm.error model=main-model") for m in lines)
    assert any(m.startswith("llm.end model=fallback-model") for m in lines)
    assert any(m.startswith("agent.end") and "model=fallback-model" in m for m in lines)


def test_only_the_failed_call_falls_back(models):
    main, fallback = models
    main.errors = [unavailable()]
    copilot.diagnose("q", budget_s=30)
    result = copilot.diagnose("q", budget_s=30)  # the next call goes to the main model again
    assert result["model"] == "main-model"
    assert (main.calls, fallback.calls) == (2, 1)


def test_rate_limit_does_not_fall_back(models):
    main, fallback = models
    main.errors = [rate_limited()]
    with pytest.raises(genai_errors.ClientError):
        copilot.diagnose("q", budget_s=30)
    assert fallback.calls == 0


def test_fallback_failure_is_raised(models):
    main, fallback = models
    main.errors = [unavailable()]
    fallback.errors = [deadline()]
    with pytest.raises(GoogleAPIError, match="DEADLINE_EXCEEDED"):
        copilot.diagnose("q", budget_s=30)
    assert (main.calls, fallback.calls) == (1, 1)


def test_no_fallback_model_configured(models, monkeypatch):
    main, _ = models
    monkeypatch.setattr(copilot, "_fallback_model", lambda: None)
    copilot._agent.cache_clear()
    main.errors = [unavailable()]
    with pytest.raises(genai_errors.ServerError):
        copilot.diagnose("q", budget_s=30)


@pytest.mark.parametrize(
    ("make", "reason"),
    [(unavailable, "UNAVAILABLE"),
     (lambda: _err(503, "UNAVAILABLE", GoogleAPIError), "UNAVAILABLE"),
     (deadline, "DEADLINE_EXCEEDED"),
     (lambda: _err(504, "DEADLINE_EXCEEDED"), "DEADLINE_EXCEEDED"),
     (read_timeout, "DEADLINE_EXCEEDED"),
     (rate_limited, None),
     (lambda: _err(500, "INTERNAL"), None),
     (lambda: _err(400, "INVALID_ARGUMENT", genai_errors.ClientError), None),
     (lambda: ValueError("nope"), None)],
)
def test_overload_reason(make, reason):
    assert copilot._overload_reason(make()) == reason


def test_overload_reason_follows_cause():
    try:
        try:
            raise unavailable()
        except genai_errors.ServerError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert copilot._overload_reason(outer) == "UNAVAILABLE"


def test_fallback_model_name(monkeypatch):
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert copilot.fallback_model_name() is None
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", " gemini-x-lite ")
    assert copilot.fallback_model_name() == "gemini-x-lite"
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    assert copilot.fallback_model_name() is None


def test_fallback_model_gets_same_timeout_and_attempts(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_MODEL", "main-model")
    monkeypatch.delenv("LLM_TIMEOUT_S", raising=False)
    m = copilot._gemini_model("gemini-x-lite")
    assert (m.model, m.timeout, m.max_retries) == ("gemini-x-lite", 20, 3)


def test_api_returns_model_field(monkeypatch):
    from fastapi.testclient import TestClient

    from copilot.api import main as api

    monkeypatch.delenv("API_SHARED_SECRET", raising=False)
    monkeypatch.setattr(
        api, "run_agent",
        lambda q: {"model": "fallback-model", "answer": "a", "tool_calls": [], "tool_results": []},
    )
    r = TestClient(api.app).post("/diagnose", json={"query": "q"})
    assert r.status_code == 200
    assert r.json()["model"] == "fallback-model"
