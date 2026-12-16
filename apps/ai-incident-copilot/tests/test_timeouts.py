"""LLM request timeouts, the agent's time budget (HTTP 504), and per-call logging.

No DB, embedding model or LLM API: the agent run and the models are stubbed.
"""

from __future__ import annotations

import logging
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tools import tool

from copilot.agent import copilot
from copilot.api import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("API_SHARED_SECRET", raising=False)
    return TestClient(main.app)


@pytest.fixture
def copilot_logs(caplog, monkeypatch):
    # configure_logging() turns propagation off (stdout handler only); caplog listens on root.
    monkeypatch.setattr(logging.getLogger("copilot"), "propagate", True)
    caplog.set_level(logging.INFO, logger="copilot")
    return caplog


def test_models_default_to_20s_timeout_and_their_attempts(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    monkeypatch.delenv("LLM_TIMEOUT_S", raising=False)
    gemini, mistral = copilot._gemini_model(), copilot._mistral_model()
    assert (gemini.timeout, gemini.max_retries) == (20, 2)  # 2 attempts: one retry
    assert (mistral.timeout, mistral.max_retries) == (20, 3)


def test_llm_timeout_s_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    monkeypatch.setenv("LLM_TIMEOUT_S", "12.5")
    assert copilot._gemini_model().timeout == 12.5
    assert copilot._mistral_model().timeout == 13  # ChatMistralAI takes whole seconds


@pytest.mark.parametrize(
    ("url", "provider"),
    [("https://generativelanguage.googleapis.com/v1beta/models/x:generateContent", "Gemini"),
     ("https://api.mistral.ai/v1/chat/completions", "Mistral")],
)
def test_llm_read_timeout_is_502(client, monkeypatch, url, provider):
    def stuck(query):
        raise httpx.ReadTimeout("timed out", request=httpx.Request("POST", url))

    monkeypatch.setattr(main, "run_agent", stuck)
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 502
    assert r.json()["detail"] == f"Could not reach the {provider} API (ReadTimeout)."


def test_gemini_deadline_exceeded_is_502(client, monkeypatch):
    # Gemini passes the 60s timeout to the server as the request deadline; an overloaded
    # model answers 504 DEADLINE_EXCEEDED, which langchain-google-genai re-raises.
    from langchain_google_genai.chat_models import GoogleAPIError

    body = {"error": {"code": 504, "message": "Deadline expired before operation could complete.",
                      "status": "DEADLINE_EXCEEDED"}}

    def deadline(query):
        raise GoogleAPIError(504, body, None)

    monkeypatch.setattr(main, "run_agent", deadline)
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 502
    assert r.json()["detail"] == "Gemini API returned DEADLINE_EXCEEDED (HTTP 504)."


def test_agent_timeout_is_504(client, monkeypatch, copilot_logs):
    def too_slow(query):
        raise copilot.AgentTimeoutError(240)

    monkeypatch.setattr(main, "run_agent", too_slow)
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 504
    assert "within 240s" in r.json()["detail"]
    assert "diagnose.end status=504" in copilot_logs.text


def test_diagnose_logs_final_status(client, monkeypatch, copilot_logs):
    monkeypatch.setattr(main, "run_agent", lambda query: {"answer": "ok"})
    assert client.post("/diagnose", json={"query": "q"}).status_code == 200
    ends = [r for r in copilot_logs.records if r.getMessage().startswith("diagnose.end")]
    assert len(ends) == 1
    assert "status=200" in ends[0].getMessage()
    assert ends[0].request_id != "-"


def test_agent_timeout_s_env(monkeypatch):
    monkeypatch.delenv("AGENT_TIMEOUT_S", raising=False)
    assert copilot.agent_timeout_s() == 240
    monkeypatch.setenv("AGENT_TIMEOUT_S", "30")
    assert copilot.agent_timeout_s() == 30


def test_diagnose_stops_waiting_at_the_budget(monkeypatch):
    monkeypatch.setattr(copilot, "_run_agent", lambda query, callbacks: time.sleep(2) or [])
    start = time.monotonic()
    with pytest.raises(copilot.AgentTimeoutError):
        copilot.diagnose("q", budget_s=0.2)
    assert time.monotonic() - start < 1.5


def test_diagnose_does_not_report_an_inner_timeout_error_as_the_budget(monkeypatch):
    def inner(query, callbacks):
        raise TimeoutError("from inside the run")

    monkeypatch.setattr(copilot, "_run_agent", inner)
    with pytest.raises(TimeoutError, match="from inside the run") as info:
        copilot.diagnose("q", budget_s=5)
    assert not isinstance(info.value, copilot.AgentTimeoutError)


def test_deadline_stops_the_next_llm_call():
    expired = copilot._Deadline(time.monotonic() - 1, budget_s=240)
    model = FakeListChatModel(responses=["never"])
    with pytest.raises(copilot.AgentTimeoutError):
        model.invoke("hi", config={"callbacks": [expired]})


def test_deadline_stops_the_next_tool_call():
    @tool
    def echo(text: str) -> str:
        """Echo."""
        return text

    expired = copilot._Deadline(time.monotonic() - 1, budget_s=240)
    with pytest.raises(copilot.AgentTimeoutError):
        echo.invoke({"text": "x"}, config={"callbacks": [expired]})


def test_log_callbacks_time_llm_and_tool_calls(copilot_logs):
    @tool
    def echo(text: str) -> str:
        """Echo."""
        return text

    logs = copilot._LogCallbacks()
    FakeListChatModel(responses=["answer"]).invoke("hi", config={"callbacks": [logs]})
    echo.invoke({"text": "x"}, config={"callbacks": [logs]})

    lines = [r.getMessage() for r in copilot_logs.records]
    assert any(m.startswith("llm.start call=1") for m in lines)
    assert any(m.startswith("llm.end model=") and "next=final_answer" in m for m in lines)
    assert logs.answered_by is not None
    assert any(m.startswith("tool.start name=echo") for m in lines)
    assert any(m.startswith("tool.end name=echo duration=") for m in lines)
    assert (logs.llm_calls, logs.tool_calls) == (1, 1)
