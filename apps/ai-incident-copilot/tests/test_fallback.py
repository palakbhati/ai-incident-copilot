"""The LLM fallback chain: GEMINI_MODEL, then GEMINI_FALLBACK_MODEL, then Groq.

The agent is the real create_agent graph with the middleware, but every model is a
fake: no Gemini or Groq API call, no DB (the one tool is a stub).
"""

from __future__ import annotations

import logging
import re
import time

import groq
import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError
from pydantic import ConfigDict, Field

from copilot.agent import copilot
from copilot.api import main as api

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/x:generateContent"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def _err(code: int, status: str, cls=genai_errors.ServerError, details=None):
    body = {"error": {"code": code, "message": status.lower(), "status": status}}
    if details:
        body["error"]["details"] = details
    return cls(code, body, None)


def unavailable():
    return _err(503, "UNAVAILABLE")


def deadline():
    # What langchain-google-genai raises after the SDK's retries.
    return _err(504, "DEADLINE_EXCEEDED", GoogleAPIError)


def rate_limited(retry_delay: str = "33s"):
    """Gemini 429 as langchain-google-genai raises it: GoogleRateLimitError from ClientError."""
    retry_info = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
    cause = _err(429, "RESOURCE_EXHAUSTED", genai_errors.ClientError, [retry_info])
    try:
        raise GoogleRateLimitError("Error calling model (RESOURCE_EXHAUSTED)") from cause
    except GoogleRateLimitError as exc:
        return exc


def daily_quota():
    return rate_limited("43200s")


def read_timeout():
    return httpx.ReadTimeout("timed out", request=httpx.Request("POST", GEMINI_URL))


def groq_status(code: int, cls=groq.APIStatusError, headers=None):
    response = httpx.Response(code, headers=headers, request=httpx.Request("POST", GROQ_URL))
    return cls(f"Error code: {code}", response=response, body=None)


def groq_rate_limited():
    return groq_status(429, groq.RateLimitError, {"retry-after": "7"})


def groq_timeout():
    return groq.APITimeoutError(request=httpx.Request("POST", GROQ_URL))


class FakeModel(BaseChatModel):
    """Raises `errors` in order, then gives `responses` in order (the last one repeats).

    A response is a str (final answer) or a dict (a tool call). Counts its calls and
    keeps the messages of each call.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    responses: list = Field(default_factory=lambda: ["an answer"])
    errors: list = Field(default_factory=list)
    calls: int = 0
    seen: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        self.seen.append(messages)
        if self.errors:
            raise self.errors.pop(0)
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, dict):
            msg = AIMessage(content="", tool_calls=[{"name": "echo", "args": r, "id": f"c{self.calls}"}])
        else:
            msg = AIMessage(content=r)
        return ChatResult(generations=[ChatGeneration(message=msg)])


@tool
def echo(text: str) -> str:
    """Echo the text."""
    return text


@pytest.fixture
def models(monkeypatch, caplog):
    """Fake main, Gemini fallback and Groq models in the agent; returns them."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(logging.getLogger("copilot"), "propagate", True)
    caplog.set_level(logging.INFO, logger="copilot")
    main = FakeModel(model="main-model", responses=["from main"])
    fallback = FakeModel(model="fallback-model", responses=["from fallback"])
    groq_ = FakeModel(model="groq-model", responses=["from groq"])
    monkeypatch.setattr(copilot, "_model", lambda: main)
    monkeypatch.setattr(copilot, "_fallback_model", lambda: fallback)
    monkeypatch.setattr(copilot, "_groq_model", lambda: groq_)
    monkeypatch.setattr(copilot, "ALL_TOOLS", [echo])
    monkeypatch.setattr(copilot, "_gemini_skip_until", {})
    copilot._agent.cache_clear()
    yield main, fallback, groq_
    copilot._agent.cache_clear()


def _use(monkeypatch, fallback=True, groq_=True):
    """Leave out the Gemini fallback and/or Groq from the chain."""
    if not fallback:
        monkeypatch.setattr(copilot, "_fallback_model", lambda: None)
    if not groq_:
        monkeypatch.setattr(copilot, "_groq_model", lambda: None)
    copilot._agent.cache_clear()


def _lines(caplog):
    return [r.getMessage() for r in caplog.records]


# --- the chain ---------------------------------------------------------------------------


def test_main_model_answers_without_fallback(models):
    main, fallback, groq_ = models
    result = copilot.diagnose("q", budget_s=30)
    assert result["model"] == "main-model"
    assert result["answer"] == "from main"
    assert (main.calls, fallback.calls, groq_.calls) == (1, 0, 0)


@pytest.mark.parametrize(
    ("error", "reason"),
    [(unavailable, "UNAVAILABLE"), (deadline, "DEADLINE_EXCEEDED"),
     (read_timeout, "DEADLINE_EXCEEDED"), (rate_limited, "RESOURCE_EXHAUSTED")],
)
def test_main_model_falls_back_to_gemini_fallback(models, caplog, error, reason):
    main, fallback, groq_ = models
    main.errors = [error()]
    result = copilot.diagnose("q", budget_s=30)
    assert result["model"] == "fallback-model"
    assert result["answer"] == "from fallback"
    # A 429 is not retried on the same model either.
    assert (main.calls, fallback.calls, groq_.calls) == (1, 1, 0)
    lines = _lines(caplog)
    assert f"llm.fallback from=main-model to=fallback-model reason={reason}" in lines
    assert any(m.startswith("llm.error model=main-model") for m in lines)
    assert any(m.startswith("agent.end") and "model=fallback-model" in m for m in lines)


@pytest.mark.parametrize("error", [unavailable, deadline, read_timeout, rate_limited])
def test_both_gemini_models_fail_then_groq_answers(models, caplog, error):
    main, fallback, groq_ = models
    main.errors = [error()]
    fallback.errors = [error()]
    result = copilot.diagnose("q", budget_s=30)
    assert result["model"] == "groq-model"
    assert result["answer"] == "from groq"
    assert (main.calls, fallback.calls, groq_.calls) == (1, 1, 1)
    lines = _lines(caplog)
    assert any(m.startswith("llm.fallback from=main-model to=fallback-model") for m in lines)
    assert any(m.startswith("llm.fallback from=fallback-model to=groq-model") for m in lines)


def test_groq_follows_main_model_without_gemini_fallback(models, monkeypatch, caplog):
    main, _, _ = models
    _use(monkeypatch, fallback=False)
    main.errors = [unavailable()]
    assert copilot.diagnose("q", budget_s=30)["model"] == "groq-model"
    assert "llm.fallback from=main-model to=groq-model reason=UNAVAILABLE" in _lines(caplog)


def test_request_error_does_not_fall_back(models):
    main, fallback, groq_ = models
    main.errors = [_err(400, "INVALID_ARGUMENT", genai_errors.ClientError)]
    with pytest.raises(genai_errors.ClientError):
        copilot.diagnose("q", budget_s=30)
    assert (fallback.calls, groq_.calls) == (0, 0)
    assert copilot._gemini_skip_until == {}  # no circuit breaker either


def test_groq_gets_gemini_content_blocks_as_plain_text():
    blocks = [{"type": "text", "text": "hello", "extras": {"signature": "abc"}}]
    tool_turn = AIMessage(content=blocks, tool_calls=[{"name": "echo", "args": {}, "id": "1"}])
    out = copilot._as_plain_text([HumanMessage("q"), tool_turn, AIMessage(content="plain")])
    assert out[1].content == "hello"
    assert out[1].tool_calls == tool_turn.tool_calls
    assert out[0].content == "q" and out[2].content == "plain"


# --- circuit breaker: a Gemini model that failed is skipped ---------------------------------

DAILY_SWITCH = "llm.fallback from={} to={} reason=GEMINI_DAILY_QUOTA"
CLOCK = r"\d\d:\d\d:\d\d"


def _skip(monkeypatch, daily: bool = False, **models: bool) -> None:
    """Mark Gemini models (by name) as skipped for a while, as the breaker would."""
    until = time.monotonic() + 1000
    monkeypatch.setattr(copilot, "_gemini_skip_until", {
        name.replace("_", "-"): copilot._Skip(until=until, daily_quota=daily)
        for name in models
    })


def _skip_expires(name: str) -> None:
    """The cooldown of `name` is over."""
    copilot._gemini_skip_until.pop(name)


@pytest.mark.parametrize(
    ("error", "reason"),
    [(unavailable, "UNAVAILABLE"), (deadline, "DEADLINE_EXCEEDED"),
     (read_timeout, "DEADLINE_EXCEEDED"), (rate_limited, "RESOURCE_EXHAUSTED")],
)
def test_failed_model_is_skipped_for_the_rest_of_the_run(models, caplog, error, reason):
    main, fallback, groq_ = models
    main.errors = [error()]
    fallback.responses = [{"text": "x"}, "from fallback"]
    result = copilot.diagnose("q", budget_s=30)
    # Call 1: main fails, fallback asks for the tool. Call 2: main skipped, no wait on it.
    assert result["model"] == "fallback-model"
    assert (main.calls, fallback.calls, groq_.calls) == (1, 2, 0)
    lines = _lines(caplog)
    assert any(
        re.fullmatch(f"llm.cooldown model=main-model reason={reason} seconds=300 until={CLOCK}", m)
        for m in lines
    )
    assert any(re.fullmatch(f"llm.skip model=main-model reason=cooldown until={CLOCK}", m) for m in lines)
    assert "llm.fallback from=main-model to=fallback-model reason=COOLDOWN" in lines


def test_failed_model_is_skipped_for_gemini_cooldown_s(models):
    main, _, _ = models
    main.errors = [unavailable()]
    copilot.diagnose("q", budget_s=30)
    skip = copilot._gemini_skip_until["main-model"]
    assert 299 < skip.until - time.monotonic() <= 300 and not skip.daily_quota
    assert copilot.diagnose("q", budget_s=30)["model"] == "fallback-model"  # next run too
    assert main.calls == 1
    _skip_expires("main-model")
    assert copilot.diagnose("q", budget_s=30)["model"] == "main-model"


def test_gemini_cooldown_s_env(models, monkeypatch):
    main, fallback, _ = models
    monkeypatch.delenv("GEMINI_COOLDOWN_S", raising=False)
    assert copilot.gemini_cooldown_s() == 300
    monkeypatch.setenv("GEMINI_COOLDOWN_S", "0")  # only the rest of the run
    main.errors = [unavailable()]
    fallback.responses = [{"text": "x"}, "from fallback"]
    assert copilot.diagnose("q", budget_s=30)["model"] == "fallback-model"
    assert (main.calls, fallback.calls) == (1, 2)
    assert copilot.diagnose("q", budget_s=30)["model"] == "main-model"  # a new run


def test_both_gemini_models_failed_rest_of_run_goes_straight_to_groq(models, caplog):
    main, fallback, groq_ = models
    main.errors = [unavailable()]
    fallback.errors = [deadline()]
    groq_.responses = [{"text": "x"}, {"text": "y"}, "from groq"]
    assert copilot.diagnose("q", budget_s=30)["model"] == "groq-model"
    assert (main.calls, fallback.calls, groq_.calls) == (1, 1, 3)
    lines = _lines(caplog)
    assert lines.count("llm.fallback from=main-model to=groq-model reason=COOLDOWN") == 2
    assert sum(m.startswith("llm.skip model=fallback-model reason=cooldown") for m in lines) == 2


def test_groq_has_no_circuit_breaker(models):
    _, _, groq_ = models
    _skip_for = {"main-model", "fallback-model"}
    copilot._gemini_skip_until.update(
        {n: copilot._Skip(until=time.monotonic() + 1000, daily_quota=False) for n in _skip_for}
    )
    groq_.errors = [groq_timeout()]
    with pytest.raises(copilot.LLMUnavailableError):
        copilot.diagnose("q", budget_s=30)
    assert set(copilot._gemini_skip_until) == _skip_for
    assert copilot.diagnose("q", budget_s=30)["model"] == "groq-model"


@pytest.mark.usefixtures("models")
def test_cooling_down_models_are_tried_when_nothing_else_is_left(monkeypatch, caplog):
    _use(monkeypatch, groq_=False)
    _skip(monkeypatch, main_model=True, fallback_model=True)
    assert copilot.diagnose("q", budget_s=30)["model"] == "main-model"
    assert "llm.skip_ignored model=main-model reason=no_other_model" in _lines(caplog)


def test_a_cooldown_does_not_shorten_a_daily_quota_skip(models):
    copilot._open_breaker("main-model", "RESOURCE_EXHAUSTED", daily_quota=True)
    copilot._open_breaker("main-model", "UNAVAILABLE", daily_quota=False)
    skip = copilot._gemini_skip_until["main-model"]
    assert skip.daily_quota and skip.until - time.monotonic() > 590


# --- daily Gemini quota: each Gemini model is skipped on its own ---------------------------


def test_daily_quota_on_main_model_tries_gemini_fallback_before_groq(models, caplog):
    main, fallback, groq_ = models
    main.errors = [daily_quota()]
    result = copilot.diagnose("q", budget_s=30)
    assert result["model"] == "fallback-model"
    assert (main.calls, fallback.calls, groq_.calls) == (1, 1, 0)
    lines = _lines(caplog)
    assert DAILY_SWITCH.format("main-model", "fallback-model") in lines
    assert any(
        m.startswith("llm.cooldown model=main-model reason=GEMINI_DAILY_QUOTA seconds=600")
        for m in lines
    )
    assert set(copilot._gemini_skip_until) == {"main-model"}
    assert copilot._gemini_skip_until["main-model"].daily_quota


def test_daily_quota_on_both_gemini_models_then_groq(models, caplog):
    main, fallback, groq_ = models
    main.errors = [daily_quota()]
    fallback.errors = [daily_quota()]
    assert copilot.diagnose("q", budget_s=30)["model"] == "groq-model"
    assert (main.calls, fallback.calls, groq_.calls) == (1, 1, 1)
    lines = _lines(caplog)
    assert DAILY_SWITCH.format("main-model", "fallback-model") in lines
    assert DAILY_SWITCH.format("fallback-model", "groq-model") in lines
    assert set(copilot._gemini_skip_until) == {"main-model", "fallback-model"}


def test_daily_quota_skip_lasts_ten_minutes(models, caplog):
    main, fallback, groq_ = models
    main.errors = [daily_quota()]
    copilot.diagnose("q", budget_s=30)
    assert copilot.GEMINI_DAILY_QUOTA_SKIP_S == 600
    caplog.clear()
    assert copilot.diagnose("q", budget_s=30)["model"] == "fallback-model"  # main still skipped
    assert (main.calls, fallback.calls, groq_.calls) == (1, 2, 0)
    lines = _lines(caplog)
    assert DAILY_SWITCH.format("main-model", "fallback-model") in lines
    assert any(re.fullmatch(f"llm.skip model=main-model reason=daily_quota until={CLOCK}", m) for m in lines)
    _skip_expires("main-model")
    assert copilot.diagnose("q", budget_s=30)["model"] == "main-model"


def test_skipped_gemini_fallback_leaves_main_model_in_the_chain(models, monkeypatch, caplog):
    main, fallback, groq_ = models
    _skip(monkeypatch, daily=True, fallback_model=True)
    assert copilot.diagnose("q", budget_s=30)["model"] == "main-model"
    main.errors = [unavailable()]
    caplog.clear()
    # Main fails: the skipped fallback is passed over.
    assert copilot.diagnose("q", budget_s=30)["model"] == "groq-model"
    assert (main.calls, fallback.calls, groq_.calls) == (2, 0, 1)
    assert "llm.fallback from=main-model to=groq-model reason=UNAVAILABLE" in _lines(caplog)


def test_both_gemini_models_skipped_goes_straight_to_groq(models, caplog):
    main, fallback, groq_ = models
    main.errors = [daily_quota()]
    fallback.errors = [daily_quota()]
    copilot.diagnose("q", budget_s=30)
    caplog.clear()
    assert copilot.diagnose("q", budget_s=30)["model"] == "groq-model"
    assert (main.calls, fallback.calls, groq_.calls) == (1, 1, 2)
    assert DAILY_SWITCH.format("main-model", "groq-model") in _lines(caplog)
    _skip_expires("fallback-model")  # only the fallback's 10 minutes are over
    assert copilot.diagnose("q", budget_s=30)["model"] == "fallback-model"
    assert main.calls == 1


def test_daily_quota_without_groq(models, monkeypatch):
    main, fallback, _ = models
    _use(monkeypatch, groq_=False)
    main.errors = [daily_quota()]
    assert copilot.diagnose("q", budget_s=30)["model"] == "fallback-model"
    assert copilot.diagnose("q", budget_s=30)["model"] == "fallback-model"
    assert (main.calls, fallback.calls) == (1, 2)


def test_every_model_out_of_daily_quota_fails_without_calling_one(models, monkeypatch):
    main, fallback, _ = models
    _use(monkeypatch, groq_=False)
    _skip(monkeypatch, daily=True, main_model=True, fallback_model=True)
    with pytest.raises(copilot.LLMUnavailableError) as info:
        copilot.diagnose("q", budget_s=30)
    assert info.value.skipped == {"main-model": "daily_quota", "fallback-model": "daily_quota"}
    assert info.value.last is None and info.value.gemini_daily_quota
    assert (main.calls, fallback.calls) == (0, 0)


def test_per_minute_429_is_a_cooldown_not_a_daily_skip(models):
    main, _, _ = models
    main.errors = [rate_limited("40s")]
    copilot.diagnose("q", budget_s=30)
    skip = copilot._gemini_skip_until["main-model"]
    assert not skip.daily_quota and skip.until - time.monotonic() <= 300


# --- every model fails ---------------------------------------------------------------------


def test_every_model_failing_raises_llm_unavailable(models):
    main, fallback, groq_ = models
    main.errors = [unavailable()]
    fallback.errors = [deadline()]
    groq_.errors = [groq_timeout()]
    with pytest.raises(copilot.LLMUnavailableError) as info:
        copilot.diagnose("q", budget_s=30)
    assert [(f.model, f.reason) for f in info.value.failures] == [
        ("main-model", "UNAVAILABLE"), ("fallback-model", "DEADLINE_EXCEEDED"),
        ("groq-model", "DEADLINE_EXCEEDED"),
    ]
    assert isinstance(info.value.last, groq.APITimeoutError)
    assert not info.value.rate_limited


def test_single_model_failure_raises_llm_unavailable(models, monkeypatch):
    main, _, _ = models
    _use(monkeypatch, fallback=False, groq_=False)
    main.errors = [unavailable()]
    with pytest.raises(copilot.LLMUnavailableError) as info:
        copilot.diagnose("q", budget_s=30)
    assert isinstance(info.value.last, genai_errors.ServerError)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("API_SHARED_SECRET", raising=False)
    monkeypatch.setattr(api, "run_agent", lambda q: copilot.diagnose(q, budget_s=30))
    return TestClient(api.app)


def test_api_429_daily_quota(models, client):
    main, fallback, groq_ = models
    main.errors = [daily_quota()]
    fallback.errors = [daily_quota()]
    groq_.errors = [groq_rate_limited()]
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 429
    detail = r.json()["detail"]
    assert detail.startswith("Daily Gemini quota used up, resets at midnight Pacific time.")
    assert "per-minute" not in detail.split("Groq")[0]
    assert "Groq fallback groq-model also failed: per-minute rate limit reached." in detail
    assert r.headers["Retry-After"] == "7"  # Groq's
    assert (main.calls, fallback.calls, groq_.calls) == (1, 1, 1)


def test_api_429_daily_on_one_model_per_minute_on_the_other(models, client):
    main, fallback, groq_ = models
    main.errors = [daily_quota()]
    fallback.errors = [rate_limited("12s")]
    groq_.errors = [groq_status(503, groq.InternalServerError)]
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 429
    detail = r.json()["detail"]
    assert detail.startswith(
        "Daily Gemini quota used up, resets at midnight Pacific time. "
        "Gemini API per-minute rate limit reached"
    )
    assert r.headers["Retry-After"] == "12"


def test_api_429_daily_quota_while_gemini_is_skipped(models, client, monkeypatch):
    main, fallback, groq_ = models
    _skip(monkeypatch, daily=True, main_model=True, fallback_model=True)
    groq_.errors = [groq_status(503, groq.InternalServerError)]
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 429
    assert r.json()["detail"].startswith("Daily Gemini quota used up")
    assert (main.calls, fallback.calls) == (0, 0)


def test_api_429_every_model_skipped(models, client, monkeypatch):
    _use(monkeypatch, fallback=False, groq_=False)
    _skip(monkeypatch, daily=True, main_model=True)
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 429
    assert r.json()["detail"] == "Daily Gemini quota used up, resets at midnight Pacific time."


def test_api_429_per_minute(models, client):
    main, fallback, groq_ = models
    main.errors = [rate_limited("30s")]
    fallback.errors = [rate_limited("12s")]
    groq_.errors = [groq_status(503, groq.InternalServerError)]
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 429
    detail = r.json()["detail"]
    assert detail.startswith("Gemini API per-minute rate limit reached")
    assert "Daily" not in detail
    assert "Groq fallback groq-model also failed: UNAVAILABLE." in detail
    assert r.headers["Retry-After"] == "12"


def test_api_429_without_fallbacks(models, client, monkeypatch):
    main, _, _ = models
    _use(monkeypatch, fallback=False, groq_=False)
    main.errors = [daily_quota()]
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 429
    assert r.json()["detail"] == "Daily Gemini quota used up, resets at midnight Pacific time."


def test_api_502_when_every_model_is_overloaded(models, client):
    main, fallback, groq_ = models
    main.errors = [unavailable()]
    fallback.errors = [unavailable()]
    groq_.errors = [groq_status(503, groq.InternalServerError)]
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 502
    assert r.json()["detail"] == "Groq API returned HTTP 503."


def test_api_returns_model_field(monkeypatch):
    monkeypatch.delenv("API_SHARED_SECRET", raising=False)
    monkeypatch.setattr(
        api, "run_agent",
        lambda q: {"model": "groq-model", "answer": "a", "tool_calls": [], "tool_results": []},
    )
    r = TestClient(api.app).post("/diagnose", json={"query": "q"})
    assert r.status_code == 200
    assert r.json()["model"] == "groq-model"


# --- error classification -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("make", "reason"),
    [(unavailable, "UNAVAILABLE"),
     (lambda: _err(503, "UNAVAILABLE", GoogleAPIError), "UNAVAILABLE"),
     (deadline, "DEADLINE_EXCEEDED"),
     (lambda: _err(504, "DEADLINE_EXCEEDED"), "DEADLINE_EXCEEDED"),
     (read_timeout, "DEADLINE_EXCEEDED"),
     (rate_limited, "RESOURCE_EXHAUSTED"),
     (lambda: _err(429, "RESOURCE_EXHAUSTED", genai_errors.ClientError), "RESOURCE_EXHAUSTED"),
     (groq_rate_limited, "RESOURCE_EXHAUSTED"),
     (lambda: groq_status(503, groq.InternalServerError), "UNAVAILABLE"),
     (groq_timeout, "DEADLINE_EXCEEDED"),
     (lambda: groq_status(400, groq.BadRequestError), None),
     (lambda: _err(500, "INTERNAL"), None),
     (lambda: _err(400, "INVALID_ARGUMENT", genai_errors.ClientError), None),
     (lambda: ValueError("nope"), None)],
)
def test_fallback_reason(make, reason):
    assert copilot._fallback_reason(make()) == reason


def test_fallback_reason_follows_cause():
    try:
        try:
            raise unavailable()
        except genai_errors.ServerError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert copilot._fallback_reason(outer) == "UNAVAILABLE"


def test_retry_delay_and_daily_quota():
    assert copilot.retry_delay_s(rate_limited("33s")) == 33
    assert copilot.retry_delay_s(groq_rate_limited()) == 7
    assert copilot.retry_delay_s(unavailable()) is None
    assert not copilot.is_gemini_daily_quota(rate_limited("120s"))
    assert copilot.is_gemini_daily_quota(rate_limited("121s"))
    assert not copilot.is_gemini_daily_quota(_err(429, "RESOURCE_EXHAUSTED", genai_errors.ClientError))
    assert not copilot.is_gemini_daily_quota(groq_status(429, groq.RateLimitError, {"retry-after": "900"}))


# --- model configuration --------------------------------------------------------------------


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
    # max_retries is total attempts in langchain-google-genai: 2 = one retry.
    assert (m.model, m.timeout, m.max_retries) == ("gemini-x-lite", 20, 2)


def test_gemini_sdk_does_not_retry_429(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("LLM_TIMEOUT_S", raising=False)
    request = copilot._gemini_model()._prepare_request([HumanMessage("hi")])
    http = request["config"].http_options
    assert http.timeout == 20_000  # the model's timeout is kept
    assert http.retry_options.attempts == 2
    assert 429 not in http.retry_options.http_status_codes
    assert 503 in http.retry_options.http_status_codes


def test_groq_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("LLM_TIMEOUT_S", raising=False)
    copilot._groq_model.cache_clear()
    try:
        m = copilot._groq_model()
        assert (m.model_name, m.request_timeout, m.max_retries) == ("openai/gpt-oss-120b", 20, 2)
        assert m.rate_limiter.requests_per_second == 0.4
        assert m.rate_limiter is not copilot._gemini_model("x").rate_limiter
    finally:
        copilot._groq_model.cache_clear()


def test_groq_model_name(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert copilot.groq_model_name() is None
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GROQ_MODEL", "llama-x")
    assert copilot.groq_model_name() == "llama-x"
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    assert copilot.groq_model_name() is None


def test_dropping_reasoning_block_is_logged_at_debug(caplog):
    lib = logging.getLogger("langchain_google_genai.chat_models")
    caplog.set_level(logging.INFO, logger="langchain_google_genai")
    lib.warning("Dropping reasoning block from provider %r; foreign reasoning ...", "groq")
    lib.warning("Some other warning")
    assert [r.getMessage() for r in caplog.records] == ["Some other warning"]
    caplog.clear()
    caplog.set_level(logging.DEBUG, logger="langchain_google_genai")
    lib.warning("Dropping reasoning block from provider %r; foreign reasoning ...", "groq")
    assert [(r.levelname, r.getMessage()[:24]) for r in caplog.records] == [
        ("DEBUG", "Dropping reasoning block"),
    ]
