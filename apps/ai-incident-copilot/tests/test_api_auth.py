"""API_SHARED_SECRET / X-API-Key on /diagnose. The agent is stubbed: no DB, model or LLM."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from copilot.api import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "run_agent", lambda query: {"answer": f"ok: {query}"})
    return TestClient(main.app)


def test_no_secret_means_no_check(client, monkeypatch):
    monkeypatch.delenv("API_SHARED_SECRET", raising=False)
    r = client.post("/diagnose", json={"query": "q"})
    assert r.status_code == 200
    assert r.json() == {"answer": "ok: q"}


@pytest.mark.parametrize("headers", [None, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_missing_or_wrong_key_is_401(client, monkeypatch, headers):
    monkeypatch.setenv("API_SHARED_SECRET", "s3cret")
    r = client.post("/diagnose", json={"query": "q"}, headers=headers)
    assert r.status_code == 401


def test_right_key_passes(client, monkeypatch):
    monkeypatch.setenv("API_SHARED_SECRET", "s3cret")
    r = client.post("/diagnose", json={"query": "q"}, headers={"X-API-Key": "s3cret"})
    assert r.status_code == 200


@pytest.mark.parametrize("path", ["/health", "/healthz"])
def test_health_stays_open(client, monkeypatch, path):
    monkeypatch.setenv("API_SHARED_SECRET", "s3cret")
    assert client.get(path).status_code == 200


def test_health_and_healthz_match(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    r1, r2 = client.get("/health"), client.get("/healthz")
    assert r1.json() == r2.json() == {"status": "ok", "llm_key": True}
