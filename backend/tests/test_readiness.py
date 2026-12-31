import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.mark.parametrize(
    "override",
    [
        {"database_url": None},
        {"guest_session_secret": "too-short"},
        {"llm_model": "socratic-tutor-base"},
        {"llm_base_url": None},
        {"llm_api_key": " "},
        {},
    ],
)
def test_deployment_config_gate_is_private_and_does_not_wake_model(monkeypatch, override):
    monkeypatch.setenv("VERCEL", "1")
    configured = {
        "llm_model": "socratic-tutor",
        "llm_base_url": "https://model.invalid",
        "llm_api_key": "private",
        "database_url": "postgresql://database.invalid/tutor",
        "guest_session_secret": "a" * 32,
    }
    client = TestClient(create_app(Settings(_env_file=None, **(configured | override))))
    assert client.get("/api/health").status_code == 200
    response = client.get("/api/ready")
    assert response.status_code == (503 if override else 200)
    assert response.json() == {"ready": not override}
    assert response.headers["cache-control"] == "no-store"
    assert client.app.state.graph is None


@pytest.mark.parametrize("llm_base_url", ["https://openrouter.ai/api/v1"])
def test_deployment_config_accepts_openrouter(monkeypatch, llm_base_url):
    monkeypatch.setenv("VERCEL", "1")
    configured = {
        "llm_model": "other-model",
        "llm_base_url": llm_base_url,
        "llm_api_key": "private",
        "database_url": "postgresql://database.invalid/tutor",
        "guest_session_secret": "a" * 32,
    }
    client = TestClient(create_app(Settings(_env_file=None, **configured)))
    response = client.get("/api/ready")
    assert response.status_code == 200
    assert response.json() == {"ready": True}
    assert client.app.state.graph is None


@pytest.mark.parametrize(
    "llm_base_url",
    [
        "https://openrouter.ai.example.com/v1",
        "https://example.com/openrouter.ai",
        "http://openrouter.ai/api/v1",
        "https://www.openrouter.ai/api/v1",
    ],
)
def test_deployment_config_rejects_lookalike_openrouter_url(monkeypatch, llm_base_url):
    monkeypatch.setenv("VERCEL", "1")
    configured = {
        "llm_model": "other-model",
        "llm_base_url": llm_base_url,
        "llm_api_key": "private",
        "database_url": "postgresql://database.invalid/tutor",
        "guest_session_secret": "a" * 32,
    }
    client = TestClient(create_app(Settings(_env_file=None, **configured)))
    response = client.get("/api/ready")
    assert response.status_code == 503
    assert response.json() == {"ready": False}


def test_deployment_config_rejects_openrouter_without_key(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    configured = {
        "llm_model": "other-model",
        "llm_base_url": "https://openrouter.ai/api/v1",
        "llm_api_key": " ",
        "database_url": "postgresql://database.invalid/tutor",
        "guest_session_secret": "a" * 32,
    }
    client = TestClient(create_app(Settings(_env_file=None, **configured)))
    response = client.get("/api/ready")
    assert response.status_code == 503
    assert response.json() == {"ready": False}
