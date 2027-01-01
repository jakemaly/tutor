import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.mark.parametrize(
    ("override", "ready"),
    [
        ({}, True),
        ({"llm_model": "other", "llm_base_url": "https://openrouter.ai/api/v1"}, True),
        ({"database_url": None}, False),
        ({"guest_session_secret": "too-short"}, False),
        ({"llm_model": "socratic-tutor-base"}, False),
        ({"llm_base_url": None}, False),
        ({"llm_base_url": "model.invalid/v1"}, False),
        ({"llm_api_key": " "}, False),
    ],
)
def test_deployment_config_gate_is_private_and_does_not_wake_model(monkeypatch, override, ready):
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
    assert response.status_code == (200 if ready else 503)
    assert response.json() == {"ready": ready}
    assert response.headers["cache-control"] == "no-store"
    assert client.app.state.graph is None
