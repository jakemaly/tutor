import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_model_status_endpoint_is_removed():
    client = TestClient(create_app(Settings(_env_file=None)))
    assert client.get("/api/model-status?message_id=reply").status_code == 404


@pytest.mark.parametrize(
    "override",
    [
        {"database_url": None},
        {"chat_spend_reservation_units": None},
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
        "chat_spend_reservation_units": 1234,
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
