"""Signed guest credentials (#78): chat needs a current credential; saved work stays reachable."""

import secrets
import time
from hashlib import sha256

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel as BaseFakeChatModel
from pydantic import PrivateAttr

from app.admission import MemoryAdmissions
from app.config import Settings
from app.guest import COOKIE, GuestSessions
from app.main import create_app

SECRET = "test-guest-session-secret-0123456789abcdef"


class RecordingModel(BaseFakeChatModel):
    _calls: int = PrivateAttr(default=0)

    def bind_tools(self, tools, **kwargs):
        return self

    async def _astream(self, messages, **kwargs):
        self._calls += 1
        async for chunk in super()._astream(messages, **kwargs):
            yield chunk


def settings(**overrides) -> Settings:
    values = {
        "llm_base_url": "https://example.invalid/v1",
        "llm_model": "test-model",
        "suggested_prompts_enabled": False,
        "guest_session_secret": SECRET,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def browser(app, cookie: str | None = None) -> TestClient:
    """A browser holding exactly one guest cookie value (or none)."""
    client = TestClient(app)
    if cookie is not None:
        client.cookies.set(COOKIE, cookie)
    return client


def open_app(client: TestClient) -> str:
    """Load the page: /api/session issues or renews the credential, which replaces the old one."""
    response = client.get("/api/session")
    assert response.status_code == 204
    credential = response.cookies[COOKIE]
    client.cookies.clear()
    client.cookies.set(COOKIE, credential)
    return credential


def owner_of(token: str) -> str:
    return sha256(token.encode()).hexdigest()


def chat(client: TestClient, request_id: str = "r1"):
    return client.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            "request_id": request_id,
        },
    )


def save_thread(client: TestClient, draft: str) -> str:
    thread = client.post("/api/threads", json={"id": draft}).json()["remoteId"]
    item = {"parentId": None, "message": {"id": f"{draft}-m1", "role": "user", "content": []}}
    response = client.patch(
        f"/api/threads/{thread}/history", json={"operation": "append", "item": item}
    )
    assert response.status_code == 204
    return thread


def test_session_issues_a_signed_expiring_credential_that_starts_chat() -> None:
    model = RecordingModel(responses=["ok"])
    app = create_app(settings(), model=model)
    client = browser(app)

    credential = open_app(client)

    version, token, expires_at, signature = credential.split(".")
    assert version == "v1" and len(token) == 43 and len(signature) == 43
    assert 0 < int(expires_at) - time.time() <= app.state.settings.guest_session_ttl_s
    set_cookie = browser(app).get("/api/session").headers["set-cookie"].lower()
    assert "httponly" in set_cookie and "samesite=lax" in set_cookie
    assert chat(client).status_code == 200
    assert model._calls == 1


def test_missing_invalid_legacy_or_expired_credentials_cannot_start_a_generation() -> None:
    admissions = MemoryAdmissions(250, 20, 60)
    model = RecordingModel(responses=["ok"])
    app = create_app(settings(guest_session_ttl_s=60), model=model, admissions=admissions)
    token = secrets.token_urlsafe(32)
    guests: GuestSessions = app.state.guests
    valid = guests.issue(token)
    tampered = valid[:-1] + ("A" if valid[-1] != "A" else "B")
    forged = GuestSessions(b"someone-else-secret-0123456789abcdef", 60).issue(token)
    expired = guests.issue(token, now=time.time() - 120)

    for cookie in (None, "", "not-a-credential", token, tampered, forged, expired):
        response = chat(browser(app, cookie))
        assert response.status_code == 401, cookie
        assert "session" in response.json()["detail"]

    # Rejected before admission: no allowance used and the model was never called.
    assert model._calls == 0
    assert admissions.rows == {}
    assert chat(browser(app, valid)).status_code == 200


def test_chat_never_mints_a_credential() -> None:
    app = create_app(settings(), model=RecordingModel(responses=["ok"]))

    response = chat(browser(app))

    assert response.status_code == 401
    assert COOKIE not in response.cookies


def test_existing_legacy_guest_reloads_and_reopens_saved_chats() -> None:
    app = create_app(settings(), model=RecordingModel(responses=["ok"]))
    token = secrets.token_urlsafe(32)
    # Saved before credentials were signed, under the bare-token cookie.
    thread = save_thread(browser(app, token), "legacy-draft")

    reloaded = browser(app, token)
    credential = open_app(reloaded)

    assert credential.split(".")[1] == token
    assert [t["remoteId"] for t in reloaded.get("/api/threads").json()["threads"]] == [thread]
    history = reloaded.get(f"/api/threads/{thread}/history").json()
    assert history["headId"] == "legacy-draft-m1"
    assert chat(reloaded).status_code == 200


def test_expired_credential_keeps_saved_chats_and_renews_for_the_same_guest() -> None:
    app = create_app(settings(guest_session_ttl_s=60), model=RecordingModel(responses=["ok"]))
    token = secrets.token_urlsafe(32)
    expired = app.state.guests.issue(token, now=time.time() - 120)
    thread = save_thread(browser(app, app.state.guests.issue(token)), "draft")

    assert chat(browser(app, expired)).status_code == 401
    # Saved chats still open with the expired credential (and the route renews it).
    stale = browser(app, expired)
    assert stale.get(f"/api/threads/{thread}/history").status_code == 200

    renewed = open_app(stale)

    assert renewed.split(".")[1] == token
    assert app.state.guests.is_current(app.state.guests.read(renewed))
    assert chat(stale).status_code == 200


def test_restart_with_a_new_secret_keeps_the_same_guest() -> None:
    token = secrets.token_urlsafe(32)
    before = create_app(settings(guest_session_secret=None))
    old_credential = before.state.guests.issue(token)

    # A second app shares no secret with the first (as after a local restart without
    # GUEST_SESSION_SECRET); /api/session re-signs the same token, so the owner is unchanged.
    after = create_app(settings(guest_session_secret=None), model=RecordingModel(responses=["ok"]))
    client = browser(after, old_credential)
    assert chat(client).status_code == 401
    assert open_app(client).split(".")[1] == token
    assert chat(client).status_code == 200


def test_vercel_without_a_guest_secret_fails_chat_closed_but_keeps_saved_work(monkeypatch) -> None:
    monkeypatch.setenv("VERCEL", "1")
    admissions = MemoryAdmissions(250, 20, 60)
    model = RecordingModel(responses=["ok"])
    app = create_app(settings(guest_session_secret=None), model=model, admissions=admissions)
    client = browser(app)
    open_app(client)
    thread = save_thread(client, "draft")

    assert chat(client).status_code == 503
    assert client.get(f"/api/threads/{thread}/history").status_code == 200
    assert model._calls == 0


def test_saved_chats_and_files_stay_open_during_either_limit() -> None:
    admissions = MemoryAdmissions(1, 20, 60)
    app = create_app(
        settings(chat_daily_limit=1), model=RecordingModel(responses=["ok"]), admissions=admissions
    )
    client = browser(app)
    open_app(client)
    thread = save_thread(client, "draft")
    file_path = "/api/attachments/6f1b8c47-3a8e-4c41-9b0b-3c1f1f2a7e10"
    png = b"\x89PNG\r\n\x1a\nfixture"
    headers = {"content-type": "image/png", "x-file-name": "diagram.png"}
    assert client.put(file_path, content=png, headers=headers).status_code == 200

    assert chat(client, "first").status_code == 200
    daily = chat(client, "second")
    assert daily.status_code == 429 and daily.json()["reason"] == "daily_limit"
    assert daily.json()["limit"] == 1
    assert client.get(f"/api/threads/{thread}/history").status_code == 200
    assert client.get(file_path).content == png

    busy = create_app(settings(), model=RecordingModel(responses=["ok"]))
    busy_client = browser(busy)
    open_app(busy_client)
    busy_thread = save_thread(busy_client, "draft")
    owner = owner_of(busy_client.cookies[COOKIE].split(".")[1])
    assert busy.state.admissions.admit(owner, "running").admitted
    concurrent = chat(busy_client, "next")
    assert concurrent.status_code == 429 and concurrent.json()["reason"] == "concurrent_limit"
    assert busy_client.get(f"/api/threads/{busy_thread}/history").status_code == 200
    assert busy_client.get("/api/threads").status_code == 200
