"""Server-side abuse limits: admission before attachments/model, 429 contract, slot release."""

import asyncio
import json
import os
import secrets
import threading
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel as BaseFakeChatModel
from pydantic import PrivateAttr

from app.admission import (
    AdmissionUnavailable,
    MemoryAdmissions,
    PostgresAdmissions,
    UnavailableAdmissions,
)
from app.attachment_store import MemoryAttachments
from app.config import Settings
from app.main import ChatRequest, create_app


class RecordingModel(BaseFakeChatModel):
    _calls: int = PrivateAttr(default=0)

    def bind_tools(self, tools, **kwargs):
        return self

    async def _astream(self, messages, **kwargs):
        self._calls += 1
        async for chunk in super()._astream(messages, **kwargs):
            yield chunk


class SpyAttachments(MemoryAttachments):
    def __init__(self):
        super().__init__()
        self.reads = 0

    def get(self, owner, source_id):
        self.reads += 1
        return super().get(owner, source_id)


def settings(**overrides) -> Settings:
    values = {
        "llm_base_url": "https://example.invalid/v1",
        "llm_model": "test-model",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def guest_client(app) -> tuple[TestClient, str]:
    client = TestClient(app)
    response = client.get("/api/session")
    assert response.status_code == 204
    token = app.state.guests.read(response.cookies["tutor_guest"]).token
    return client, sha256(token.encode()).hexdigest()


def chat_body(text="Hi", request_id=None, attachment=None) -> dict:
    content = [{"type": "text", "text": text}]
    if attachment:
        content.append({"type": "file", "data": f"/api/attachments/{attachment}"})
    body = {"messages": [{"role": "user", "content": content}]}
    if request_id:
        body["request_id"] = request_id
    return body


def store(daily_limit=250, max_concurrent=20, lease_s=60.0) -> MemoryAdmissions:
    return MemoryAdmissions(daily_limit, max_concurrent, lease_s)


def used(admissions: MemoryAdmissions, owner: str) -> int:
    return sum(1 for row in admissions.rows.values() if row["owner"] == owner)


def active(admissions: MemoryAdmissions) -> int:
    return sum(1 for row in admissions.rows.values() if row["status"] == "active")


def test_250th_reply_is_admitted_and_the_next_gets_the_daily_limit_contract() -> None:
    admissions = store()
    model = RecordingModel(responses=["ok"])
    client, owner = guest_client(create_app(settings(), model=model, admissions=admissions))
    for index in range(249):
        assert admissions.admit(owner, f"fixture-{index}").admitted
        admissions.release(owner, f"fixture-{index}")

    assert client.post("/api/chat", json=chat_body(request_id="r250")).status_code == 200
    response = client.post("/api/chat", json=chat_body(request_id="r251"))

    assert response.status_code == 429
    body = response.json()
    assert body["reason"] == "daily_limit"
    assert body["limit"] == 250
    reset_at = datetime.strptime(body["reset_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    assert reset_at.time().isoformat() == "00:00:00"
    assert 0 < (reset_at - datetime.now(UTC)).total_seconds() <= 86400
    assert 1 <= int(response.headers["Retry-After"]) <= 86400
    assert model._calls == 1


def test_lower_configured_limit_is_returned_by_the_api() -> None:
    model = RecordingModel(responses=["ok"])
    client, _ = guest_client(create_app(settings(chat_daily_limit=2), model=model))
    for request_id in ("a", "b"):
        assert client.post("/api/chat", json=chat_body(request_id=request_id)).status_code == 200

    response = client.post("/api/chat", json=chat_body(request_id="c"))

    assert response.status_code == 429
    assert response.json()["limit"] == 2


def test_busy_guest_gets_concurrent_limit_without_reading_attachments_or_calling_model() -> None:
    admissions = store()
    attachments = SpyAttachments()
    model = RecordingModel(responses=["ok"])
    app = create_app(settings(), model=model, admissions=admissions, attachment_store=attachments)
    client, owner = guest_client(app)
    assert admissions.admit(owner, "running").admitted

    response = client.post("/api/chat", json=chat_body(attachment=str(uuid4())))

    assert response.status_code == 429
    assert response.json() == {
        "reason": "concurrent_limit",
        "detail": "A reply is already running.",
    }
    assert "Retry-After" not in response.headers
    assert model._calls == 0
    assert attachments.reads == 0
    assert used(admissions, owner) == 1


def test_app_wide_concurrency_is_configurable() -> None:
    admissions = store(max_concurrent=1)
    model = RecordingModel(responses=["ok"])
    client, _ = guest_client(create_app(settings(), model=model, admissions=admissions))
    assert admissions.admit("another-guest", "running").admitted

    response = client.post("/api/chat", json=chat_body())

    assert response.json()["reason"] == "concurrent_limit"
    assert model._calls == 0


def test_request_rejected_after_admission_uses_no_allowance() -> None:
    admissions = store()
    client, owner = guest_client(
        create_app(settings(), model=RecordingModel(responses=["ok"]), admissions=admissions)
    )

    response = client.post("/api/chat", json=chat_body(text="   "))

    assert response.status_code == 422
    assert used(admissions, owner) == 0


def test_unavailable_admission_storage_stops_new_generations() -> None:
    model = RecordingModel(responses=["ok"])
    app = create_app(settings(), model=model, admissions=UnavailableAdmissions())
    client = TestClient(
        app, cookies={"tutor_guest": app.state.guests.issue(secrets.token_urlsafe(32))}
    )

    response = client.post("/api/chat", json=chat_body())

    assert response.status_code == 503
    assert model._calls == 0


def test_unreachable_postgres_raises_admission_unavailable() -> None:
    admissions = PostgresAdmissions("postgresql://u:p@127.0.0.1:1/db", 250, 20, 60)

    with pytest.raises(AdmissionUnavailable):
        admissions.admit("guest", "request")


def test_vercel_without_database_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("VERCEL", "1")
    app = create_app(
        settings(guest_session_secret="a" * 32), model=RecordingModel(responses=["ok"])
    )
    client = TestClient(
        app, cookies={"tutor_guest": app.state.guests.issue(secrets.token_urlsafe(32))}
    )

    assert client.get("/api/session").status_code == 503
    assert client.post("/api/chat", json=chat_body()).status_code == 503


def test_oversized_request_is_rejected_before_admission() -> None:
    admissions = store()
    client, owner = guest_client(
        create_app(
            settings(chat_max_request_bytes=200),
            model=RecordingModel(responses=["ok"]),
            admissions=admissions,
        )
    )

    response = client.post("/api/chat", json=chat_body(text="x" * 500))

    assert response.status_code == 413
    assert used(admissions, owner) == 0


def test_timeout_releases_capacity_and_keeps_partial_text() -> None:
    class BlockingModel(RecordingModel):
        async def _astream(self, messages, **kwargs):
            async for chunk in super()._astream(messages, **kwargs):
                yield chunk
                await asyncio.Event().wait()

    admissions = store(max_concurrent=1)
    model = BlockingModel(responses=["a long streamed response"])
    client, owner = guest_client(
        create_app(
            settings(chat_max_runtime_s=30, chat_idle_timeout_s=0.01),
            model=model,
            admissions=admissions,
        )
    )

    response = client.post("/api/chat", json=chat_body())

    deltas = [json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")]
    assert "".join(deltas) == "a"
    assert "took too long" in response.text
    assert active(admissions) == 0
    assert admissions.admit(owner, "next").admitted


def test_stop_releases_capacity() -> None:
    admissions = store()
    model = RecordingModel(responses=["a long response"], sleep=0.01)
    app = create_app(settings(), model=model, admissions=admissions)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/chat")

    async def stop_after_first_chunk():
        response = await endpoint(
            ChatRequest(messages=chat_body()["messages"], request_id="stop-me"), owner="guest"
        )
        stream = response.body_iterator
        await anext(stream)
        assert active(admissions) == 1
        await stream.aclose()

    asyncio.run(stop_after_first_chunk())

    assert active(admissions) == 0
    assert used(admissions, "guest") == 1


def test_expired_reservation_is_recovered() -> None:
    admissions = store(lease_s=-1)
    assert admissions.admit("guest", "dead-worker").admitted

    assert admissions.admit("guest", "next").admitted


# Postgres checks run when TEST_DATABASE_URL points at a disposable database with superuser rights.
TEST_DSN = os.environ.get("TEST_DATABASE_URL")
MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"
needs_postgres = pytest.mark.skipif(not TEST_DSN, reason="TEST_DATABASE_URL is not set")


@pytest.fixture
def database():
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        for migration in sorted(MIGRATIONS.glob("*.sql")):
            conn.execute(migration.read_text(encoding="utf-8"))
        conn.execute("TRUNCATE chat_admissions, chat_spend_days, guest_session_mints")
    return TEST_DSN


def race(stores: list[PostgresAdmissions], calls: list[tuple[str, str]]) -> list[bool]:
    barrier = threading.Barrier(len(calls))
    results: list[bool] = [False] * len(calls)

    def worker(index):
        barrier.wait()
        owner, request_id = calls[index]
        results[index] = stores[index].admit(owner, request_id).admitted

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(calls))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


@needs_postgres
def test_two_instances_competing_for_the_last_concurrent_slot_admit_one(database) -> None:
    instances = [PostgresAdmissions(database, 250, 1, 60) for _ in range(2)]

    assert sorted(race(instances, [("guest-a", "a"), ("guest-b", "b")])) == [False, True]


@needs_postgres
def test_two_instances_competing_for_the_last_daily_reply_admit_one(database) -> None:
    instances = [PostgresAdmissions(database, 2, 20, 60) for _ in range(2)]
    instances[0].admit("guest", "first")
    instances[0].release("guest", "first")

    assert sorted(race(instances, [("guest", "a"), ("guest", "b")])) == [False, True]


@needs_postgres
def test_postgres_repeat_release_expiry_and_discard(database) -> None:
    admissions = PostgresAdmissions(database, 250, 20, 60)
    assert admissions.admit("guest", "same").admitted
    assert admissions.admit("guest", "same").reason == "concurrent_limit"
    admissions.release("guest", "same")
    assert admissions.admit("guest", "same").admitted
    admissions.discard("guest", "same")
    assert admissions.admit("guest", "other").admitted
    admissions.discard("guest", "other")

    expiring = PostgresAdmissions(database, 250, 20, -1)
    assert expiring.admit("guest", "dead-worker").admitted
    assert admissions.admit("guest", "after-death").admitted

    with psycopg.connect(database) as conn:
        rows = dict(conn.execute("SELECT request_id, attempts FROM chat_admissions").fetchall())
    assert rows == {"same": 1, "dead-worker": 1, "after-death": 1}


@needs_postgres
def test_runtime_role_can_admit_but_cannot_run_migrations(database) -> None:
    password = secrets.token_urlsafe(16)
    with psycopg.connect(database, autocommit=True) as conn:
        conn.execute("DROP ROLE IF EXISTS tutor_runtime_test")
        conn.execute(f"CREATE ROLE tutor_runtime_test LOGIN PASSWORD '{password}'")
        conn.execute("GRANT tutor_runtime TO tutor_runtime_test")
    info = psycopg.conninfo.conninfo_to_dict(database)
    info.update(user="tutor_runtime_test", password=password)
    runtime_dsn = psycopg.conninfo.make_conninfo(**info)

    assert PostgresAdmissions(runtime_dsn, 250, 20, 60).admit("guest", "runtime").admitted
    with psycopg.connect(runtime_dsn) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("CREATE TABLE runtime_cannot_migrate (id int)")
    with psycopg.connect(runtime_dsn) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("ALTER TABLE chat_admissions ADD COLUMN nope int")


def test_spend_limits_are_reported_before_model_execution() -> None:
    from datetime import date

    admissions = MemoryAdmissions(250, 20, 60, reservation_units=2_500_000)
    model = RecordingModel(responses=["ok"])
    client, _ = guest_client(create_app(settings(), model=model, admissions=admissions))
    admissions.spend[datetime.now(UTC).date()] = 5_000_000
    daily = client.post("/api/chat", json=chat_body())
    assert daily.status_code == 429
    assert daily.json()["reason"] == "spend_daily_limit"
    assert daily.json()["reset_at"]
    assert int(daily.headers["Retry-After"]) > 0
    admissions.spend = {date(2020, 1, 1): 150_000_000}
    total = client.post("/api/chat", json=chat_body())
    assert total.status_code == 503
    assert total.json()["reason"] == "spend_total_limit"
    assert model._calls == 0


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_expired_admission_cannot_release_or_discard_replacement(kind, request):
    if kind == "postgres":
        if not TEST_DSN:
            pytest.skip("TEST_DATABASE_URL is not set")
        dsn = request.getfixturevalue("database")
        expired = PostgresAdmissions(dsn, 10, 1, -1)
        current = PostgresAdmissions(dsn, 10, 1, 60)
    else:
        current = MemoryAdmissions(10, 1, -1)
        expired = current
    assert expired.admit("guest", "same", "old").admitted
    current.lease_s = 60
    assert current.admit("guest", "same", "new").admitted
    expired.release("guest", "same", "old")
    expired.discard("guest", "same", "old")
    assert current.admit("guest", "other", "other").reason == "concurrent_limit"
    current.release("guest", "same", "new")
    assert current.admit("guest", "other", "other").admitted


def test_legacy_reused_request_id_consumes_daily_limit():
    admissions = store(daily_limit=2)
    client, _ = guest_client(
        create_app(settings(), model=RecordingModel(responses=["ok"]), admissions=admissions)
    )
    assert client.post("/api/chat", json=chat_body(request_id="same")).status_code == 200
    assert client.post("/api/chat", json=chat_body(request_id="same")).status_code == 200
    response = client.post("/api/chat", json=chat_body(request_id="same"))
    assert response.status_code == 429
    assert response.json()["reason"] == "daily_limit"


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_invalid_preflight_never_consumes_spend(kind, request):
    if kind == "postgres":
        if not TEST_DSN:
            pytest.skip("TEST_DATABASE_URL is not set")
        admissions = PostgresAdmissions(
            request.getfixturevalue("database"), 250, 20, 60, reservation_units=2_500_000
        )
    else:
        admissions = MemoryAdmissions(250, 20, 60, reservation_units=2_500_000)
    model = RecordingModel(responses=["ok"])
    client, _ = guest_client(create_app(settings(), model=model, admissions=admissions))
    for _ in range(3):
        assert client.post("/api/chat", json=chat_body(text="   ")).status_code == 422
    assert client.post("/api/chat", json=chat_body()).status_code == 200
    if kind == "postgres":
        with admissions.connect() as conn:
            spend = conn.execute("SELECT sum(units) AS total FROM chat_spend_days").fetchone()[
                "total"
            ]
    else:
        spend = sum(admissions.spend.values())
    assert spend == 2_500_000
    assert model._calls == 1


def test_oversized_context_never_consumes_spend():
    admissions = MemoryAdmissions(250, 20, 60, reservation_units=2_500_000)
    model = RecordingModel(responses=["ok"])
    client, _ = guest_client(
        create_app(settings(context_budget_tokens=5000), model=model, admissions=admissions)
    )
    response = client.post("/api/chat", json=chat_body(text="long " * 12000))
    assert response.status_code == 422
    assert sum(admissions.spend.values()) == 0
    assert model._calls == 0


@pytest.mark.parametrize("kind", ["memory", "postgres"])
def test_reservation_is_idempotent_and_fenced(kind, request):
    if kind == "postgres":
        if not TEST_DSN:
            pytest.skip("TEST_DATABASE_URL is not set")
        admissions = PostgresAdmissions(request.getfixturevalue("database"), 10, 2, -1)
    else:
        admissions = MemoryAdmissions(10, 2, -1)
    assert admissions.admit("guest", "same", "old").admitted
    admissions.lease_s = 60
    assert admissions.admit("guest", "same", "new").admitted
    assert not admissions.reserve("guest", "same", "old").admitted
    assert admissions.reserve("guest", "same", "new").admitted
    assert admissions.reserve("guest", "same", "new").admitted
    if kind == "postgres":
        with admissions.connect() as conn:
            spend = conn.execute("SELECT sum(units) AS total FROM chat_spend_days").fetchone()[
                "total"
            ]
    else:
        spend = sum(admissions.spend.values())
    assert spend == admissions.reservation_units
