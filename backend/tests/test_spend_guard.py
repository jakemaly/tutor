import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.admission import MemoryAdmissions, PostgresAdmissions
from app.config import Settings
from app.guest import COOKIE, GuestSessions
from app.main import create_app


def test_spend_reserves_every_attempt_across_guests():
    store = MemoryAdmissions(250, 20, 60, reservation_units=2_500_000)
    assert store.admit("a", "one").admitted
    assert store.reserve("a", "one").admitted
    store.release("a", "one")
    assert store.admit("a", "one").admitted
    assert store.reserve("a", "one").admitted
    store.release("a", "one")
    assert store.admit("b", "two").admitted
    assert store.reserve("b", "two").reason == "spend_daily_limit"


def test_concurrent_reservations_cannot_exceed_daily_cap():
    store = MemoryAdmissions(250, 20, 60, reservation_units=2_500_000)
    for n in range(10):
        assert store.admit(str(n), str(n)).admitted
    with ThreadPoolExecutor(max_workers=10) as pool:
        decisions = list(pool.map(lambda n: store.reserve(str(n), str(n)), range(10)))
    assert sum(decision.admitted for decision in decisions) == 2


def test_lifetime_cap_does_not_reset_with_a_new_month():
    store = MemoryAdmissions(250, 20, 60, reservation_units=1)
    store.spend[date(2020, 1, 1)] = 150_000_000
    assert store.admit("new-cookie", "new-request").admitted
    assert store.reserve("new-cookie", "new-request").reason == "spend_total_limit"


def test_prior_dev_cookie_is_compatible_in_both_directions():
    guests = GuestSessions(b"a" * 32, 3600)
    prior_cookie = (
        "v1.AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA.1000003600."
        "3Uz-FmHJW4pcaX01IkvuPYMkp56pUCPk-7A0ll5RkkI"
    )
    assert guests.read(prior_cookie).signed
    assert guests.issue("A" * 43, now=1_000_000_000) == prior_cookie


def test_unsigned_and_forged_cookies_never_recover_existing_history():
    app = create_app(Settings(_env_file=None, guest_session_secret="a" * 32))
    token = "A" * 43
    signed = app.state.guests.issue(token)
    legitimate = TestClient(app, cookies={COOKIE: signed})
    thread = legitimate.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    forged = GuestSessions(b"b" * 32, 3600).issue(token)
    for value in (token, forged):
        attacker = TestClient(app, cookies={COOKIE: value})
        response = attacker.get("/api/session")
        assert response.status_code == 204
        assert (
            sha256(token.encode()).hexdigest()
            != app.state.guests.read(response.cookies[COOKIE]).owner
        )
        assert attacker.get(f"/api/threads/{thread}/history").status_code == 404


def test_session_mint_is_globally_limited():
    store = MemoryAdmissions(250, 20, 60, session_daily_limit=2)
    app = create_app(Settings(_env_file=None, guest_session_secret="a" * 32), admissions=store)
    assert TestClient(app).get("/api/session").status_code == 204
    assert TestClient(app).get("/api/session").status_code == 204
    assert TestClient(app).get("/api/session").status_code == 429


def test_missing_secret_never_issues_unsigned_session(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    app = create_app(Settings(_env_file=None), admissions=MemoryAdmissions(250, 20, 60))
    response = TestClient(app).get("/api/session")
    assert response.status_code == 503
    assert COOKIE not in response.cookies


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL is not set")
def test_postgres_workers_share_spend_and_mint_limits():
    dsn = os.environ["TEST_DATABASE_URL"]
    migrations = Path(__file__).resolve().parents[1] / "migrations"
    with psycopg.connect(dsn, autocommit=True) as conn:
        for migration in sorted(migrations.glob("*.sql")):
            conn.execute(migration.read_text(encoding="utf-8"))
        conn.execute("TRUNCATE chat_admissions, chat_spend_days, guest_session_mints")
    stores = [
        PostgresAdmissions(dsn, 250, 20, 60, reservation_units=2_500_000, session_daily_limit=2)
        for _ in range(8)
    ]
    for n in range(8):
        assert stores[n].admit(str(n), str(n)).admitted
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda n: stores[n].reserve(str(n), str(n)), range(8)))
    assert sum(result.admitted for result in results) == 2
    with ThreadPoolExecutor(max_workers=8) as pool:
        mints = list(pool.map(lambda store: store.mint_session(), stores))
    assert sum(mints) == 2


def test_settings_control_local_spend_and_session_mint_limits():
    app = create_app(
        Settings(
            _env_file=None, chat_spend_reservation_units=2_500_000, guest_session_daily_mint_limit=2
        )
    )
    store = app.state.admissions
    assert store.reservation_units == 2_500_000
    assert TestClient(app).get("/api/session").status_code == 204
    assert TestClient(app).get("/api/session").status_code == 204
    assert TestClient(app).get("/api/session").status_code == 429
    assert store.admit("a", "1").admitted
    assert store.admit("b", "2").admitted
    assert store.reserve("a", "1").admitted
    assert store.reserve("b", "2").admitted
    assert store.admit("c", "3").admitted
    assert store.reserve("c", "3").reason == "spend_daily_limit"


def test_default_local_budget_allows_multiple_attempts():
    store = create_app(Settings(_env_file=None)).state.admissions
    assert store.admit("a", "1").admitted
    store.release("a", "1")
    assert store.admit("a", "2").admitted


def test_vercel_requires_explicit_cost_configuration(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    app = create_app(
        Settings(
            _env_file=None,
            database_url="postgresql://example.invalid/db",
            guest_session_secret="a" * 32,
        )
    )
    assert TestClient(app).get("/api/session").status_code == 503
    assert app.state.admissions.__class__.__name__ == "UnavailableAdmissions"
    configured = create_app(
        Settings(
            _env_file=None,
            database_url="postgresql://example.invalid/db",
            guest_session_secret="a" * 32,
            chat_spend_reservation_units=1234,
            guest_session_daily_mint_limit=17,
        )
    )
    assert configured.state.admissions.reservation_units == 1234
    assert configured.state.admissions.session_daily_limit == 17


def test_spend_denials_have_distinct_http_contracts():
    from datetime import UTC, datetime, timedelta

    from app.admission import Decision
    from app.main import _limit_response

    reset = datetime.now(UTC) + timedelta(hours=1)
    daily = _limit_response(Decision(admitted=False, reason="spend_daily_limit", reset_at=reset))
    total = _limit_response(Decision(admitted=False, reason="spend_total_limit"))
    assert daily.status_code == 429
    assert b"spend_daily_limit" in daily.body
    assert int(daily.headers["retry-after"]) > 0
    assert b"reset_at" in daily.body
    assert total.status_code == 503
    assert b"spend_total_limit" in total.body


def test_reload_does_not_spend_another_session():
    app = create_app(Settings(_env_file=None, guest_session_daily_mint_limit=1))
    returning = TestClient(app)
    assert returning.get("/api/session").status_code == 204
    assert TestClient(app).get("/api/session").status_code == 429
    assert returning.get("/api/session").status_code == 204


def test_vercel_short_signing_secret_fails_closed(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    app = create_app(
        Settings(_env_file=None, guest_session_secret="short"),
        admissions=MemoryAdmissions(250, 20, 60),
    )
    assert TestClient(app).get("/api/session").status_code == 503
