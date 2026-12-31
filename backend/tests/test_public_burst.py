import asyncio
import json
import os
from pathlib import Path

import httpx
import psycopg
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from pydantic import PrivateAttr

from app.config import Settings
from app.main import create_app


class GatedModel(FakeListChatModel):
    _entered: int = PrivateAttr(default=0)
    _full: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _release: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)

    def bind_tools(self, tools, **kwargs):
        return self

    async def _astream(self, messages, **kwargs):
        text = next(
            message.content for message in reversed(messages) if isinstance(message, HumanMessage)
        )
        self._entered += 1
        if self._entered == 20:
            self._full.set()
        await self._release.wait()
        yield ChatGenerationChunk(message=AIMessageChunk(content=text))


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL is not set")
def test_public_burst_across_instances():
    dsn = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(dsn, autocommit=True) as conn:
        for migration in sorted(
            (Path(__file__).resolve().parents[1] / "migrations").glob("00[1-5]_*.sql")
        ):
            conn.execute(migration.read_text(encoding="utf-8"))
        conn.execute("TRUNCATE chat_admissions")

    async def run():
        model = GatedModel(responses=["unused"])
        settings = Settings(
            _env_file=None,
            suggested_prompts_enabled=False,
            database_url=dsn,
            guest_session_secret="test-secret-with-at-least-32-characters",
            langfuse_public_key=None,
            langfuse_secret_key=None,
            sentry_dsn=None,
            azure_storage_account_url=None,
            azure_storage_container=None,
            azure_storage_sas=None,
            parallel_api_key=None,
        )
        apps = [create_app(settings, model=model) for _ in range(2)]
        clients = [
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=apps[i % 2]), base_url="http://test"
            )
            for i in range(21)
        ]

        def body(text):
            return {"messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]}

        def output(response):
            return "".join(
                json.loads(line[2:]) for line in response.text.splitlines() if line.startswith("0:")
            )

        tasks = []
        try:
            sessions = await asyncio.gather(*(client.get("/api/session") for client in clients))
            assert all(response.status_code == 204 for response in sessions)
            tasks = [
                asyncio.create_task(clients[i].post("/api/chat", json=body(f"guest-{i}")))
                for i in range(20)
            ]
            await asyncio.wait_for(model._full.wait(), timeout=30)
            rejected = await asyncio.wait_for(clients[20].post("/api/chat", json=body("next")), 30)
            assert rejected.status_code == 429
            assert rejected.json()["reason"] == "concurrent_limit"
            model._release.set()
            responses = await asyncio.wait_for(asyncio.gather(*tasks), timeout=30)
            for i, response in enumerate(responses):
                assert response.status_code == 200
                assert output(response) == f"guest-{i}"
            with psycopg.connect(dsn) as conn:
                assert (
                    conn.execute(
                        "SELECT count(*) FROM chat_admissions WHERE status = 'active'"
                    ).fetchone()[0]
                    == 0
                )
            next_response = await asyncio.wait_for(
                clients[20].post("/api/chat", json=body("next")), 30
            )
            assert next_response.status_code == 200
            assert output(next_response) == "next"
            with psycopg.connect(dsn) as conn:
                assert (
                    conn.execute(
                        "SELECT count(*) FROM chat_admissions WHERE status = 'active'"
                    ).fetchone()[0]
                    == 0
                )
        finally:
            model._release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.gather(*(client.aclose() for client in clients))

    asyncio.run(run())
