import asyncio
import json

import httpx
import psycopg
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


def test_public_burst_across_instances(database):
    async def run():
        model = GatedModel(responses=["unused"])
        settings = Settings(
            _env_file=None,
            suggested_prompts_enabled=False,
            database_url=database,
            guest_session_secret="a" * 32,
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
            with psycopg.connect(database) as conn:
                statuses = conn.execute("SELECT DISTINCT status FROM chat_admissions").fetchall()
            assert statuses == [("finished",)]
            next_response = await asyncio.wait_for(
                clients[20].post("/api/chat", json=body("next")), 30
            )
            assert next_response.status_code == 200
            assert output(next_response) == "next"
        finally:
            model._release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.gather(*(client.aclose() for client in clients))

    asyncio.run(run())
