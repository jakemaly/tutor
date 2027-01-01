import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

import app.main as main
from app.config import Settings
from app.main import create_app
from app.resilience import ChatLimits

# Default settings without reading .env or the environment, so no keys are needed.
CONFIGURED = Settings.model_construct(llm_base_url="http://test", llm_model="test")
UNCONFIGURED = Settings.model_construct()


FAST_LIMITS = ChatLimits(
    max_concurrent=2,
    max_body_bytes=20_000,
    max_messages=10,
    max_message_chars=2_000,
    first_token_timeout=0.3,
    idle_timeout=0.3,
    total_timeout=5.0,
)

SCRIPTS: dict[str, list[Any]] = {
    "hello": ["Hello ", "learner!"],
    "slow": [0.4, "Slow ", 0.2, "answer."],
    "hang": [10.0, "never"],
    "stall": ["Partial ", "answer", 10.0, "never"],
    "fail-midway": ["Partial ", "answer", ConnectionResetError("dropped")],
    "fail-early": [ConnectionRefusedError("model server down")],
    "empty": [""],
}


class ScriptedModel(BaseChatModel):
    """A fake chat model whose streaming behavior is chosen by the last message."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    @property
    def _llm_type(self) -> str:
        return "scripted-test-model"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("ScriptedModel only supports async use.")

    async def _astream(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> AsyncIterator[ChatGenerationChunk]:
        for step in SCRIPTS[str(messages[-1].content)]:
            if isinstance(step, float):
                await asyncio.sleep(step)
            elif isinstance(step, BaseException):
                raise step
            else:
                yield ChatGenerationChunk(message=AIMessageChunk(content=step))

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = ""
        async for chunk in self._astream(messages, stop, run_manager, **kwargs):
            text += str(chunk.message.content)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def make_app(**overrides: Any):
    options = {"settings": CONFIGURED, "model": ScriptedModel(), "limits": FAST_LIMITS}
    options.update(overrides)
    return create_app(**options)


def body(text: str) -> dict:
    return {"messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]}


def client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def wait_until(condition, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not condition():
        if loop.time() > end:
            raise AssertionError("condition was not met in time")
        await asyncio.sleep(0.02)


async def assert_recovers(c: httpx.AsyncClient) -> None:
    """After any failure, a brand-new request must still work normally."""
    response = await c.post("/api/chat", json=body("hello"))
    assert response.status_code == 200
    assert "learner!" in response.text


# --- Normal flow ---------------------------------------------------------------------------


def test_normal_answer_streams_and_sets_request_id():
    async def scenario():
        async with client(make_app()) as c:
            response = await c.post("/api/chat", json=body("hello"))
            assert response.status_code == 200
            assert "Hello " in response.text and "learner!" in response.text
            assert response.headers.get("x-request-id")

    asyncio.run(scenario())


# --- Request limits (OWASP API4) ------------------------------------------------------------


def test_oversized_body_is_rejected_with_clear_message():
    async def scenario():
        async with client(make_app()) as c:
            response = await c.post("/api/chat", json=body("x" * 30_000))
            assert response.status_code == 413
            data = response.json()
            assert data["code"] == "request_too_large"
            assert "too long" in data["detail"]
            await assert_recovers(c)

    asyncio.run(scenario())


def test_too_many_messages_is_rejected():
    async def scenario():
        many = {"messages": body("hello")["messages"] * 11}
        async with client(make_app()) as c:
            response = await c.post("/api/chat", json=many)
            assert response.status_code == 413
            assert response.json()["code"] == "too_many_messages"

    asyncio.run(scenario())


def test_single_message_too_long_is_rejected():
    async def scenario():
        async with client(make_app()) as c:
            response = await c.post("/api/chat", json=body("y" * 3_000))
            assert response.status_code == 413
            assert response.json()["code"] == "message_too_long"

    asyncio.run(scenario())


def test_invalid_json_still_returns_422():
    async def scenario():
        async with client(make_app()) as c:
            response = await c.post(
                "/api/chat", content=b"{not json", headers={"content-type": "application/json"}
            )
            assert response.status_code == 422

    asyncio.run(scenario())


# --- Unavailable / unconfigured model -------------------------------------------------------


def test_unconfigured_model_returns_503_with_next_step():
    async def scenario():
        async with client(make_app(settings=UNCONFIGURED, model=None)) as c:
            response = await c.post("/api/chat", json=body("hello"))
            assert response.status_code == 503
            data = response.json()
            assert data["code"] == "model_not_configured"
            assert "LLM_MODEL" in data["detail"]

    asyncio.run(scenario())


def test_model_that_fails_to_start_returns_503(monkeypatch):
    def broken_model(_settings):
        raise ConnectionRefusedError("model server is not running")

    monkeypatch.setattr(main, "create_chat_model", broken_model)

    async def scenario():
        async with client(make_app(model=None)) as c:
            response = await c.post("/api/chat", json=body("hello"))
            assert response.status_code == 503
            data = response.json()
            assert data["code"] == "model_start_failed"
            assert data["request_id"] in data["detail"]

    asyncio.run(scenario())


def test_model_server_unreachable_during_run_shows_error_and_recovers():
    async def scenario():
        async with client(make_app()) as c:
            response = await c.post("/api/chat", json=body("fail-early"))
            assert response.status_code == 200
            assert "Could not reach the model server" in response.text
            await assert_recovers(c)

    asyncio.run(scenario())


# --- Slow, stalled, failing, and empty responses --------------------------------------------


def test_slow_model_hits_first_token_timeout():
    async def scenario():
        async with client(make_app()) as c:
            response = await c.post("/api/chat", json=body("hang"))
            assert "took too long to start" in response.text
            await assert_recovers(c)

    asyncio.run(scenario())


def test_stall_after_partial_output_keeps_partial_text():
    async def scenario():
        async with client(make_app()) as c:
            response = await c.post("/api/chat", json=body("stall"))
            assert "Partial " in response.text  # partial answer is preserved in the stream
            assert "The answer was cut off." in response.text
            assert "stopped responding" in response.text
            await assert_recovers(c)

    asyncio.run(scenario())


def test_failure_partway_through_keeps_partial_text():
    async def scenario():
        app = make_app()
        async with client(app) as c:
            response = await c.post("/api/chat", json=body("fail-midway"))
            assert "Partial " in response.text
            assert "The answer was cut off." in response.text
            assert "Reference:" in response.text
            await assert_recovers(c)
            outcomes = (await c.get("/api/chat/diagnostics")).json()["outcomes"]
            assert outcomes.get("model_unavailable") == 1

    asyncio.run(scenario())


def test_empty_response_is_reported_not_silent():
    async def scenario():
        async with client(make_app()) as c:
            response = await c.post("/api/chat", json=body("empty"))
            assert "empty response" in response.text
            await assert_recovers(c)

    asyncio.run(scenario())


def test_total_timeout_stops_long_answers():
    async def scenario():
        limits = ChatLimits(first_token_timeout=5, idle_timeout=5, total_timeout=0.3)
        async with client(make_app(limits=limits)) as c:
            response = await c.post("/api/chat", json=body("slow"))
            assert "took too long and was stopped" in response.text

    asyncio.run(scenario())


# --- Concurrency, cancellation, and recovery ------------------------------------------------


def test_concurrency_limit_rejects_extra_requests_then_recovers():
    async def scenario():
        app = make_app()
        async with client(app) as c:
            responses = await asyncio.gather(
                *(c.post("/api/chat", json=body("slow")) for _ in range(3))
            )
            statuses = sorted(r.status_code for r in responses)
            assert statuses == [200, 200, 429]
            rejected = next(r for r in responses if r.status_code == 429)
            assert rejected.headers["retry-after"] == "2"
            assert rejected.json()["code"] == "too_many_concurrent"
            assert app.state.chat_stats.active == 0
            await assert_recovers(c)

    asyncio.run(scenario())


def test_mixed_concurrent_load_with_failures_and_cancellation():
    async def scenario():
        limits = ChatLimits(
            max_concurrent=3, first_token_timeout=0.3, idle_timeout=0.3, total_timeout=5
        )
        app = make_app(limits=limits)
        async with client(app) as c:
            stats = app.state.chat_stats
            cancelled = asyncio.create_task(c.post("/api/chat", json=body("slow")))
            await wait_until(lambda: stats.active == 1)
            others = asyncio.gather(
                c.post("/api/chat", json=body("fail-midway")),
                c.post("/api/chat", json=body("hang")),
                c.post("/api/chat", json=body("slow")),  # over the limit of 3 -> rejected
            )
            await asyncio.sleep(0.05)
            cancelled.cancel()  # simulates a dropped connection / browser Stop
            with suppress(asyncio.CancelledError):
                await cancelled
            results = await others
            assert any(r.status_code == 429 for r in results)
            await wait_until(lambda: stats.active == 0)
            await assert_recovers(c)

    asyncio.run(scenario())


def test_client_disconnect_frees_slot_and_next_request_works():
    async def scenario():
        app = make_app(limits=ChatLimits(max_concurrent=1, total_timeout=5))
        async with client(app) as c:
            stats = app.state.chat_stats
            task = asyncio.create_task(c.post("/api/chat", json=body("slow")))
            await wait_until(lambda: stats.active == 1)
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await wait_until(lambda: stats.active == 0)
            await assert_recovers(c)

    asyncio.run(scenario())


# --- Content-safe diagnostics ---------------------------------------------------------------


def test_diagnostics_and_logs_never_contain_message_text(caplog):
    secret = "my-private-question-42"
    SCRIPTS[secret] = ["Answer ", ConnectionResetError("dropped")]

    async def scenario():
        async with client(make_app()) as c:
            await c.post("/api/chat", json=body(secret))
            return (await c.get("/api/chat/diagnostics")).json()

    with caplog.at_level(logging.INFO):
        diagnostics = asyncio.run(scenario())
    assert secret not in json.dumps(diagnostics)
    assert secret not in caplog.text
    assert "chat_request" in caplog.text  # the failure was logged, not silently dropped
    assert diagnostics["outcomes"].get("model_unavailable") == 1
    del SCRIPTS[secret]
