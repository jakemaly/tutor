"""FastAPI bridge between assistant-ui's data stream and LangGraph."""

# asyncio preserves cancellation so a browser Stop can reach the model request.
import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

# These libraries adapt the browser stream, define HTTP routes, and represent model messages.
from assistant_stream import RunController, create_run
from assistant_stream.serialization import DataStreamResponse
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from pydantic import BaseModel, ConfigDict

# Local modules separate configuration, graph behavior, and endpoint-specific model setup.
from app.config import Settings
from app.graph import create_graph
from app.models import create_chat_model
from app.resilience import (
    ChatLimits,
    ChatStats,
    ModelTimeout,
    Slot,
    classify_exception,
    learner_message,
    new_request_id,
)

logger = logging.getLogger(__name__)

# Make content-safe chat diagnostics visible in the dev terminal next to uvicorn's logs.
_app_logger = logging.getLogger("app")
if not _app_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:     [%(name)s] %(message)s"))
    _app_logger.addHandler(_handler)
    _app_logger.setLevel(logging.INFO)


class ChatRequest(BaseModel):
    """The text conversation sent by assistant-ui's data-stream runtime."""

    model_config = ConfigDict(extra="ignore")

    # Keep the incoming assistant-ui shape here; validate and convert each part below.
    messages: list[dict[str, Any]]


def _message_text(message: dict[str, Any]) -> str:
    """Read text from the assistant-ui / AI SDK generic message representation."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # File, image, tool, and malformed parts are outside this text-only starter's scope.
        if any(
            not isinstance(part, dict)
            or part.get("type") != "text"
            or not isinstance(part.get("text"), str)
            for part in content
        ):
            raise HTTPException(status_code=422, detail="Only text messages are supported.")
        return "".join(part["text"] for part in content)
    raise HTTPException(status_code=422, detail="Only text messages are supported.")


def _messages_for_graph(messages: list[dict[str, Any]]) -> list[BaseMessage]:
    """Convert frontend messages to LangChain messages, dropping an empty run stub."""
    relevant = list(messages)
    if relevant and relevant[-1].get("role") == "assistant":
        # assistant-ui appends an empty assistant message before sending a new user turn.
        if not _message_text(relevant[-1]).strip():
            relevant.pop()

    result: list[BaseMessage] = []
    for message in relevant:
        role = message.get("role")
        text = _message_text(message)
        if role == "user":
            if not text.strip():
                raise HTTPException(status_code=422, detail="User messages must contain text.")
            result.append(HumanMessage(content=text))
        elif role == "assistant":
            result.append(AIMessage(content=text))
        else:
            raise HTTPException(
                status_code=422, detail="Only user and assistant messages are supported."
            )
    return result


def _text_from_chunk(chunk: AIMessageChunk) -> str:
    """Extract only text from a LangChain delta, ignoring non-text metadata parts."""
    content = chunk.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    return ""


async def _stream_graph(graph: Any, messages: list[BaseMessage]) -> AsyncIterator[str]:
    """Yield text deltas produced by LangGraph's messages stream mode."""
    # The messages mode yields (chunk, metadata); metadata is not displayed in this chat UI.
    async for chunk, _metadata in graph.astream({"messages": messages}, stream_mode="messages"):
        if isinstance(chunk, AIMessageChunk):
            text = _text_from_chunk(chunk)
            if text:
                yield text


async def _stream_with_timeouts(
    source: AsyncIterator[str], limits: ChatLimits
) -> AsyncIterator[str]:
    """Re-yield text; raise ModelTimeout if the model is slow to start, stalls, or runs long."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limits.total_timeout
    iterator = source.__aiter__()
    first = True
    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise ModelTimeout("total")
            step_limit = limits.first_token_timeout if first else limits.idle_timeout
            wait = min(step_limit, remaining)
            try:
                text = await asyncio.wait_for(iterator.__anext__(), timeout=wait)
            except StopAsyncIteration:
                return
            except TimeoutError:
                if wait < step_limit:
                    raise ModelTimeout("total") from None
                raise ModelTimeout("first_token" if first else "idle") from None
            first = False
            yield text
    finally:
        # Closing the generator cancels the underlying model request instead of leaking it.
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                logger.debug("Ignoring error while closing the model stream", exc_info=True)


def _rejection(
    status: int,
    code: str,
    detail: str,
    request_id: str,
    stats: ChatStats,
    started: float,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """A consistent, content-safe JSON rejection that is also counted in diagnostics."""
    stats.record(
        request_id=request_id,
        outcome=f"rejected_{code}",
        status=status,
        duration_ms=round((time.monotonic() - started) * 1000),
    )
    return JSONResponse(
        status_code=status,
        content={"detail": detail, "code": code, "request_id": request_id},
        headers={"X-Request-ID": request_id, **(headers or {})},
    )


class ChatBodyLimit:
    """ASGI middleware: reject oversized /api/chat bodies before FastAPI parses them."""

    def __init__(self, app: Any, max_bytes: int, on_reject: Any) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.on_reject = on_reject

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        is_chat = (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and scope.get("path") == "/api/chat"
        )
        if not is_chat:
            await self.app(scope, receive, send)
            return
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None and declared.isdigit():
            if int(declared) > self.max_bytes:
                await self.on_reject(scope, receive, send)
            else:
                await self.app(scope, receive, send)
            return

        # No Content-Length (chunked upload): buffer up to the limit, then replay the body.
        chunks: list[bytes] = []
        size = 0
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] != "http.request":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_bytes:
                await self.on_reject(scope, receive, send)
                return
            chunks.append(chunk)
            more_body = message.get("more_body", False)
        body = b"".join(chunks)
        replayed = False

        async def replay() -> dict:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def create_app(
    settings: Settings | None = None,
    model: BaseChatModel | None = None,
    limits: ChatLimits | None = None,
) -> FastAPI:
    """Create an app, allowing tests and other integrations to inject a model and limits."""
    app_settings = settings or Settings()
    chat_limits = limits or ChatLimits.from_env()
    # Tests can inject a fake model; normal startup waits until the first configured chat request.
    graph = create_graph(model) if model is not None else None

    app = FastAPI(title="Tutor API", version="0.1.0")
    app.state.settings = app_settings
    app.state.graph = graph
    app.state.chat_stats = ChatStats(limits=chat_limits)

    async def reject_oversized(scope: dict, receive: Any, send: Any) -> None:
        response = _rejection(
            413,
            "request_too_large",
            "Your message is too long. Shorten it or start a new chat, then try again.",
            new_request_id(),
            app.state.chat_stats,
            time.monotonic(),
        )
        await response(scope, receive, send)

    app.add_middleware(
        ChatBodyLimit, max_bytes=chat_limits.max_body_bytes, on_reject=reject_oversized
    )

    @app.get("/api/health")
    async def health() -> dict[str, str | bool]:
        """Report service readiness without returning model URLs, names, or credentials."""
        return {
            "status": "ok",
            "model_configured": app_settings.model_configured or model is not None,
        }

    @app.get("/api/chat/diagnostics")
    async def chat_diagnostics() -> dict:
        """Counts, timings, and outcomes for recent chats. Never includes message text."""
        return app.state.chat_stats.snapshot()

    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> Any:
        """Enforce limits, validate history, run the graph, and stream assistant-ui events."""
        stats: ChatStats = app.state.chat_stats
        request_id = new_request_id()
        started = time.monotonic()

        # Oversized bodies were already rejected by ChatBodyLimit before JSON parsing.
        if len(request.messages) > chat_limits.max_messages:
            return _rejection(
                413,
                "too_many_messages",
                "This conversation is too long. Start a new chat to keep going.",
                request_id,
                stats,
                started,
            )

        input_messages = _messages_for_graph(request.messages)

        if not input_messages:
            raise HTTPException(status_code=422, detail="Send a non-empty text message to start.")
        if any(len(str(m.content)) > chat_limits.max_message_chars for m in input_messages):
            return _rejection(
                413,
                "message_too_long",
                "One of the messages is too long. Shorten it and try again.",
                request_id,
                stats,
                started,
            )

        # 2. Model availability: unconfigured, or failing to start.
        selected_graph = app.state.graph
        if selected_graph is None:
            if not app_settings.model_configured:
                return _rejection(
                    503,
                    "model_not_configured",
                    "Configure LLM_BASE_URL and LLM_MODEL in .env, then restart the app.",
                    request_id,
                    stats,
                    started,
                )
            try:
                # Build lazily so health/UI still work without credentials, then reuse the graph.
                selected_graph = create_graph(create_chat_model(app_settings))
            except Exception as exc:
                logger.exception("Chat model failed to start (request_id=%s)", request_id)
                return _rejection(
                    503,
                    "model_start_failed",
                    "The model could not be started. Check the model settings in .env and the "
                    f"backend logs. (Reference: {request_id}, {type(exc).__name__})",
                    request_id,
                    stats,
                    started,
                )
            app.state.graph = selected_graph

        # 3. Concurrency limit: reject immediately instead of queueing unbounded work.
        if not stats.try_acquire():
            return _rejection(
                429,
                "too_many_concurrent",
                "Too many answers are being generated right now. Wait a few seconds and try again.",
                request_id,
                stats,
                started,
                headers={"Retry-After": str(chat_limits.retry_after_seconds)},
            )
        slot = Slot(stats)
        input_chars = sum(len(str(m.content)) for m in input_messages)

        async def run(controller: RunController) -> None:
            """Forward graph text to the stream and translate failures into safe UI errors."""
            outcome = "completed"
            error_type = ""
            chars_out = 0
            first_token_ms: int | None = None
            stream = _stream_with_timeouts(
                _stream_graph(selected_graph, input_messages), chat_limits
            )
            try:
                async for text in stream:
                    # Do not send more data after the user has pressed Stop or closed the stream.
                    if controller.is_cancelled:
                        outcome = "cancelled"
                        break
                    if first_token_ms is None:
                        first_token_ms = round((time.monotonic() - started) * 1000)
                    chars_out += len(text)
                    controller.append_text(text)
                if outcome == "completed" and chars_out == 0:
                    outcome = "empty_response"
                    controller.add_error(learner_message("empty_response", False, request_id))
            except asyncio.CancelledError:
                # Cancellation is control flow, not a model error to display to the user.
                outcome = "cancelled"
                raise
            except Exception as exc:
                outcome = classify_exception(exc)
                error_type = type(exc).__name__
                # Keep provider details in server logs; the browser receives an actionable message.
                if isinstance(exc, ModelTimeout):
                    logger.warning("Chat model timed out (request_id=%s, %s)", request_id, exc.kind)
                else:
                    logger.exception("Chat model request failed (request_id=%s)", request_id)
                controller.add_error(learner_message(outcome, chars_out > 0, request_id))
            finally:
                # Stop the model request too when the learner pressed Stop mid-answer.
                try:
                    await stream.aclose()
                except Exception:
                    logger.debug("Ignoring error while closing the chat stream", exc_info=True)
                slot.release()
                stats.record(
                    request_id=request_id,
                    outcome=outcome,
                    error_type=error_type or "-",
                    messages=len(input_messages),
                    input_chars=input_chars,
                    output_chars=chars_out,
                    first_token_ms=first_token_ms if first_token_ms is not None else "-",
                    duration_ms=round((time.monotonic() - started) * 1000),
                )

        try:
            response = DataStreamResponse(create_run(run))
        except Exception:
            slot.release()
            raise
        response.headers["X-Request-ID"] = request_id

        # If the browser disconnects before or during the stream, still free the slot.
        body_iterator = getattr(response, "body_iterator", None)
        if body_iterator is not None:

            async def guarded_body() -> AsyncIterator[Any]:
                try:
                    async for part in body_iterator:
                        yield part
                finally:
                    slot.release()

                    # Closing must reach the model stream so Stop cancels the model request.
                    inner_close = getattr(body_iterator, "aclose", None)
                    if inner_close is not None:
                        await inner_close()

            response.body_iterator = guarded_body()
        return response

    return app


# Uvicorn imports this module-level ASGI app when started by the root dev command.
app = create_app()
