"""Limits, error classification, and content-safe diagnostics for /api/chat.

Nothing in this module stores or logs message text. Diagnostics only record sizes,
counts, timings, outcomes, and exception class names, so they are safe to share.
"""

import logging
import os
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field

logger = logging.getLogger("app.chat")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class ChatLimits:
    """Resource limits for /api/chat (OWASP API4). Override with environment variables."""

    max_concurrent: int = 4
    max_body_bytes: int = 64_000
    max_messages: int = 50
    max_message_chars: int = 8_000
    first_token_timeout: float = 30.0
    idle_timeout: float = 30.0
    total_timeout: float = 120.0
    retry_after_seconds: int = 2

    @classmethod
    def from_env(cls) -> "ChatLimits":
        return cls(
            max_concurrent=_env_int("CHAT_MAX_CONCURRENT", cls.max_concurrent),
            max_body_bytes=_env_int("CHAT_MAX_BODY_BYTES", cls.max_body_bytes),
            max_messages=_env_int("CHAT_MAX_MESSAGES", cls.max_messages),
            max_message_chars=_env_int("CHAT_MAX_MESSAGE_CHARS", cls.max_message_chars),
            first_token_timeout=_env_float("CHAT_FIRST_TOKEN_TIMEOUT", cls.first_token_timeout),
            idle_timeout=_env_float("CHAT_IDLE_TIMEOUT", cls.idle_timeout),
            total_timeout=_env_float("CHAT_TOTAL_TIMEOUT", cls.total_timeout),
        )


class ModelTimeout(Exception):
    """Raised when the model is too slow; `kind` is first_token, idle, or total."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def classify_exception(exc: BaseException) -> str:
    """Map an exception chain to a stable category using class names only (no messages)."""
    if isinstance(exc, ModelTimeout):
        return f"timeout_{exc.kind}"
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        name = type(current).__name__.lower()
        if "notfound" in name:
            return "model_not_found"
        if "authentication" in name or "permissiondenied" in name:
            return "auth_failed"
        if "ratelimit" in name:
            return "rate_limited"
        if "timeout" in name:
            return "timeout_provider"
        if "connect" in name or "remoteprotocol" in name or "network" in name:
            return "model_unavailable"
        if "internalserver" in name or "serviceunavailable" in name or "apistatus" in name:
            return "model_server_error"
        current = current.__cause__ or current.__context__
    return "model_error"


_LEARNER_MESSAGES = {
    "timeout_first_token": (
        "The model took too long to start answering. Wait a moment and try again, "
        "or ask a shorter question."
    ),
    "timeout_idle": "The model stopped responding partway through. Try asking again.",
    "timeout_total": "The answer took too long and was stopped. Try a shorter or simpler question.",
    "timeout_provider": "The model server timed out. Wait a moment and try again.",
    "model_unavailable": (
        "Could not reach the model server. Make sure it is running, then try again."
    ),
    "model_not_found": (
        "The configured model is not available on the model server. Check LLM_MODEL in .env."
    ),
    "auth_failed": "The model server rejected the credentials. Check LLM_API_KEY in .env.",
    "rate_limited": "The model server is busy right now. Wait a few seconds and try again.",
    "model_server_error": "The model server had an internal error. Try again in a moment.",
    "empty_response": (
        "The model returned an empty response. Try asking again or rephrasing your question."
    ),
    "model_error": (
        "The model request failed. Try again; if it keeps happening, check LLM_BASE_URL, "
        "LLM_MODEL, LLM_API_KEY, and the backend logs."
    ),
}


def learner_message(category: str, partial: bool, request_id: str) -> str:
    """A clear explanation plus a next step, with a reference developers can find in logs."""
    text = _LEARNER_MESSAGES.get(category, _LEARNER_MESSAGES["model_error"])
    if partial:
        text = "The answer was cut off. " + text
    return f"{text} (Reference: {request_id})"


@dataclass
class ChatStats:
    """In-process counters exposed by /api/chat/diagnostics. Contains no message content."""

    limits: ChatLimits
    active: int = 0
    outcomes: Counter = field(default_factory=Counter)
    recent: list[dict] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def try_acquire(self) -> bool:
        if self.active >= self.limits.max_concurrent:
            return False
        self.active += 1
        return True

    def release(self) -> None:
        self.active = max(0, self.active - 1)

    def record(self, **event: object) -> None:
        """Count an outcome, keep the last 50 events, and log one content-safe line."""
        outcome = str(event.get("outcome", "unknown"))
        self.outcomes[outcome] += 1
        self.recent.append(event)
        del self.recent[:-50]
        level = logging.INFO if outcome in ("completed", "cancelled") else logging.WARNING
        logger.log(
            level,
            "chat_request %s",
            " ".join(f"{key}={value}" for key, value in event.items()),
        )

    def snapshot(self) -> dict:
        return {
            "active": self.active,
            "max_concurrent": self.limits.max_concurrent,
            "outcomes": dict(self.outcomes),
            "recent": list(self.recent[-20:]),
            "uptime_seconds": round(time.time() - self.started_at, 1),
        }


class Slot:
    """One concurrency slot; release() is safe to call more than once."""

    def __init__(self, stats: ChatStats) -> None:
        self._stats = stats
        self._held = True

    def release(self) -> None:
        if self._held:
            self._held = False
            self._stats.release()
