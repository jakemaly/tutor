"""Metadata-only tracing around the assistant stream and model calls."""

import asyncio
import logging
import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from langfuse import Langfuse, propagate_attributes

from app.config import Settings

logger = logging.getLogger(__name__)
turn: ContextVar = ContextVar("tutor_turn", default=None)


def create_tracer(settings: Settings) -> Langfuse | None:
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    try:
        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
            environment=os.getenv("VERCEL_ENV", "local"),
            release=os.getenv("VERCEL_GIT_COMMIT_SHA"),
            timeout=2,
            # Keep automatic third-party observations and their payloads outside this exporter.
            should_export_span=lambda span: span.name in {"tutor.chat", "tutor.generate"},
        )
    except Exception:
        logger.warning("Could not initialize Langfuse")
        return None


def safe_trace(method, **kwargs):
    try:
        return method(**kwargs)
    except Exception:
        logger.warning("Could not record Tutor telemetry")
        return None


@contextmanager
def chat_turn(client, thread_id):
    stack = ExitStack()
    span = None
    if client:
        try:
            if thread_id:
                stack.enter_context(propagate_attributes(session_id=str(thread_id)))
            span = stack.enter_context(client.start_as_current_observation(name="tutor.chat"))
        except Exception:
            logger.warning("Could not start Tutor trace")
    token = turn.set(span)
    try:
        yield span
    finally:
        turn.reset(token)
        # Close without the exception because SDK exception events can include provider details.
        safe_trace(stack.close)


@contextmanager
def generation(model):
    parent = turn.get()
    span = (
        safe_trace(
            parent.start_observation, name="tutor.generate", as_type="generation", model=model
        )
        if parent
        else None
    )
    try:
        yield span
    except asyncio.CancelledError:
        if span:
            safe_trace(span.update, metadata={"outcome": "cancelled"})
        raise
    except Exception:
        if span:
            safe_trace(span.update, level="ERROR", status_message="Model call failed")
        raise
    finally:
        if span:
            safe_trace(span.end)


def first_model_token(span):
    if span:
        safe_trace(span.update, completion_start_time=datetime.now(UTC))


def generation_usage(span, usage):
    if span and usage:
        safe_trace(
            span.update,
            usage_details={
                "input": usage["input_tokens"],
                "output": usage["output_tokens"],
                "total": usage["total_tokens"],
            },
        )
