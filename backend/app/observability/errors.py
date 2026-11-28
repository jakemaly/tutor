"""Report fixed error messages and a few diagnostic tags to Sentry."""

import logging
import os

import sentry_sdk

from app.config import Settings

logger = logging.getLogger(__name__)


def configure_errors(settings: Settings):
    if not settings.sentry_dsn:
        return None

    def before_send(event, hint):
        # Build the outbound event from approved fields so request and stack data never escape.
        if event.get("message") not in {"Tutor model stream failed", "Tutor API request failed"}:
            return None
        keys = {"event_id", "timestamp", "platform", "level", "message", "release", "environment"}
        clean = {key: event[key] for key in keys if key in event}
        clean["tags"] = {
            key: value
            for key, value in event.get("tags", {}).items()
            if key in {"error_type", "operation"}
        }
        return clean

    try:
        return sentry_sdk.Client(
            dsn=settings.sentry_dsn.get_secret_value(),
            environment=os.getenv("VERCEL_ENV", "local"),
            release=os.getenv("VERCEL_GIT_COMMIT_SHA"),
            send_default_pii=False,
            default_integrations=False,
            max_request_body_size="never",
            include_local_variables=False,
            traces_sample_rate=0,
            before_send=before_send,
            shutdown_timeout=2,
        )
    except Exception:
        logger.warning("Could not initialize Sentry")
        return None


def report_error(client, operation, error):
    if client:
        try:
            message = (
                "Tutor model stream failed" if operation == "chat" else "Tutor API request failed"
            )
            client.capture_event(
                {
                    "message": message,
                    "level": "error",
                    "tags": {"error_type": type(error).__name__, "operation": operation},
                    "fingerprint": [message, type(error).__name__],
                }
            )
        except Exception:
            logger.warning("Could not record a Tutor error in Sentry")
