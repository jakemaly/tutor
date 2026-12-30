"""Expose only the tutor's routes from the snapshot deployment's vLLM server.

The snapshot deployment runs vLLM with `VLLM_SERVER_DEV_MODE=1`, because `/sleep` and
`/wake_up` exist only in dev mode. Dev mode also adds administrative routes such as
`/collective_rpc`, `/server_info`, the `/reset_*` routes, and weight updates. vLLM warns against
exposing them, and Modal proxy auth only checks that a caller holds a workspace proxy token.

vLLM loads this ASGI middleware with `--middleware vllm_route_guard.RouteGuard`; it runs before
vLLM's routes. Requests to PUBLIC_ROUTES pass through. Every other request gets a 404 unless it
carries the token that the Modal container generated at startup in INTERNAL_HEADER. Only
the container's own process knows that token, so sleep and wake stay usable from inside it. The
client address cannot tell internal callers apart, because Modal's proxy may also connect
over loopback.

This module uses only the standard library and passes requests through unchanged, so streaming
responses and client disconnects (which cancel generation) behave as before.
"""

import hmac
import json
import os

TOKEN_ENV = "TUTOR_VLLM_INTERNAL_TOKEN"
INTERNAL_HEADER = "X-Tutor-Internal-Token"

# What the tutor backend and the deployment checks need from outside the container.
PUBLIC_ROUTES = frozenset(
    {
        ("POST", "/v1/chat/completions"),
        ("GET", "/v1/models"),
        ("GET", "/health"),
    }
)

_HEADER_KEY = INTERNAL_HEADER.lower().encode()
TRAINED_MODEL = "socratic-tutor"
MAX_BODY_BYTES = 32 * 1024 * 1024
_NOT_FOUND = json.dumps({"error": "Not Found"}).encode()


class RouteGuard:
    """Pure ASGI middleware: allow PUBLIC_ROUTES, or any route with the internal token."""

    def __init__(self, app, token: str | None = None) -> None:
        self.app = app
        token = os.environ.get(TOKEN_ENV) if token is None else token
        if not token:
            # Fail closed: without a token the server would have no internal-only access path.
            raise RuntimeError(
                f"{TOKEN_ENV} must be set to start vLLM with RouteGuard."
            )
        self._token = token.encode()

    def _is_internal(self, scope) -> bool:
        return any(
            name == _HEADER_KEY and hmac.compare_digest(value, self._token)
            for name, value in scope.get("headers", ())
        )

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            # Lifespan events carry no request.
            await self.app(scope, receive, send)
            return
        # Same path handling as vLLM's own API-key middleware.
        path = scope["path"].removeprefix(scope.get("root_path", ""))
        if self._is_internal(scope):
            await self.app(scope, receive, send)
            return
        if (scope.get("method"), path) == ("POST", "/v1/chat/completions"):
            chunks = []
            size = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                size += len(chunk)
                if size > MAX_BODY_BYTES:
                    await self._error(send, 413, "Request too large")
                    return
                chunks.append(chunk)
                if not message.get("more_body", False):
                    break
            body = b"".join(chunks)
            try:

                def unique(pairs):
                    result = {}
                    for key, value in pairs:
                        if key in result:
                            raise ValueError("duplicate key")
                        result[key] = value
                    return result

                parsed = json.loads(body, object_pairs_hook=unique)
                if not isinstance(parsed, dict) or parsed.get("model") != TRAINED_MODEL:
                    raise ValueError("invalid model")
            except (ValueError, UnicodeDecodeError, RecursionError):
                await self._error(send, 400, "A trained model is required")
                return
            pending = True

            async def replay():
                nonlocal pending
                if pending:
                    pending = False
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay, send)
            return
        if (scope.get("method"), path) == ("GET", "/v1/models"):
            start = None
            chunks = []

            async def filter_models(message):
                nonlocal start
                if message["type"] == "http.response.start":
                    start = message
                    return
                if message["type"] != "http.response.body":
                    await send(message)
                    return
                chunks.append(message.get("body", b""))
                if message.get("more_body", False):
                    return
                try:
                    payload = json.loads(b"".join(chunks))
                    payload["data"] = [
                        item
                        for item in payload["data"]
                        if item.get("id") == TRAINED_MODEL
                    ]
                    body = json.dumps(payload).encode()
                except (ValueError, TypeError, KeyError, AttributeError):
                    await self._error(send, 502, "Invalid model list")
                    return
                headers = [
                    (key, value)
                    for key, value in start.get("headers", [])
                    if key.lower() != b"content-length"
                ]
                headers.append((b"content-length", str(len(body)).encode()))
                await send({**start, "headers": headers})
                await send({"type": "http.response.body", "body": body})

            await self.app(scope, receive, filter_models)
            return
        if (scope.get("method"), path) in PUBLIC_ROUTES:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            # Closing before accepting rejects the handshake.
            await send({"type": "websocket.close", "code": 1008})
            return
        await send(
            {
                "type": "http.response.start",
                "status": 404,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(_NOT_FOUND)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": _NOT_FOUND})

    async def _error(self, send, status, detail):
        body = json.dumps({"error": detail}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
