"""Same-browser guest identity: signed, expiring credentials that keep the original owner key."""

import hmac
import re
import secrets
import time
from base64 import urlsafe_b64encode
from dataclasses import dataclass
from hashlib import sha256
from typing import Annotated

import psycopg
from fastapi import Depends, HTTPException, Request, Response

from app.admission import AdmissionUnavailable, UnavailableAdmissions

COOKIE = "tutor_guest"
# The browser keeps the cookie longer than the credential is valid, so /api/session can renew an
# expired credential for the same owner instead of starting an empty guest.
COOKIE_MAX_AGE_S = 365 * 24 * 60 * 60
VERSION = "v1"
_TOKEN = r"[A-Za-z0-9_-]{43}"
LEGACY_PATTERN = re.compile(r"[A-Za-z0-9_-]{42}[AEIMQUYcgkosw048]")
SIGNED_PATTERN = re.compile(rf"{VERSION}\.({_TOKEN})\.(\d{{1,12}})\.([A-Za-z0-9_-]{{43}})")

SESSION_REQUIRED_MESSAGE = (
    "Your guest session is missing or has expired. Reload the page or press Retry."
)
LEGACY_EXPIRED_MESSAGE = (
    "This legacy guest session can no longer be recovered. Reload to use a recovered session."
)
SESSION_UNAVAILABLE_MESSAGE = "Chat is temporarily unavailable. Try again shortly."


@dataclass(frozen=True)
class Credential:
    token: str
    # None for a legacy bare token issued before credentials were signed.
    expires_at: int | None
    signed: bool

    @property
    def owner(self) -> str:
        # The database and Blob paths need a stable owner key, not the browser's bearer token.
        # Signing wraps the same token, so existing guests keep their saved chats and files.
        return sha256(self.token.encode()).hexdigest()


class GuestSessions:
    """Issue and verify guest credentials: `v1.<token>.<expires>.<HMAC signature>`."""

    def __init__(self, secret: bytes | None, ttl_s: int):
        self.secret = secret
        self.ttl_s = ttl_s

    @property
    def available(self) -> bool:
        return self.secret is not None

    def _signature(self, token: str, expires_at: int) -> str:
        assert self.secret is not None
        digest = hmac.new(self.secret, f"{VERSION}.{token}.{expires_at}".encode(), sha256).digest()
        return urlsafe_b64encode(digest).decode("ascii").rstrip("=")

    def issue(self, token: str, now: float | None = None) -> str:
        if self.secret is None:
            raise AdmissionUnavailable
        expires_at = int(now if now is not None else time.time()) + self.ttl_s
        return f"{VERSION}.{token}.{expires_at}.{self._signature(token, expires_at)}"

    def read(self, value: str) -> Credential | None:
        """Parse a cookie value; `signed` is True only when this server's signature matches."""
        if LEGACY_PATTERN.fullmatch(value):
            return Credential(token=value, expires_at=None, signed=False)
        match = SIGNED_PATTERN.fullmatch(value)
        if match is None:
            return None
        token, expires_at, signature = match.group(1), int(match.group(2)), match.group(3)
        signed = self.secret is not None and hmac.compare_digest(
            signature, self._signature(token, expires_at)
        )
        return Credential(token=token, expires_at=expires_at, signed=signed)

    def is_current(self, credential: Credential | None, now: float | None = None) -> bool:
        """A verified credential: signed by this server and not yet expired."""
        if credential is None or not credential.signed or credential.expires_at is None:
            return False
        return credential.expires_at > (now if now is not None else time.time())

    def needs_refresh(self, credential: Credential, now: float | None = None) -> bool:
        if not self.available:
            return False
        if not self.is_current(credential, now):
            return True
        remaining = credential.expires_at - (now if now is not None else time.time())
        return remaining < self.ttl_s / 2


def _sessions(request: Request) -> GuestSessions:
    return request.app.state.guests


def _set_cookie(request: Request, response: Response, value: str) -> None:
    response.set_cookie(
        COOKIE,
        value,
        max_age=COOKIE_MAX_AGE_S,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="lax",
    )


def guest_owner(request: Request, response: Response) -> str:
    guests = _sessions(request)
    if not guests.available or isinstance(request.app.state.admissions, UnavailableAdmissions):
        raise HTTPException(status_code=503, detail=SESSION_UNAVAILABLE_MESSAGE)
    credential = guests.read(request.cookies.get(COOKIE, ""))
    legacy = credential if credential is not None and credential.expires_at is None else None
    if credential is None or not credential.signed:
        credential = Credential(token=secrets.token_urlsafe(32), expires_at=None, signed=False)
    if guests.needs_refresh(credential):
        try:
            allowed = request.app.state.admissions.mint_session()
        except AdmissionUnavailable:
            raise HTTPException(status_code=503, detail=SESSION_UNAVAILABLE_MESSAGE) from None
        if not allowed:
            raise HTTPException(
                status_code=429, detail="Guest session limit reached. Try again later."
            )
        if legacy is not None:
            try:
                claim = request.app.state.threads.claim_legacy(legacy.owner)
                if claim == "expired":
                    raise HTTPException(status_code=401, detail=LEGACY_EXPIRED_MESSAGE)
                if claim == "claimed":
                    credential = legacy
            except psycopg.Error:
                raise HTTPException(status_code=503, detail=SESSION_UNAVAILABLE_MESSAGE) from None
        _set_cookie(request, response, guests.issue(credential.token))
    return credential.owner


def verified_guest_owner(request: Request) -> str:
    """Chat: require a current credential from /api/session; never mint one here."""
    guests = _sessions(request)
    if not guests.available:
        raise HTTPException(status_code=503, detail=SESSION_UNAVAILABLE_MESSAGE)
    credential = guests.read(request.cookies.get(COOKIE, ""))
    if not guests.is_current(credential):
        raise HTTPException(status_code=401, detail=SESSION_REQUIRED_MESSAGE)
    return credential.owner


VerifiedOwner = Annotated[str, Depends(verified_guest_owner)]
