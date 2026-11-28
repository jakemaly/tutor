import re
import secrets
from hashlib import sha256

from fastapi import Request, Response

COOKIE = "tutor_guest"


def guest_owner(request: Request, response: Response) -> str:
    token = request.cookies.get(COOKIE, "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        token = secrets.token_urlsafe(32)
        response.set_cookie(
            COOKIE,
            token,
            max_age=365 * 24 * 60 * 60,
            httponly=True,
            secure=request.url.scheme == "https",
            samesite="lax",
        )
    # The database and Blob paths need a stable owner key, not the browser's bearer token.
    return sha256(token.encode()).hexdigest()
