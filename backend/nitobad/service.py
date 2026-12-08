"""The app run as a service of another server (NITOMATCH_SERVICE_TOKEN).

A server that keeps its own accounts and videos can use this app for what it computes: the
court, the players found on a frame, the HUD... It then speaks to it alone, with the shared
token, and lends it its videos through links instead of uploading them (jobs.new_remote_job).
Without the token, the app is the usual local one and none of this applies."""

from __future__ import annotations

import hmac

from .config import env_raw


def token() -> str | None:
    return env_raw("SERVICE_TOKEN")


def allowed(authorization: str | None, expected: str | None) -> bool:
    """Whether a request may use the API: always for the local app, only with the token for a
    service."""
    if not expected:
        return True
    return hmac.compare_digest((authorization or "").encode(), f"Bearer {expected}".encode())


def link_ok(url: str) -> bool:
    """A video lent by the server: a web link, never a file of this machine."""
    return url.startswith(("https://", "http://")) and not any(c in url for c in "\r\n ")
