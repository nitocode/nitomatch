"""The app run as a service of another server (NITOMATCH_SERVICE_TOKEN).

A server that keeps its own accounts and videos can use this app for what it computes: the
court, the players found on a frame, the HUD... It then speaks to it alone, with the shared
token, and lends it its videos through links instead of uploading them (jobs.new_remote_job).
Without the token, the app is the usual local one and none of this applies."""

from __future__ import annotations

import hmac
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Callable

from .config import env_raw

# what an analysis made, lent to be read again (the 3D replay): at most this big per file
MAX_LENT_BYTES = 1 << 30
# lent files not used for this long are deleted (the server lends them again when needed)
KEEP_LENT_S = 3 * 24 * 3600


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


def fetch_lent(
    links: dict[str, str],
    folder: Path,
    opener: Callable = urllib.request.urlopen,
    limit: int = MAX_LENT_BYTES,
) -> None:
    """Copy into `folder` the files an analysis made that the server lends by links
    ({name: link}), those not there yet. Each is written whole or not at all."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in links.items():
        path = folder / Path(name).name
        if path.is_file():
            continue
        part = path.with_name(path.name + ".part")
        size = 0
        try:
            with opener(url, timeout=120) as response, open(part, "wb") as out:  # noqa: S310 (link_ok)
                while chunk := response.read(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError(f"{name} is larger than {limit} bytes")
                    out.write(chunk)
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    folder.touch()  # used now: kept a little longer


def prune_lent(root: Path, keep_s: float = KEEP_LENT_S, now: float | None = None) -> None:
    """Delete the lent files not used for `keep_s` seconds."""
    if not root.is_dir():
        return
    limit = (time.time() if now is None else now) - keep_s
    for folder in root.iterdir():
        if folder.is_dir() and folder.stat().st_mtime < limit:
            shutil.rmtree(folder, ignore_errors=True)
