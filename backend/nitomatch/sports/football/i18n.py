"""Texts the football engine shows the user, in the language of who asks.

The web interface has its own translations (frontend/src/i18n). What only the server can
say (why a request was refused, what a step found, advice on a video) is written here in
both languages, next to the code that says it: `tr("English", "Français")`. The interface
sends its language with every request (`Accept-Language`); a job remembers the language of
the request that started it and gives it to the commands it runs (NITOMATCH_LANG).
"""

from __future__ import annotations

import contextvars
import os

LANGS = ("en", "fr")
ENV = "NITOMATCH_LANG"  # given to the commands a job runs: what they write (names.yaml) is in that language too
_lang: contextvars.ContextVar[str] = contextvars.ContextVar(
    "nitomatch_lang", default=os.environ.get(ENV) if os.environ.get(ENV) in LANGS else "en"
)


def parse(header: str | None) -> str:
    """The language of an `Accept-Language` header ("fr-FR,fr;q=0.9,en;q=0.8"): its first
    choice when NitoMatch speaks it, English otherwise."""
    first = (header or "").split(",")[0].split(";")[0].strip().lower()
    return first[:2] if first[:2] in LANGS else "en"


def set_lang(lang: str | None) -> None:
    _lang.set(lang if lang in LANGS else "en")


def lang() -> str:
    return _lang.get()


def video_lang(value) -> str | None:
    """The language asked for the texts drawn on a video ("en" / "fr"), None when not given or not spoken:
    a video is often made for other people than who makes it, so it has its own language, the interface's
    being only its default."""
    return value if value in LANGS else None


def tr(en, fr):
    """`en` or `fr` (two texts, or two lists of lines), for the language of the current request (or job)."""
    return fr if _lang.get() == "fr" else en
