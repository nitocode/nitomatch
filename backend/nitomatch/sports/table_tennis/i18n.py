"""Texts the table tennis engine shows, in both languages: the words drawn on the video.

The web interface has its own translations (frontend/src/i18n); results (match.json) carry both languages where
they hold words (the advice)."""

from __future__ import annotations

LANGS = ("en", "fr")

TEXTS: dict[str, dict[str, str]] = {
    "serve": {"en": "Serve", "fr": "Service"},
    "push": {"en": "Push", "fr": "Poussette"},
    "flick": {"en": "Flick", "fr": "Flip"},
    "topspin": {"en": "Topspin", "fr": "Topspin"},
    "drive": {"en": "Drive", "fr": "Attaque"},
    "block": {"en": "Block", "fr": "Bloc"},
    "smash": {"en": "Smash", "fr": "Smash"},
    "chop": {"en": "Chop", "fr": "Défense coupée"},
    "lob": {"en": "Lob", "fr": "Balle de défense"},
    "stroke": {"en": "Stroke", "fr": "Coup"},
    "forehand": {"en": "Forehand", "fr": "Coup droit"},
    "backhand": {"en": "Backhand", "fr": "Revers"},
    "spin_topspin": {"en": "topspin", "fr": "lifté"},
    "spin_backspin": {"en": "backspin", "fr": "coupé"},
    "net": {"en": "In the net", "fr": "Filet"},
    "out": {"en": "Off the table", "fr": "Dehors"},
    "missed": {"en": "Not returned", "fr": "Non remise"},
    "winner": {"en": "Winner", "fr": "Coup gagnant"},
    "serve_fault": {"en": "Serve fault", "fr": "Service raté"},
    "point": {"en": "Point {name}", "fr": "Point {name}"},
    "strokes": {"en": "{n} strokes", "fr": "{n} coups"},
    "one_stroke": {"en": "1 stroke", "fr": "1 coup"},
    "rally": {"en": "Rally", "fr": "Échange"},
    "shots": {"en": "Strokes", "fr": "Coups"},
    "time": {"en": "Time", "fr": "Durée"},
    "top_speed": {"en": "Fastest", "fr": "Vitesse max"},
    "landings": {"en": "Landings", "fr": "Rebonds"},
}


def tr(key: str, lang: str = "en", **fill) -> str:
    text = TEXTS.get(key, {}).get(lang if lang in LANGS else "en", key)
    return text.format(**fill) if fill else text
