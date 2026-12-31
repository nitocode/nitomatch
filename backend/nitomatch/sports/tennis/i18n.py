"""Texts the tennis engine shows, in both languages: the HUD's words and the reasons a request is refused.

The web interface has its own translations (frontend/src/i18n); results (match.json) carry both languages where
they hold words (the advice)."""

from __future__ import annotations

LANGS = ("en", "fr")

TEXTS: dict[str, dict[str, str]] = {
    "serve": {"en": "Serve", "fr": "Service"},
    "return": {"en": "Return", "fr": "Retour"},
    "forehand": {"en": "Forehand", "fr": "Coup droit"},
    "backhand": {"en": "Backhand", "fr": "Revers"},
    "groundstroke": {"en": "Groundstroke", "fr": "Coup de fond"},
    "volley": {"en": "Volley", "fr": "Volée"},
    "double_glass": {"en": "Double glass", "fr": "Double vitre"},
    "glass": {"en": "Off glass", "fr": "Sortie de vitre"},
    "vibora": {"en": "Víbora", "fr": "Víbora"},
    "bajada": {"en": "Bajada", "fr": "Bajada"},
    "bandeja": {"en": "Bandeja", "fr": "Bandeja"},
    "smash": {"en": "Smash", "fr": "Smash"},
    "lob": {"en": "Lob", "fr": "Lob"},
    "drop": {"en": "Drop shot", "fr": "Amorti"},
    "in": {"en": "IN", "fr": "BONNE"},
    "out": {"en": "OUT", "fr": "FAUTE"},
    "net": {"en": "NET", "fr": "FILET"},
    "fault": {"en": "Fault", "fr": "Faute"},
    "double_fault": {"en": "Double fault", "fr": "Double faute"},
    "ace": {"en": "Ace", "fr": "Ace"},
    "landings": {"en": "Landings", "fr": "Rebonds"},
    "how_winner": {"en": "Winner", "fr": "Coup gagnant"},
    "how_ace": {"en": "Ace", "fr": "Ace"},
    "how_double_fault": {"en": "Double fault", "fr": "Double faute"},
    "how_error": {"en": "Error", "fr": "Faute"},
    "how_net": {"en": "In the net", "fr": "Filet"},
    "how_out": {"en": "Out", "fr": "Dehors"},
    "no_job": {"en": "no such analysis: {job}", "fr": "analyse introuvable : {job}"},
    "not_done": {"en": "the analysis is not finished", "fr": "l'analyse n'est pas terminée"},
    "busy": {"en": "this analysis is already queued", "fr": "cette analyse est déjà en attente"},
    "not_video": {"en": "this file is not a video that can be read", "fr": "ce fichier n'est pas une vidéo lisible"},
}


def tr(key: str, lang: str = "en", **fill) -> str:
    text = TEXTS.get(key, {}).get(lang if lang in LANGS else "en", key)
    return text.format(**fill) if fill else text
