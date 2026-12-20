"""Texts the volleyball engine shows the user, in the language of who asks.

The web interface has its own translations (frontend/src/i18n). What only the server can say (why a request
was refused, what a step of the analysis is doing) is written here, in both languages, under a key:
`tr("no_match", match="x")`. The interface sends its language with every request (`Accept-Language`); a job
remembers the language of the request that started it and gives it to the commands it runs (NITOMATCH_LANG).

A text that goes in the results (an advice, the title of a highlight) is not said in one language: the results
are read by people of both, so it is written in both (`both`), and the interface shows its own.
"""

from __future__ import annotations

import contextvars
import os

LANGS = ("en", "fr")
ENV = "NITOMATCH_LANG"  # given to the commands a job runs: what they print is in that language too
_lang: contextvars.ContextVar[str] = contextvars.ContextVar(
    "nitomatch_volleyball_lang", default=os.environ.get(ENV) if os.environ.get(ENV) in LANGS else "en"
)

# key -> the text in each language; `{name}` is filled with what `tr` is given
TEXTS: dict[str, dict[str, str]] = {
    # ---- matches
    "no_match": {"en": "no such match: {match}", "fr": "match introuvable : {match}"},
    "name_needed": {"en": "give the match a name", "fr": "donne un nom au match"},
    "bad_date": {"en": "the date is not a date", "fr": "la date n'est pas une date"},
    "bad_level": {
        "en": "unknown level: {level} (beginner, club, competitive or pro)",
        "fr": "niveau inconnu : {level} (beginner, club, competitive ou pro)",
    },
    "bad_court": {
        "en": "the court is indoor or beach, its net men, women, mixed or a height in metres (1.5 to 3)",
        "fr": "le terrain est indoor ou beach, son filet men, women, mixed ou une hauteur en mètres (1,5 à 3)",
    },
    "bad_colour": {
        "en": "a colour is written #rrggbb: {colour}",
        "fr": "une couleur s'écrit #rrggbb : {colour}",
    },
    "bad_player": {"en": "not a player of this match: {player}", "fr": "pas un joueur de ce match : {player}"},
    "team_a": {"en": "Team A", "fr": "Équipe A"},
    "team_b": {"en": "Team B", "fr": "Équipe B"},
    "stop_first": {"en": "stop its analysis first", "fr": "arrête d'abord son analyse"},
    "match_exists": {"en": "a match {match} already exists", "fr": "un match {match} existe déjà"},
    # ---- videos
    "not_a_video": {
        "en": "not a video NitoMatch may use: {path}",
        "fr": "pas une vidéo utilisable par NitoMatch : {path}",
    },
    "video_gone": {
        "en": "the video of this match is not here any more: {path}",
        "fr": "la vidéo de ce match n'est plus là : {path}",
    },
    "send_a_video": {"en": "send a video file (mp4, mov, avi, mkv)", "fr": "envoie une vidéo (mp4, mov, avi, mkv)"},
    "no_room": {
        "en": "not enough room on the data disk: {size} GB to copy, {room} GB free. If the video is on another "
        "disk, give its folder to NitoMatch (NITOMATCH_VIDEOS): it is then offered without being copied.",
        "fr": "pas assez de place sur le disque des données : {size} Go à copier, {room} Go disponibles. Si la "
        "vidéo est sur un autre disque, donne son dossier à NitoMatch (NITOMATCH_VIDEOS) : elle est alors "
        "proposée sans être copiée.",
    },
    "upload_stopped": {
        "en": "the upload stopped before the end: nothing was kept",
        "fr": "envoi interrompu avant la fin : rien n'a été gardé",
    },
    "no_picture": {"en": "this picture cannot be read", "fr": "image illisible"},
    # ---- analysis
    "already_running": {
        "en": "something is already being computed: wait for it to end, or stop it",
        "fr": "un calcul tourne déjà : attends qu'il finisse ou arrête-le",
    },
    "other_sport_running": {
        "en": "an analysis of another sport is running: wait for it to end, or stop it",
        "fr": "une analyse d'un autre sport tourne : attends qu'elle finisse ou arrête-la",
    },
    "no_job": {"en": "no such job", "fr": "calcul introuvable"},
    "step_detect": {"en": "Reading the players and the ball", "fr": "Lecture des joueurs et du ballon"},
    "step_build": {
        "en": "Rallies, statistics, advice and highlights",
        "fr": "Échanges, statistiques, conseils et temps forts",
    },
    "step_render": {"en": "Making the video", "fr": "Fabrication de la vidéo"},
    "court_not_marked": {
        "en": "the court is not marked yet: mark it (Court tab) to get the results",
        "fr": "le terrain n'est pas encore repéré : repère-le (onglet Terrain) pour avoir les résultats",
    },
    "stopped": {"en": "!! stopped", "fr": "!! arrêtée"},
    "step_failed": {"en": "{step}: failed (see the log)", "fr": "{step} : échec (voir le journal)"},
    "after_run": {"en": "(after the run: {error})", "fr": "(fin de calcul : {error})"},
    "not_analysed": {"en": "this match is not analysed yet", "fr": "ce match n'est pas encore analysé"},
    "no_file": {"en": "no such file", "fr": "fichier introuvable"},
    "engine_missing": {
        "en": "the volleyball engine is not installed on this computer",
        "fr": "le moteur volley n'est pas installé sur cet ordinateur",
    },
    "no_numbers": {
        "en": "no shirt number to read (no reader, or already read)",
        "fr": "aucun numéro de maillot à lire (pas de lecteur, ou déjà lus)",
    },
    "step_numbers": {"en": "Shirt numbers", "fr": "Numéros de maillot"},
    "step_va": {"en": "Ball and players (vA)", "fr": "Ballon et joueurs (vA)"},
    "bad_engine": {
        "en": "unknown analysis version: {engine} (vA or vB)",
        "fr": "version d'analyse inconnue : {engine} (vA ou vB)",
    },
    "bad_template": {
        "en": "a HUD is saved under a name of 1 to 40 characters",
        "fr": "un HUD s'enregistre sous un nom de 1 à 40 caractères",
    },
    "bad_lineup": {
        "en": "a line-up is a frame and its people: boxes of four numbers, each player once, A1 to B19",
        "fr": "une composition, c'est une image et ses personnes : des cadres de quatre nombres, chaque joueur une fois, de A1 à B19",
    },
    "lineup_too_many": {
        "en": "at most {n} players of a team on one picture",
        "fr": "au plus {n} joueurs d'une équipe sur une image",
    },
    "bad_review": {
        "en": "the corrections are sent as one list, under `corrections`",
        "fr": "les corrections sont envoyées en une liste, sous `corrections`",
    },
    # ---- the court, marked on a view
    "no_view": {"en": "no such view: {view}", "fr": "vue introuvable : {view}"},
    "bad_clicks": {
        "en": "the marks are sent as points (a name and its [x, y]) and lines (a name and its list of [x, y])",
        "fr": "les repères sont envoyés en points (un nom et son [x, y]) et en lignes (un nom et sa liste de [x, y])",
    },
    # ---- what the interface draws, the videos made
    "window_too_long": {
        "en": "at most {seconds} s of video at once",
        "fr": "au plus {seconds} s de vidéo à la fois",
    },
    "no_rally": {"en": "no such rally: {rally}", "fr": "échange introuvable : {rally}"},
    "bad_option": {"en": "not an option of a video: {option}", "fr": "pas une option de vidéo : {option}"},
    "no_render": {"en": "no such video: {name}", "fr": "vidéo introuvable : {name}"},
    "render_running": {
        "en": "this video is being made: stop it first",
        "fr": "cette vidéo est en cours : arrête-la d'abord",
    },
    # ---- from one computer to another
    "not_a_bundle": {
        "en": "not a bundle NitoMatch may use: {path}",
        "fr": "pas un fichier de match utilisable : {path}",
    },
    "bundle_video_missing": {
        "en": "the video of this match ({name}) is not on this computer: add it first",
        "fr": "la vidéo de ce match ({name}) n'est pas sur ce PC : ajoute-la d'abord",
    },
    "bundle_empty": {
        "en": "this bundle does not hold a volleyball match",
        "fr": "ce fichier ne contient pas de match de volley",
    },
    "view_unknown": {"en": "this view of the video does not exist", "fr": "cette vue de la vidéo n'existe pas"},
    "rally_unknown": {"en": "this rally does not exist", "fr": "cet échange n'existe pas"},
    "marks_few": {
        "en": "{count} marks on the floor: at least four are needed, not in a row",
        "fr": "{count} repères au sol : il en faut au moins quatre, non alignés",
    },
    "marks_bad": {
        "en": "these marks give no camera: check that each one is on the right place of the court",
        "fr": "ces repères ne donnent aucune caméra : vérifiez que chacun est au bon endroit du terrain",
    },
    "log_players": {"en": "Finding the players of each team", "fr": "Recherche des joueurs de chaque équipe"},
    "log_ball": {"en": "Following the ball", "fr": "Suivi du ballon"},
    "log_rallies": {"en": "Reading the rallies", "fr": "Lecture des échanges"},
    "log_results": {"en": "Counting the score and the statistics", "fr": "Calcul du score et des statistiques"},
    "ffmpeg_missing": {"en": "ffmpeg is needed to write a video", "fr": "ffmpeg est nécessaire pour écrire une vidéo"},
    "nothing_to_show": {
        "en": "there is nothing to put in this video yet",
        "fr": "il n'y a encore rien à mettre dans cette vidéo",
    },
}


def parse(header: str | None) -> str:
    """The language of an `Accept-Language` header ("fr-FR,fr;q=0.9,en;q=0.8"): its first choice when NitoMatch
    speaks it, English otherwise."""
    first = (header or "").split(",")[0].split(";")[0].strip().lower()
    return first[:2] if first[:2] in LANGS else "en"


def set_lang(lang: str | None) -> None:
    _lang.set(lang if lang in LANGS else "en")


def lang() -> str:
    return _lang.get()


def text(key: str, language: str, **values) -> str:
    """The text of `key` in one language (English when it is not written in it; the key itself when unknown)."""
    entry = TEXTS.get(key) or {}
    found = entry.get(language) or entry.get("en")
    if found is None:
        return key
    try:
        return found.format(**values) if values else found
    except (KeyError, IndexError):
        return found


def tr(key: str, **values) -> str:
    """The text of `key` in the language of the current request (or job)."""
    return text(key, _lang.get(), **values)


def both(key: str, **values) -> dict[str, str]:
    """The text of `key` in every language ({"en": ..., "fr": ...}): what goes in the results."""
    return {language: text(key, language, **values) for language in LANGS}
