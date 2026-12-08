"""Naming the players once per match (step `name`), and correcting a mistake in a few seconds.

`football name` writes, next to players.json:
- players.jpg: one row of pictures per player found by `identify` (A1, A2...), to recognise who is who;
- names.yaml: one line per player, `A1: [304, 1111]`, the numbers being tracks of that player. Replace A1 by the
  first name; to fix a mistake seen in the preview video ("track 1083 is Léo"), add 1083 to Léo's list
  (1083@84 = the piece of track 1083 seen at 84 s). Then run `football identify` again: the named tracks are kept
  together, two names are never joined, and the names reach players.json and match.json.
- with --preview, players.mp4: the video with each player's name (or id) and track number on their box.

A name is tied to tracks, not to A1 / A2: those ids can change when `identify` runs again, the tracks do not.

Two kinds of lines say less than a name, for when the owner does not know who it is (written by the "on the video"
screen of the interface): `"@A": [1083@84]` = someone of team A; `"@none": [77@12]` = not a player (referee, public,
someone of the next pitch).
"""

from .i18n import tr
import re
from collections import Counter
from pathlib import Path

import numpy as np

TAG = "@"  # names.yaml keys starting with it are not names: "@A" (team A), "@none"
NOT_A_PLAYER = "@none"


def placeholder(team_ids) -> re.Pattern:
    """Ids `identify` gives before naming: A1, B3, A-goalkeeper1, B-yellow1, other-blue1..."""
    teams = "|".join(re.escape(t) for t in team_ids) or "A|B"
    return re.compile(rf"^({teams}|other)(-[a-z]+\d*)?\d+$")


def parse_anchor(value) -> tuple[int, float | None]:
    """304 -> (304, None); "304@84" -> (304, 84.0): the piece of track 304 seen at 84 s."""
    text = str(value).strip()
    if "@" in text:
        track, at = text.split("@", 1)
        return int(track), float(at)
    return int(float(text)), None


def read_names(path: Path, team_ids=("A", "B"), refused: bool = False) -> dict[str, list[tuple[int, float | None]]]:
    """names.yaml -> {name: [(track, time or None)]}. Lines still named A1, B2... (not named yet) are skipped.
    A value starting with "!" says the opposite ("!1083@84": that piece is NOT this player): read with
    refused=True (and left out otherwise)."""
    out = {}
    for name, values in load_names_file(path).items():
        if placeholder(team_ids).match(name) or name.startswith(TAG):
            continue
        chosen = [v[1:] if refused else v for v in values if v.startswith("!") == refused]
        anchors = [parse_anchor(v) for v in chosen if v.strip()]
        if anchors or not refused:
            out[name] = anchors
    return out


def read_tags(path: Path) -> dict[str, list[tuple[int, float | None]]]:
    """The lines that say less than a name: {"A": [(track, time)], "none": [...]} ("@A", "@none" in names.yaml)."""
    out = {}
    for key, values in load_names_file(path).items():
        if key.startswith(TAG) and len(key) > 1:
            anchors = [parse_anchor(v) for v in values if v.strip() and not v.startswith("!")]
            if anchors:
                out[key[1:]] = anchors
    return out


def load_names_file(path: Path) -> dict[str, list[str]]:
    """names.yaml as written: {name or id: ["304", "1083@84", "!77"...]} in file order; {} when missing."""
    import yaml

    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = {}
    for name, values in data.items():
        values = values if isinstance(values, list) else [values]
        out[str(name).strip()] = [str(v).strip() for v in values if v is not None and str(v).strip()]
    return out


def save_names_file(path: Path, entries: dict[str, list[str]], camera: str, notes: dict[str, str] | None = None):
    """Writes names.yaml back (the explanations on top, one line per name), e.g. after naming in the web interface."""
    import json

    lines = tr(
        [
            f'# First names of the players seen by camera {camera}: "name: [tracks of this player]".',
            '# 1083@84 = the piece of track 1083 seen at 84 s; "!1083@84" (with the quotes) = this piece is NOT this',
            '# player. "@A" = somebody of team A (name unknown); "@none" = not a player (referee, public, next pitch).',
            "# Written by the step `name` or the web interface; can be edited by hand, then run `identify` again.",
        ],
        [
            f"# Prénoms des joueurs vus par la caméra {camera} : « prénom: [traces de ce joueur] ».",
            '# 1083@84 = le morceau de la trace 1083 vu à 84 s ; "!1083@84" (avec les guillemets) = ce morceau n\'est',
            '# PAS ce joueur. "@A" = quelqu\'un de l\'équipe A (prénom inconnu) ; "@none" = pas un joueur (arbitre,',
            "# public, terrain voisin).",
            "# Écrit par l'étape `name` ou l'interface web ; modifiable à la main, puis relancer `identify`.",
        ],
    )
    for name, values in entries.items():
        if not values:
            continue
        note = (notes or {}).get(name)
        lines.append(
            f"{json.dumps(name, ensure_ascii=False)}: [{', '.join(json.dumps(v) for v in values)}]"
            + (f"   # {note}" if note else "")
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def template(players: list[dict], camera: str, roster: list[str], fps: float = 25.0) -> str:
    """names.yaml to fill in: one line per player found, with their longest tracks."""
    lines = tr(
        [
            f"# Name the players seen by camera {camera} (once per match).",
            "# 1. Look at players.jpg: a row of thumbnails per player found (A1, A2...).",
            '# 2. Replace each identifier by the first name: "A1: [304, 1111]" becomes "Leo: [304, 1111]".',
            "# 3. Run `identify` again, then `stats`: the names are in match.json.",
            '# The numbers are tracks of this player. A mistake seen in the preview video ("track 1083 is Leo"):',
            "# add 1083 to Leo's list (1083@84 = the piece seen at 84 s), then run `identify` again.",
            "# A player found who is not one (referee, duplicate): leave the identifier as it is.",
        ],
        [
            f"# Nommer les joueurs vus par la caméra {camera} (une fois par match).",
            "# 1. Regarde players.jpg : une ligne de vignettes par joueur trouvé (A1, A2...).",
            "# 2. Remplace chaque identifiant par le prénom : « A1: [304, 1111] » devient « Léo: [304, 1111] ».",
            "# 3. Relance `identify`, puis `stats` : les prénoms arrivent dans match.json.",
            "# Les nombres sont des traces de ce joueur. Une erreur vue dans la vidéo d'aperçu (« la trace 1083,",
            "# c'est Léo ») : ajoute 1083 dans la liste de Léo (1083@84 = le morceau vu à 84 s), puis relance identify.",
            "# Un joueur trouvé qui n'en est pas un (arbitre, doublon) : laisse son identifiant tel quel.",
        ],
    )
    if roster:
        lines.append(tr("# Players of the match file: ", "# Joueurs de la fiche : ") + ", ".join(roster))
    pieces_of_track = Counter(tid for p in players for tid, *_ in p["pieces"])
    for p in players:
        longest = sorted(p["pieces"], key=lambda piece: piece[1] - piece[2])[:3]  # longest first
        # a track cut in several pieces (it jumped from one player to another): say which piece, by its time
        tracks = [
            f"{tid}@{(first + last) / 2 / fps:.0f}" if pieces_of_track[tid] > 1 else str(tid)
            for tid, first, last in longest
        ]
        key = p.get("name") or p["id"]
        lines.append(
            f"{key}: [{', '.join(tracks)}]   # {p.get('team') or '-'}, {tr('seen', 'vu')} {p['seen_s']:.0f} s"
            + (f", {p['height_m']:.2f} m" if p.get("height_m") else "")
        )
    return "\n".join(lines) + "\n"


def sheet(video: Path, tracks_csv: Path, players: list[dict], per_player: int = 10):
    """players.jpg: one row per player, pictures spread over the time they were seen (largest boxes first in each
    stretch), with the id, name, team and how long they were seen."""
    import cv2

    from .teams import load_people

    rows, _ = load_people(tracks_csv)
    picks = {}  # frame -> [(row index, column, box)]
    for r, p in enumerate(players):
        boxes = []
        for tid, first, last in p["pieces"]:
            part = rows.get(tid)
            if part is not None:
                boxes += [row for row in part if first <= row[0] <= last]
        if not boxes:
            continue
        boxes.sort(key=lambda row: row[0])
        for c, chunk in enumerate(np.array_split(np.array(boxes), min(per_player, len(boxes)))):
            best = max(chunk, key=lambda row: row[5] - row[3])  # tallest box of the stretch
            picks.setdefault(int(best[0]), []).append((r, c, best[2:6]))
    tile_w, tile_h, label_w = 40, 80, 170
    image = np.full((len(players) * (tile_h + 6) + 6, label_w + per_player * (tile_w + 4), 3), 30, np.uint8)
    for r, p in enumerate(players):
        y = 6 + r * (tile_h + 6)
        text = [p.get("name") or p["id"], f"{p.get('team') or '-'}  {p['seen_s']:.0f} s"]
        for i, t in enumerate(text):
            cv2.putText(image, t, (6, y + 28 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    capture = cv2.VideoCapture(str(video))
    last, frame_no = max(picks, default=-1), -1
    while frame_no < last:
        frame_no += 1
        if frame_no not in picks:
            if not capture.grab():
                break
            continue
        ok, frame = capture.read()
        if not ok:
            break
        for r, c, box in picks[frame_no]:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            crop = frame[max(y1, 0) : y2, max(x1, 0) : x2]
            if crop.size:
                y, x = 6 + r * (tile_h + 6), label_w + c * (tile_w + 4)
                image[y : y + tile_h, x : x + tile_w] = cv2.resize(crop, (tile_w, tile_h))
    capture.release()
    return image


def labeller(players: list[dict]):
    """(track id, frame) -> the player's name or id, and the track number, for the preview video."""
    spans = {}
    for p in players:
        for tid, first, last in p["pieces"]:
            spans.setdefault(tid, []).append((first, last, p.get("name") or p["id"]))

    def label(track_id: int, frame: int) -> str:
        who = next((n for a, b, n in spans.get(track_id, []) if a <= frame <= b), "?")
        return f"{who} {track_id}"

    return label
