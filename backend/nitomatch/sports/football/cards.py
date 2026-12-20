"""The players as the owner saw them when naming them (cards.json, in the run folder).

Naming a player found says "this card is Léo": every piece of track the card shows, in every camera. names.yaml
only ties three pieces per camera to a name, and the identities are made again afterwards: what was left was dealt
again by its look, so the cards came back otherwise (other pictures, other numbers), and a team with fewer names
than the match file announces players got a new player made of what was left, to name again. Saving never ended.

cards.json keeps what was validated:

- `cards`: a first name with the pieces of track of the players found that carry it, in each camera. Two players
  found given one name are one card: the owner said they are one person. Two names are not a person's: "@none"
  (the card is not a player: a referee, a spectator) and "@spare" (the card is one too many: a mix of players
  already named, to deal again among them);
- `blank`: per team, how many players found were left without a name;
- `squad`: per team, how many players the match file announced then;
- `tracks`: per camera, the size of tracks.csv: cards made on other tracks say nothing of these (`read`);
- `said`: how many times the owner saved names (what the results were computed with: review.names_fingerprint).

`identify` reads it (`held`): the pieces of a card stay that player's, unless names.yaml says otherwise of one of
them (a picture named or refused: the owner pointing at a piece comes first). And a team gets the players the
owner named plus as many others as he left blank (`others`), not as many as the match file announces: the place
freed by two cards joined, or by a card that was not a player, is not filled again.

Written when names are saved (`save`) and again when a calculation ends well (`refresh`): what the owner sees then
is what stays.
"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .naming import NOT_A_PLAYER, TAG

FILE = "cards.json"
SPARE = TAG + "spare"  # the name of a card that is one player too many: its pieces are dealt again
HELD_SHARE = 0.5  # a piece is a card's when the card covers this share of its frames (`teams` cuts the tracks
#                   again at each run: a piece is not always the very one the card was made of)
NO_TEAM = ""  # the key of the players found in no team, in `blank`


@dataclass
class Held:
    """What cards.json says of the pieces of one camera."""

    names: dict[str, list] = field(default_factory=dict)  # first name -> the pieces of its card
    none: list = field(default_factory=list)  # the pieces of the cards said not to be a player
    teams: dict[str, str] = field(default_factory=dict)  # first name -> the team its card was in
    blank: dict[str, int] = field(default_factory=dict)  # team -> players found left without a name
    squad: dict[str, int] = field(default_factory=dict)  # team -> players the match file announced then


def read(run_dir: Path) -> dict | None:
    """cards.json, or None: the owner never named a player found, the file cannot be read, or it was made on other
    tracks (a video detected again: its track numbers are not the same, the cards say nothing of them)."""
    run_dir = Path(run_dir)
    path = run_dir / FILE
    if not path.exists():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(document, dict) or not isinstance(document.get("cards"), list):
        return None
    for camera, size in (document.get("tracks") or {}).items():
        tracks = run_dir / camera / "tracks.csv"
        if not tracks.exists() or tracks.stat().st_size != size:
            return None
    return document


def spans(document: dict | None, camera: str, players_only: bool = False) -> dict[int, list[tuple[int, int, str]]]:
    """track -> [(first frame, last frame, the name of the card)] in one camera. `players_only`: without the cards
    that are not a player's ("@none", "@spare")."""
    out = defaultdict(list)
    for card in (document or {}).get("cards", []):
        if players_only and card["name"].startswith(TAG):
            continue
        for track, first, last in card.get("pieces", {}).get(camera, []):
            out[int(track)].append((int(first), int(last), card["name"]))
    return dict(out)


def owner(found: dict, track: int, first: int, last: int) -> tuple[str | None, int]:
    """The card that covers most of these frames of a track (`found` = spans), and how many of them."""
    share = Counter()
    for a, b, name in found.get(int(track), []):
        both = min(b, last) - max(a, first) + 1
        if both > 0:
            share[name] += both
    return share.most_common(1)[0] if share else (None, 0)


def held(pieces: list, document: dict | None, camera: str) -> Held | None:
    """What the cards say of these pieces (identify.Piece) of `camera`; None without cards."""
    if document is None:
        return None
    found = spans(document, camera)
    out = Held(
        teams={c["name"]: c["team"] for c in document["cards"] if c.get("team") and not c["name"].startswith(TAG)},
        blank={str(k): int(v) for k, v in document.get("blank", {}).items()},
        squad={str(k): int(v) for k, v in document.get("squad", {}).items()},
    )
    for piece in pieces:
        name, frames = owner(found, piece.track_id, piece.first_frame, piece.last_frame)
        if name is None or frames < HELD_SHARE * (piece.last_frame - piece.first_frame + 1):
            continue
        if name == NOT_A_PLAYER:
            out.none.append(piece)
        elif not name.startswith(TAG):  # "@spare": nothing is said of its pieces, they are dealt again
            out.names.setdefault(name, []).append(piece)
    return out


def names_of(players: list[dict], document: dict | None) -> dict[str, str]:
    """Players found (players.json of the match) -> the name of the card each one is ("@none": not a player,
    "@spare": one too many), for those most of whose frames a card covers. A name saved and not computed yet is in
    the cards only."""
    if document is None:
        return {}
    out, found = {}, {}
    for player in players:
        share, total = Counter(), 0
        for camera, pieces in player.get("pieces", {}).items():
            if camera not in found:
                found[camera] = spans(document, camera)
            for track, first, last in pieces:
                total += int(last) - int(first) + 1
                name, frames = owner(found[camera], track, int(first), int(last))
                if name is not None:
                    share[name] += frames
        if share and share.most_common(1)[0][1] >= HELD_SHARE * total:
            out[player["id"]] = share.most_common(1)[0][0]
    return out


def others(held_: Held, config, team: str) -> int | None:
    """How many players a team may have besides the ones the owner named: those he left without a name, and the
    ones the match file announces since (a player added to the composition). None: the cards know nothing of this
    team (the match file had no such team then), as many as the match file says."""
    if team == NO_TEAM:
        return held_.blank.get(NO_TEAM, 0)
    if team not in held_.squad:
        return None
    from .identify import squad

    return held_.blank.get(team, 0) + max(0, squad(config, team) - held_.squad[team])


def save(run_dir: Path, config, names: dict[str, str] | None = None, computed: bool = False) -> dict:
    """Writes cards.json from the players found as they are now. `names` = player id -> the first name the owner
    just gave ("" takes it away, "@none": not a player, "@spare": one too many). The other players keep the name of
    their card (one saved and not computed yet), else the one the analysis gave them. `computed`: a calculation
    just ended, the names of the analysis are the ones that hold. The cards said not to be a player are kept
    through the calculations: their pieces are no player's any more, nothing else would remember it."""
    from .identify import squad
    from .review import fused_players

    run_dir = Path(run_dir)
    names = {k: str(v or "").strip() for k, v in (names or {}).items()}
    players = fused_players(run_dir)
    before = read(run_dir)
    known = {} if computed else names_of(players, before)
    cards, blank = {}, Counter()
    weight = defaultdict(Counter)  # first name -> team -> frames of the players found given that name

    def card(name: str, team: str | None, frames: int = 0) -> dict:
        """The card of a first name. Two players found of two teams given one name: the team of the one seen
        most (the other is usually a few pieces the camera saw in the wrong colour)."""
        found = cards.setdefault(name, {"name": name, "team": team, "pieces": {}})
        if team:
            weight[name][team] += frames
            found["team"] = weight[name].most_common(1)[0][0]
        return found

    def add(mine: dict, camera: str, pieces: list) -> None:
        have = {tuple(p) for p in mine["pieces"].get(camera, [])}
        for piece in pieces:
            piece = [int(v) for v in piece]
            if tuple(piece) not in have:
                have.add(tuple(piece))
                mine["pieces"].setdefault(camera, []).append(piece)

    for old in (before or {}).get("cards", []):
        if old["name"] == NOT_A_PLAYER:
            for camera, pieces in old.get("pieces", {}).items():
                add(card(NOT_A_PLAYER, None), camera, pieces)
    back = []  # players found said not to be a player, named after all: their pieces are a player's again
    for player in players:
        pid = player["id"]
        name = names[pid] if pid in names else known.get(pid) or player.get("name") or ""
        if pid in names and name != NOT_A_PLAYER and known.get(pid) == NOT_A_PLAYER:
            back.append(player)
        if not name:
            blank[player.get("team") or NO_TEAM] += 1
            continue
        seen = sum(int(b) - int(a) + 1 for pieces in player.get("pieces", {}).values() for _, a, b in pieces)
        mine = card(name, None if name.startswith(TAG) else player.get("team"), seen)
        for camera, pieces in player.get("pieces", {}).items():
            add(mine, camera, pieces)
    if back and NOT_A_PLAYER in cards:
        gone = {
            (camera, tuple(int(v) for v in piece))
            for player in back
            for camera, pieces in player.get("pieces", {}).items()
            for piece in pieces
        }
        for camera, pieces in cards[NOT_A_PLAYER]["pieces"].items():
            pieces[:] = [p for p in pieces if (camera, tuple(p)) not in gone]
    document = {
        "format": "nitofoot.cards",
        "version": 1,
        "said": said(run_dir) + (1 if names else 0),
        "cards": [c for c in cards.values() if any(c["pieces"].values())],
        "blank": dict(blank),
        "squad": {t.id: squad(config, t.id) for t in config.teams},
        "tracks": {
            c.id: (run_dir / c.id / "tracks.csv").stat().st_size
            for c in config.cameras
            if (run_dir / c.id / "tracks.csv").exists()
        },
    }
    (run_dir / FILE).write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return document


def refresh(run_dir: Path, config) -> None:
    """A calculation ended well: the cards become the players as they are now (only once the owner named some)."""
    if read(run_dir) is not None:
        save(run_dir, config, computed=True)


def said(run_dir: Path) -> int:
    """How many times the owner saved names of players found (0: never). Read from the file as it is, cards of
    other tracks too: the count only says whether something was saved since the results were computed."""
    try:
        return int(json.loads((Path(run_dir) / FILE).read_text(encoding="utf-8")).get("said", 0))
    except (OSError, ValueError, AttributeError, TypeError):
        return 0
