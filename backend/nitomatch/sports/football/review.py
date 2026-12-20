"""What the web interface shows and asks: pictures of each player to name them, questions where the analysis hesitates,
and the numbers behind the charts. Names and answers become lines of each camera's names.yaml, so `identify` keeps
them every time it runs again (see naming.py).
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .i18n import tr
from .naming import load_names_file, placeholder, save_names_file

MIN_DOUBT_S = 2.0  # cameras placing a player apart for less than that: not worth a question
TOGETHER_S = 2.0  # two players found seen at once by one camera for this long are two people (`together`)
SKIPPED = "skipped.json"  # in the run folder: the questions the owner passed, never asked again
COMPUTED = "names.computed"  # in the run folder: the names and answers the results were computed with
COMPOSITION_FILE = "composition.json"  # in the run folder: teams, players and colours given (written by serve)


def run_dir_of(config, root: Path | None = None) -> Path:
    """The results folder of a match: `match.runs` in the match file, else <root>/runs/<folder of the match file>
    (root: the football data folder, matches/<match>/match.yaml being inside it)."""
    if config.runs:
        return Path(config.runs)
    root = root or Path(config.path).resolve().parents[2]
    return root / "runs" / Path(config.path).parent.name


def fused_players(run_dir: Path) -> list[dict]:
    """The players of the match (players.json written by `fuse`), [] before."""
    path = run_dir / "players.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("players", [])


def boxes(run_dir: Path, camera: str) -> dict[int, np.ndarray]:
    """Person boxes per track of a camera: rows (frame, time, x1, y1, x2, y2)."""
    from .teams import load_people

    return load_people(run_dir / camera / "tracks.csv")[0]


def picks(player: dict, rows: dict[str, dict[int, np.ndarray]], limit: int = 4) -> list[dict]:
    """A few views of a player found for their card (`limit` at most), taken where they spend their time: each view
    goes to the piece of track with the most frames per view it already has, so a long piece gets several and a short
    one none (a short piece is the one that is most often someone else: shown on the card, it made a player look like
    three people). A view is the tallest box of one stretch of its piece, the two ends of the piece left out (where
    a track goes from one person to another). The biggest first. rows = camera -> boxes()."""
    pieces = []  # (camera, track, rows of the piece: frame, time, x1, y1, x2, y2)
    for camera, found in player.get("pieces", {}).items():
        for track, first, last in found:
            r = rows.get(camera, {}).get(track)
            inside = r[(r[:, 0] >= first) & (r[:, 0] <= last)] if r is not None else []
            if len(inside):
                pieces.append((camera, int(track), inside))
    pieces.sort(key=lambda piece: -len(piece[2]))
    share = [0] * len(pieces)
    for _ in range(max(int(limit), 0) if pieces else 0):
        most = max(range(len(pieces)), key=lambda i: len(pieces[i][2]) / (share[i] + 1))
        share[most] += 1
    out = []
    for (camera, track, inside), views in zip(pieces, share, strict=True):
        if not views:
            continue
        ends = len(inside) // 10
        middle = inside[ends : len(inside) - ends] if len(inside) - 2 * ends >= views else inside
        for stretch in np.array_split(middle, min(views, len(middle))):
            best = max(stretch, key=lambda row: row[5] - row[3])
            out.append(
                {
                    "camera": camera,
                    "track": track,
                    "frame": int(best[0]),
                    "time": round(float(best[1]), 2),
                    "height": float(best[5] - best[3]),
                }
            )
    return sorted(out, key=lambda p: -p["height"])


def anchor(track: int, first: int, last: int, rows: dict[int, np.ndarray], several: bool) -> str:
    """How names.yaml points at a piece: the track number, with the time of the piece when the track has several."""
    if not several:
        return str(track)
    r = rows.get(track)
    inside = r[(r[:, 0] >= first) & (r[:, 0] <= last)] if r is not None else []
    at = float(np.median(inside[:, 1])) if len(inside) else 0.0
    return f"{track}@{at:.1f}"


def piece_views(player: dict, rows: dict[str, dict[int, np.ndarray]], limit: int = 24) -> list[dict]:
    """One view per piece of track of a player found, for his longest pieces (`limit` at most), in time order: the
    tallest box of the piece, and how long the piece lasts. What the owner says of a view is said of its piece.
    rows = camera -> boxes()."""
    out = []
    for camera, pieces in player.get("pieces", {}).items():
        for track, first, last in pieces:
            r = rows.get(camera, {}).get(track)
            inside = r[(r[:, 0] >= first) & (r[:, 0] <= last)] if r is not None else []
            if not len(inside):
                continue
            best = max(inside, key=lambda row: row[5] - row[3])
            out.append(
                {
                    "camera": camera,
                    "track": int(track),
                    "frame": int(best[0]),
                    "time": round(float(best[1]), 2),
                    "seconds": round(float(inside[-1, 1] - inside[0, 1]), 1),
                }
            )
    longest = sorted(out, key=lambda v: -v["seconds"])[:limit]
    return sorted(longest, key=lambda v: v["time"])


def together(players: list[dict], rows: dict[str, dict[int, np.ndarray]]) -> dict[str, dict[str, float]]:
    """Players found seen at the same time by one camera: id -> {other id: seconds}, for TOGETHER_S or more. One
    person is in one place: two players found seen together that long are two people (giving them one first name
    would be a mistake)."""
    out = defaultdict(dict)
    for camera in {c for p in players for c in p.get("pieces", {})}:
        step = next(
            (
                float(r[-1, 1] - r[0, 1]) / float(r[-1, 0] - r[0, 0])
                for r in rows.get(camera, {}).values()
                if len(r) > 1 and r[-1, 0] > r[0, 0]
            ),
            0.04,
        )  # seconds per frame
        spans = {p["id"]: sorted((int(a), int(b)) for _, a, b in p.get("pieces", {}).get(camera, [])) for p in players}
        ids = [pid for pid, found in spans.items() if found]
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                frames, j = 0, 0
                for first, last in spans[a]:
                    while j < len(spans[b]) and spans[b][j][1] < first:
                        j += 1
                    k = j
                    while k < len(spans[b]) and spans[b][k][0] <= last:
                        frames += max(0, min(last, spans[b][k][1]) - max(first, spans[b][k][0]) + 1)
                        k += 1
                seconds = round(frames * step, 1)
                if seconds >= TOGETHER_S and seconds > out[a].get(b, 0):
                    out[a][b] = out[b][a] = seconds
    return dict(out)


def apply_names(run_dir: Path, config, names: dict[str, str]) -> list[str]:
    """Names fused players (id -> first name; "" removes it, "@none": not a player, "@spare": a player too many,
    his pieces to deal again). The whole player found, as shown, is kept under that name (cards.json: see
    cards.py); and in every camera's names.yaml his three longest pieces are tied to it (the examples of his team's
    colours, the pieces fusion and the questions leave alone); corrections already there are kept. Returns the
    cameras written."""
    from . import cards
    from .naming import TAG, parse_anchor

    players = {p["id"]: p for p in fused_players(run_dir)}
    shown = cards.names_of(list(players.values()), cards.read(run_dir))  # names saved, not computed yet
    current = {pid: shown.get(pid) or p.get("name") for pid, p in players.items()}
    names = {pid: str(name or "").strip() for pid, name in names.items() if pid in players}
    after = {**current, **names}
    unnamed = placeholder([t.id for t in config.teams])
    written = []
    for camera in config.cameras:
        path = run_dir / camera.id / "names.yaml"
        entries = {k: v for k, v in load_names_file(path).items() if not unnamed.match(k)}
        rows = boxes(run_dir, camera.id) if (run_dir / camera.id / "tracks.csv").exists() else {}
        count = defaultdict(int)
        for p in players.values():
            for track, *_ in p.get("pieces", {}).get(camera.id, []):
                count[track] += 1

        def of_player(player: dict, value: str) -> bool:
            """Does this line of names.yaml point at a piece of this player found?"""
            try:
                track, at = parse_anchor(value.lstrip("!"))
            except ValueError:
                return False
            for t, first, last in player.get("pieces", {}).get(camera.id, []):
                if t != track:
                    continue
                r = rows.get(t)
                inside = r[(r[:, 0] >= first) & (r[:, 0] <= last), 1] if r is not None else []
                if at is None or (len(inside) and inside[0] - 1.0 <= at <= inside[-1] + 1.0):
                    return True
            return False

        for pid, name in names.items():
            player = players[pid]
            old = current.get(pid)
            if old and old != name and old in entries:
                # renamed: what was said of him under the old name goes to the new one (all of it when nobody
                # else carries the old name: two players found given one name each keep their own lines)
                alone = not any(q != pid and who == old for q, who in after.items())
                moved = [v for v in entries[old] if alone or of_player(player, v)]
                entries[old] = [v for v in entries[old] if v not in moved]
                if name and name != cards.SPARE:
                    entries.setdefault(name, []).extend(
                        v for v in moved if not (name.startswith(TAG) and v.startswith("!"))
                    )
            if not name or name == cards.SPARE:
                continue
            pieces = sorted(player.get("pieces", {}).get(camera.id, []), key=lambda p: p[1] - p[2])[:3]
            mine = entries.setdefault(name, [])
            for track, first, last in pieces:
                a = anchor(track, first, last, rows, count[track] > 1)
                if a not in mine and f"!{a}" not in mine:
                    mine.append(a)
        save_names_file(path, {k: list(dict.fromkeys(v)) for k, v in entries.items() if v}, camera.id)
        written.append(camera.id)
    cards.save(run_dir, config, names)
    return written


def questions(run_dir: Path, config, limit: int = 10) -> list[dict]:
    """Where the analysis hesitates about a named player, the most useful first: pieces of track that `fuse` gave
    them because a nearer camera said so, and moments (MIN_DOUBT_S or more) when two cameras place them more than
    2.5 m apart (one of them has someone else). Each question asks: is this piece (camera, track, around this time)
    really that player? Pieces already named or refused in names.yaml, and questions passed, are not asked again."""
    from .fuse import CONFLICT_M, RATE, load_view, sample
    from .pitch import Calibration

    players = [p for p in fused_players(run_dir) if p.get("name")]
    if not players:
        return []
    document = json.loads((run_dir / "players.json").read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in players}
    asked, out = set(), []
    skipped = set(read_skipped(run_dir))

    said = {}  # camera -> tracks the owner already named or refused in names.yaml: no question about them
    for camera in config.cameras:
        values = [v.lstrip("!") for vs in load_names_file(run_dir / camera.id / "names.yaml").values() for v in vs]
        said[camera.id] = {int(float(v.split("@")[0])) for v in values if v}

    def ask(player, camera, piece, why, weight, rows):
        key = (camera, tuple(piece))
        if key in asked or piece[0] in said.get(camera, set()) or question_id(camera, piece) in skipped:
            return
        asked.add(key)
        track, first, last = piece
        r = rows.get(track)
        inside = r[(r[:, 0] >= first) & (r[:, 0] <= last)] if r is not None else []
        if not len(inside):
            return
        mid = inside[len(inside) // 2]
        out.append(
            {
                "id": question_id(camera, piece),
                "player": player["id"],
                "name": player["name"],
                "camera": camera,
                "track": int(track),
                "first": int(first),
                "last": int(last),
                "frame": int(mid[0]),
                "time": round(float(mid[1]), 1),
                "why": why,
                "weight": float(weight),
            }
        )

    rows = {c.id: boxes(run_dir, c.id) for c in config.cameras if (run_dir / c.id / "tracks.csv").exists()}
    for camera, track, first, last, _from, to in document.get("moved", []):
        if to in by_id and camera in rows:
            ask(
                by_id[to],
                camera,
                (track, first, last),
                tr("another camera saw him at this spot", "une autre caméra l'a vu à cet endroit"),
                50.0,
                rows[camera],
            )
    views = []
    for camera in config.cameras:
        calib = Calibration.load(camera.calibration or Path(config.path).parent / "calib" / f"{camera.id}.json")
        if (run_dir / camera.id / "players.json").exists():
            views.append(load_view(camera.id, run_dir / camera.id, calib, camera.offset_s or 0.0))
    if len(views) >= 2:
        from .fuse import grid

        times = grid(views, (config.known.start, config.known.end))  # no question on what is not counted
        by_camera = {v.camera: v for v in views}
        for p in players:
            cams = [c for c in p.get("pieces", {}) if c in by_camera and p["pieces"][c]]
            for i, a in enumerate(cams):
                for b in cams[i + 1 :]:
                    pa = sample(by_camera[a].path(p["pieces"][a]), times)
                    pb = sample(by_camera[b].path(p["pieces"][b]), times)
                    apart = np.linalg.norm(pa - pb, axis=1) > CONFLICT_M  # NaN compares False
                    edges = np.diff(np.r_[0, apart.astype(int), 0])
                    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                        if e - s < MIN_DOUBT_S * RATE:
                            continue
                        k = (s + e) // 2
                        da = np.linalg.norm(pa[k] - by_camera[a].position)
                        db = np.linalg.norm(pb[k] - by_camera[b].position)
                        far = a if da > db else b
                        offset = next(c.offset_s or 0.0 for c in config.cameras if c.id == far)
                        t = times[k] - offset  # video time in the far camera
                        piece = next((q for q in p["pieces"][far] if _covers(rows.get(far, {}), q, t)), None)
                        if piece:
                            lasted = round((e - s) / RATE)
                            ask(
                                p,
                                far,
                                piece,
                                tr(
                                    f"the two cameras do not put him at the same spot for {lasted} s",
                                    f"les deux caméras ne le placent pas au même endroit pendant {lasted} s",
                                ),
                                (e - s) / RATE,
                                rows[far],
                            )
    return sorted(out, key=lambda q: -q["weight"])[:limit]


def question_id(camera: str, piece) -> str:
    return f"{camera}:{int(piece[0])}:{int(piece[1])}"


def read_skipped(run_dir: Path) -> list[str]:
    path = run_dir / SKIPPED
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    except json.JSONDecodeError:
        return []


def skip_question(run_dir: Path, question: str, back: bool = False) -> None:
    """The owner passed this question: it is not asked again (the analysis keeps its own guess). back: asked again."""
    found = read_skipped(run_dir)
    wanted = [q for q in found if q != question] if back else found + [q for q in [question] if q not in found]
    if wanted != found:
        (run_dir / SKIPPED).write_text(json.dumps(wanted), encoding="utf-8")


def names_fingerprint(run_dir: Path) -> str:
    """What all the cameras' names.yaml say, and the composition of the match (teams, players, colours given), in
    one short text (it changes when a name, an answer or the composition does)."""
    from . import cards

    digest = hashlib.sha1()
    for path in sorted(run_dir.glob("*/names.yaml")):
        digest.update(path.parent.name.encode() + b"\0" + path.read_bytes())
    said = cards.said(run_dir)  # a name saved changes names.yaml nearly always; a name taken away, not always
    if said:
        digest.update(b"cards\0" + str(said).encode())
    if (run_dir / COMPOSITION_FILE).exists():
        digest.update(b"composition\0" + (run_dir / COMPOSITION_FILE).read_bytes())
    return digest.hexdigest()


def mark_computed(run_dir: Path, fingerprint: str) -> None:
    """The results were computed with these names and answers (written when a calculation ends well)."""
    (run_dir / COMPUTED).write_text(fingerprint, encoding="utf-8")


def pending(run_dir: Path) -> bool:
    """Names or answers saved since the results were last computed (match.json)."""
    results = run_dir / "match.json"
    if not results.exists():
        return False
    if (run_dir / COMPUTED).exists():
        return (run_dir / COMPUTED).read_text(encoding="utf-8").strip() != names_fingerprint(run_dir)
    done = results.stat().st_mtime  # results computed outside the interface: by the dates
    return any(p.stat().st_mtime > done for p in [*run_dir.glob("*/names.yaml"), *run_dir.glob(COMPOSITION_FILE)])


def _covers(rows: dict[int, np.ndarray], piece, t: float) -> bool:
    track, first, last = piece
    r = rows.get(track)
    if r is None:
        return False
    inside = r[(r[:, 0] >= first) & (r[:, 0] <= last)]
    return len(inside) > 0 and inside[0, 1] - 0.5 <= t <= inside[-1, 1] + 0.5


def answer_lines(run_dir: Path, question: dict, choice: str) -> list[tuple[str, str]]:
    """The (name, value) lines of names.yaml an answer stands for: "yes" (it is that player), "no" (it is not), or
    another first name (it is that one)."""
    rows = boxes(run_dir, question["camera"])
    # always with the time: a later run may cut that track in several pieces
    a = anchor(question["track"], question["first"], question["last"], rows, several=True)
    if choice == "yes":
        return [(question["name"], a)]
    if choice == "no":
        return [(question["name"], f"!{a}")]
    return [(question["name"], f"!{a}"), (choice, a)] if choice else []


def apply_answer(run_dir: Path, config, question: dict, choice: str) -> None:
    """One answer in the camera's names.yaml (see answer_lines)."""
    path = run_dir / question["camera"] / "names.yaml"
    entries = load_names_file(path)
    for name, value in answer_lines(run_dir, question, choice):
        entries.setdefault(name, []).append(value)
    save_names_file(path, {k: list(dict.fromkeys(v)) for k, v in entries.items()}, question["camera"])


def undo_answer(run_dir: Path, config, question: dict, choice: str) -> None:
    """Takes an answer back: its lines leave names.yaml."""
    path = run_dir / question["camera"] / "names.yaml"
    entries = load_names_file(path)
    for name, value in answer_lines(run_dir, question, choice):
        if value in entries.get(name, []):
            entries[name].remove(value)
    save_names_file(path, {k: v for k, v in entries.items() if v}, question["camera"])


def timeline(run_dir: Path, bucket_s: float = 30.0) -> dict:
    """For the charts: per player, the distance in each `bucket_s` stretch of the match and the time spent in each
    speed zone (walk < 7, jog 7-15, run 15-18, sprint > 18 km/h), from positions.csv."""
    from .fuse import read_positions
    from .stats import DEFINITIONS, MAX_SPEED, SEEN_GAP_S, _samples, smooth

    path = run_dir / "positions.csv"
    if not path.exists():
        return {}
    zones = [("walk", 0, 7), ("jog", 7, 15), ("run", 15, 18), ("sprint", 18, 99)]
    out = {"bucket_s": bucket_s, "zones": [z[0] for z in zones], "players": {}}
    found = read_positions(path)
    end = max((p["rows"][-1, 0] for p in found.values() if len(p["rows"])), default=0.0)
    whole = int(np.floor(end / bucket_s + 0.5))  # a last stretch shorter than half a bucket is left out
    for pid, p in found.items():
        rows = p["rows"]
        if len(rows) < 3:
            continue
        t = rows[:, 0]
        xy = smooth(rows[:, 1:3], _samples(t, DEFINITIONS["position_smoothing_s"]))
        dt = np.diff(t)
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        ok = (dt > 0) & (dt <= SEEN_GAP_S)
        speed = np.where(ok, step / np.where(dt > 0, dt, 1), 0) * 3.6
        ok &= speed <= MAX_SPEED * 3.6
        buckets = np.floor(t[1:] / bucket_s).astype(int)
        keep = ok & (buckets < whole)
        distance = np.bincount(buckets[keep], weights=step[keep], minlength=whole)[:whole]
        out["players"][pid] = {
            "distance_by_bucket": [round(float(v), 1) for v in distance],
            "zones_s": [round(float(dt[ok & (speed >= lo) & (speed < hi)].sum()), 1) for _, lo, hi in zones],
        }
    return out
