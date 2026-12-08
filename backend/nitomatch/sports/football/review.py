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


def picks(player: dict, rows: dict[str, dict[int, np.ndarray]], per_camera: int = 3) -> list[dict]:
    """A few views of a player for their picture: the tallest box in each of a few stretches of their pieces, in
    every camera, the camera that sees them biggest first. rows = camera -> boxes()."""
    out = []
    for camera, pieces in player.get("pieces", {}).items():
        chosen = []  # rows (track, frame, time, x1, y1, x2, y2)
        for track, first, last in pieces:
            r = rows.get(camera, {}).get(track)
            if r is not None:
                inside = r[(r[:, 0] >= first) & (r[:, 0] <= last)]
                chosen += [np.r_[track, row] for row in inside]
        if not chosen:
            continue
        chosen.sort(key=lambda row: row[1])
        for stretch in np.array_split(np.array(chosen), min(per_camera, len(chosen))):
            best = max(stretch, key=lambda row: row[6] - row[4])
            out.append(
                {
                    "camera": camera,
                    "track": int(best[0]),
                    "frame": int(best[1]),
                    "time": round(float(best[2]), 2),
                    "height": float(best[6] - best[4]),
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


def apply_names(run_dir: Path, config, names: dict[str, str]) -> list[str]:
    """Names fused players (id -> first name, "" to remove it) in every camera's names.yaml: the player's three
    longest pieces in that camera are tied to the name; corrections already there are kept. Returns the cameras
    written."""
    players = {p["id"]: p for p in fused_players(run_dir)}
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
        for pid, name in names.items():
            player = players.get(pid)
            if player is None:
                continue
            old = player.get("name")
            if old and old != name and old in entries:  # renamed: the old name's anchors go to the new one
                moved = entries.pop(old)
                if name:
                    entries.setdefault(name, []).extend(moved)
            if not name:
                continue
            pieces = sorted(player.get("pieces", {}).get(camera.id, []), key=lambda p: p[1] - p[2])[:3]
            mine = entries.setdefault(name, [])
            for track, first, last in pieces:
                a = anchor(track, first, last, rows, count[track] > 1)
                if a not in mine and f"!{a}" not in mine:
                    mine.append(a)
        save_names_file(path, {k: list(dict.fromkeys(v)) for k, v in entries.items()}, camera.id)
        written.append(camera.id)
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
    digest = hashlib.sha1()
    for path in sorted(run_dir.glob("*/names.yaml")):
        digest.update(path.parent.name.encode() + b"\0" + path.read_bytes())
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
