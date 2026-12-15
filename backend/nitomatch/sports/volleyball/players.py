"""Who plays: the people of every frame placed on the floor, followed, and the players told from everyone else.

A hall is full of people who do not play: referees on their stand and at the post, line judges at the corners,
coaches along the sideline, substitutes, the public a metre behind the end line of a school gym. The detector
sees them all. A player is someone who is followed *on the court*: their feet inside the lines for a good
share of the time they are seen. Everyone else is left out, whatever their size in the picture; a server, who
starts behind the end line, is a player because the same person then walks onto the court (and rallies.py
looks for whoever hits the first ball even among the people left out).

The steps, all on arrays (no video):

    place     every person's feet, head and posture on their view's reference picture (motion.views), then
              their feet on the court plan through the view's camera (calibration)
    follow    the same person from one frame to the next, on the reference picture: tracks
    settle    each track's path on the floor: smoothed, and held still while the person is in the air (seen
              from above, someone who jumps seems to slide away from the camera)
    choose    the tracks that are players, their side of the net, hence their team
    name      one identity per player (A1..A8, B1..B8), kept across the breaks of the tracks: a track that
              ends and one that starts nearby soon after are the same person; the libero's shirt tells them
              from the others

Identities hold as long as the players are followed; after a cut of the video (a highlights reel) they are
given again by where each one stands, which is a guess: the interface lets the owner name the players.

The line-up (optional): on a picture of the match, the owner confirms who the players are, each one's team
and identity, and who is not a player. Then (`name_lineup`) whoever was said not to play never does; each
player confirmed keeps their identity, and the other pieces of track go to the identity of their team that
was off the picture then and that they continue best (nearest in time and place, before or after them, the
longest pieces first); a team takes a new identity (a libero, a substitute) only up to IDS, and past it a
piece that fits no player of the team is nobody's: a referee or a coach who walks onto the court stays out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import motion
from . import numbers as shirts
from .calibration import Calibration

ANKLES, HIPS, SHOULDERS, WRISTS = (15, 16), (11, 12), (5, 6), (9, 10)
POINT_OK = 0.35  # a point of the posture is trusted from this score
GAP_ROWS = 20  # a track waits this many frames read for its person to be found again (0.7 s)
REACH = 0.45  # ...within this many body heights of where they were, plus MORE per frame waited
MORE = 0.10
MIN_ROWS = 10  # a track shorter than this is noise
COURT_MARGIN_M = 0.4  # feet this far outside a line still count as on the court (the plan is not exact)
ON_COURT = 0.35  # a player has their feet on the court this share of the time they are seen...
ON_COURT_S = 1.5  # ...or this long in a row
DEEP_M, DEEP = 0.7, 0.1  # ...and this far inside the lines for this share of it
PLAY_SIDE_M, PLAY_END_M = 3.0, 9.0  # how far off the court a player is still followed (a dig, a serve)
SMOOTH_S = 0.25  # the path on the floor is smoothed over this
JUMP_MIN_M, JUMP_MAX_M = 0.15, 1.3  # a rise of the body between these is a jump
JUMP_MAX_S = 1.2
JUMP_PEAK_M = 0.25  # the top of a jump that counts (a step lifts a foot less than this)
SPEED_MAX_MS = 9.5  # faster than this is a fault of the tracking, not a player
SPRINT_KMH, SPRINT_MIN_S = 15.0, 0.5
IDS = 8  # identities per team: six on court, the libero, one to spare
CROWDED = 0.5  # a track that spends this share of its time as one too many on its half is not a player
LINK_MS = 6.0  # a track that starts may be the person of a track that ended this fast away, at most
LIBERO_GAP = 70.0  # a shirt this far (BGR distance) from the team's colour is another colour: the libero
PICK_IOU = 0.3  # a box of the line-up is the detection of its frame that overlaps it most, this much at least
JOIN_COST = 1.0  # a piece of track continues a player of the line-up below this cost (as in `name`)
FULL_COST = 3.0  # ...or, the team's identities all given, below this one; above it, it is nobody


@dataclass
class People:
    """Every person seen, one entry per detection (in the order of detections.npz)."""

    row: np.ndarray  # index of its frame among the frames read
    view: np.ndarray
    box: np.ndarray  # on the video
    points: np.ndarray  # (N, 17, 3) posture on the view's reference picture: x, y, score
    feet: np.ndarray  # on the reference picture
    head: np.ndarray
    height: np.ndarray  # pixels of the reference picture, feet to head
    floor: np.ndarray  # metres on the court plan (NaN on a view that is not calibrated)
    shirt: np.ndarray
    track: np.ndarray = field(default=None)  # -1: followed by no track
    path: np.ndarray = field(default=None)  # the settled place on the floor
    jump: np.ndarray = field(default=None)  # metres off the floor (0 on the ground)
    player: np.ndarray = field(default=None)  # index of the identity (see Roster), -1: not a player
    team: np.ndarray = field(default=None)  # 0: A, 1: B, -1


@dataclass
class Roster:
    ids: list[str]  # "A1", "B3"...
    team: list[int]
    libero: list[bool]
    colour: list[tuple]  # BGR, the median of the shirt
    team_colour: list[tuple | None]  # per team
    number: list[int | None] = field(default_factory=list)  # the shirt number read or said, per identity


def _warp_points(warp: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Each detection's points (N, K, 2) through its own homography (N, 3, 3)."""
    ones = np.ones(points.shape[:2] + (1,))
    moved = np.einsum("nij,nkj->nki", warp, np.concatenate([points, ones], axis=2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return moved[:, :, :2] / moved[:, :, 2:3]


def place(found: dict, calibration: Calibration) -> People:
    frames = found["frame"]
    view, warp, _ = motion.views(found)
    row = np.searchsorted(frames, found["p_frame"]).astype(np.int32)
    box, points = found["p_box"].astype(float), found["p_points"].astype(float)
    ankles = points[:, ANKLES, :]
    seen = (ankles[:, :, 2] > POINT_OK).all(axis=1)
    low = np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]]
    # the lower ankle: the foot on the ground when the other one is lifted
    lower = ankles[np.arange(len(box)), np.argmax(ankles[:, :, 1], axis=1), :2]
    both = ankles[:, :, :2].mean(axis=1)
    feet = np.where(seen[:, None], np.c_[both[:, 0], (both[:, 1] + lower[:, 1]) / 2], low)
    head = np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 1]]
    person_view = view[row]
    own = np.where(person_view[:, None, None] >= 0, warp[row], np.eye(3))
    moved = _warp_points(own, np.concatenate([points[:, :, :2], feet[:, None], head[:, None]], axis=1))
    posture = np.concatenate([moved[:, :17], points[:, :, 2:3]], axis=2)
    feet_ref, head_ref = moved[:, 17], moved[:, 18]
    floor = np.full((len(box), 2), np.nan)
    for v in np.unique(person_view):
        if v >= 0 and calibration.has(v):
            chosen = person_view == v
            floor[chosen] = calibration.floor(v, feet_ref[chosen])
    return People(
        row=row,
        view=person_view.astype(np.int32),
        box=box,
        points=posture,
        feet=feet_ref,
        head=head_ref,
        height=np.maximum(1.0, np.linalg.norm(feet_ref - head_ref, axis=1)),
        floor=floor,
        shirt=found["p_shirt"].astype(float),
    )


def follow(people: People, rows: int) -> np.ndarray:
    """A track number for every detection (-1: none): the same person from frame to frame, matched on the
    reference picture by how near the middle of their body stays, the nearest pairs first."""
    middle = (people.feet + people.head) / 2
    track = np.full(len(people.row), -1, np.int32)
    order = np.argsort(people.row, kind="stable")
    bounds = np.searchsorted(people.row[order], np.arange(rows + 1))
    live: dict[int, dict] = {}  # track -> its last place
    count = 0
    for r in range(rows):
        here = order[bounds[r] : bounds[r + 1]]
        for number in [n for n, t in live.items() if r - t["row"] > GAP_ROWS or t["view"] != _view_at(people, here, t)]:
            del live[number]
        if not len(here):
            continue
        names = list(live)
        pairs = []
        if names:
            last = np.array([live[n]["at"] + live[n]["speed"] * (r - live[n]["row"]) for n in names])
            size = np.array([live[n]["height"] for n in names])
            waited = np.array([r - live[n]["row"] for n in names])
            away = np.linalg.norm(last[:, None, :] - middle[here][None, :, :], axis=2)
            scale = np.maximum(size[:, None], people.height[here][None, :])
            cost = away / scale + 0.3 * np.abs(np.log(size[:, None] / people.height[here][None, :]))
            allowed = cost < (REACH + MORE * (waited[:, None] - 1))
            pairs = sorted((cost[i, j], i, j) for i, j in zip(*np.nonzero(allowed)))
        taken_tracks, taken_people = set(), set()
        for _, i, j in pairs:
            if i in taken_tracks or j in taken_people:
                continue
            taken_tracks.add(i)
            taken_people.add(j)
            number, k = names[i], here[j]
            before = live[number]
            step = (middle[k] - before["at"]) / max(1, r - before["row"])
            live[number] = {
                "at": middle[k],
                "speed": 0.5 * before["speed"] + 0.5 * step,
                "height": 0.8 * before["height"] + 0.2 * people.height[k],
                "row": r,
                "view": people.view[k],
            }
            track[k] = number
        for j, k in enumerate(here):
            if j not in taken_people and people.view[k] >= 0:
                live[count] = {
                    "at": middle[k],
                    "speed": np.zeros(2),
                    "height": people.height[k],
                    "row": r,
                    "view": people.view[k],
                }
                track[k] = count
                count += 1
    sizes = np.bincount(track[track >= 0], minlength=count)
    track[(track >= 0) & (sizes[np.maximum(track, 0)] < MIN_ROWS)] = -1
    return track


def _view_at(people: People, here: np.ndarray, last: dict) -> int:
    """The view of this frame (a track does not go on through a change of view)."""
    return int(people.view[here[0]]) if len(here) else last["view"]


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    """Running mean over `width` samples (odd), the ends held."""
    if width < 3 or len(values) < 3:
        return values
    width = min(width | 1, (len(values) - 1) | 1)
    pad = width // 2
    padded = np.concatenate([np.repeat(values[:1], pad, axis=0), values, np.repeat(values[-1:], pad, axis=0)])
    kernel = np.ones(width) / width
    if values.ndim == 1:
        return np.convolve(padded, kernel, mode="valid")
    return np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(values.shape[1])], axis=1)


def _median(values: np.ndarray, width: int) -> np.ndarray:
    width = min(width | 1, (len(values) - 1) | 1) if len(values) > 2 else 1
    if width < 3:
        return values
    pad = width // 2
    padded = np.concatenate([np.repeat(values[:1], pad), values, np.repeat(values[-1:], pad)])
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, width), axis=1)


def settle(people: People, calibration: Calibration, fps: float) -> None:
    """Fills `path` (where each followed person stands on the floor) and `jump` (how high off it they are).

    The feet of someone in the air fall, through the camera, on a point of the floor further away: the path
    would dart off and come back at every block. A jump is read on the picture instead: hips and feet rise
    together above where they were a moment before and after, then come back. The rise in pixels is turned
    into metres at that place of the court, and the path is held between take-off and landing."""
    people.path = people.floor.copy()
    people.jump = np.zeros(len(people.row))
    window = max(3, int(round(1.6 * fps)) | 1)
    for number in np.unique(people.track[people.track >= 0]):
        own = np.flatnonzero(people.track == number)
        own = own[np.argsort(people.row[own])]
        view = int(people.view[own[0]])
        if not calibration.has(view) or len(own) < 5:
            continue
        rows = people.row[own]
        feet_y = people.feet[own, 1]
        base = _median(feet_y, window)
        # one metre up, in pixels, where the person stands
        ground = _median_rows(people.floor[own])
        stood = np.c_[ground, np.zeros(len(own))]
        up = calibration.image(view, stood + [0, 0, 1.0]) - calibration.image(view, stood)
        metre = np.maximum(8.0, np.linalg.norm(up, axis=1))
        rise = np.clip((base - feet_y) / metre, 0.0, None)
        rise = _smooth(rise, 3)
        air = rise > JUMP_MIN_M
        air &= rise < JUMP_MAX_M * 1.5
        jump = np.zeros(len(own))
        path = people.floor[own].copy()
        for start, stop in _runs(air):
            lasted = (rows[stop - 1] - rows[start] + 1) / fps
            peak = float(rise[start:stop].max())
            if lasted > JUMP_MAX_S or peak > JUMP_MAX_M or peak < JUMP_PEAK_M:
                continue
            # a body thrown this high stays in the air a known time: a rise much shorter or longer is the
            # box that shakes or a player who walks towards the camera
            falls = 2.0 * np.sqrt(2.0 * (peak - JUMP_MIN_M) / 9.81)
            if not 0.5 * falls <= lasted <= 2.5 * falls + 2.0 / fps:
                continue
            jump[start:stop] = rise[start:stop]
            before = path[max(0, start - 1)]
            after = path[min(len(own) - 1, stop)]
            span = np.linspace(0, 1, stop - start + 2)[1:-1, None]
            path[start:stop] = before + (after - before) * span
        known = np.isfinite(path).all(axis=1)
        if known.sum() >= 3:
            path[known] = _smooth(path[known], max(3, int(round(SMOOTH_S * fps)) | 1))
        people.path[own] = path
        people.jump[own] = jump


def _median_rows(values: np.ndarray, width: int = 9) -> np.ndarray:
    out = values.copy()
    for k in range(values.shape[1]):
        column = values[:, k]
        good = np.isfinite(column)
        if good.sum() >= 3:
            out[good, k] = _median(column[good], width)
    return out


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) of each run of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, flags.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def on_court(floor: np.ndarray, calibration: Calibration, margin: float = COURT_MARGIN_M) -> np.ndarray:
    court = calibration.court
    x, y = floor[:, 0], floor[:, 1]
    with np.errstate(invalid="ignore"):
        return (x > -margin) & (x < court.width + margin) & (y > -margin) & (y < court.length + margin)


def in_play_zone(floor: np.ndarray, calibration: Calibration) -> np.ndarray:
    """Where a player may be during a rally: the court and what is around it, but not the posts, where the
    referees stand."""
    court = calibration.court
    x, y = floor[:, 0], floor[:, 1]
    with np.errstate(invalid="ignore"):
        around = (
            (x > -PLAY_SIDE_M) & (x < court.width + PLAY_SIDE_M) & (y > -PLAY_END_M) & (y < court.length + PLAY_END_M)
        )
        post = (np.abs(y - court.net_y) < 1.0) & ((x < -0.3) | (x > court.width + 0.3))
    return around & ~post


def choose(people: People, calibration: Calibration, fps: float) -> dict[int, int]:
    """The tracks that are players: {track: side}, side 0 for the half of end A (y under the net), 1 for B."""
    chosen = {}
    net = calibration.court.net_y
    for number in np.unique(people.track[people.track >= 0]):
        own = np.flatnonzero(people.track == number)
        own = own[np.argsort(people.row[own])]
        path = people.path[own]
        known = np.isfinite(path).all(axis=1)
        if known.sum() < MIN_ROWS:
            continue
        inside = on_court(path, calibration) & known
        longest = max((people.row[own[b - 1]] - people.row[own[a]] + 1 for a, b in _runs(inside)), default=0) / fps
        zone = in_play_zone(path, calibration) & known
        if zone.sum() < 0.6 * known.sum():
            continue
        if inside.sum() < ON_COURT * known.sum() and longest < ON_COURT_S:
            continue
        # a ball retriever or a coach stands on a line for the whole match: a player goes well inside
        if (on_court(path, calibration, -DEEP_M) & known).sum() < max(3, DEEP * known.sum()):
            continue
        chosen[int(number)] = int(np.median(path[known, 1]) > net)
    return chosen


def name(people: People, chosen: dict[int, int], fps: float, on_court: int = 6) -> Roster:
    """Gives every player track an identity and fills `player` and `team`. A team never has more than
    `on_court` players on its half: where more tracks stand there together (a second box on one player, a
    coach who steps in), the longest ones are the players."""
    people.player = np.full(len(people.row), -1, np.int32)
    people.team = np.full(len(people.row), -1, np.int32)
    spans = {}
    for number, side in chosen.items():
        own = np.flatnonzero(people.track == number)
        own = own[np.argsort(people.row[own])]
        known = own[np.isfinite(people.path[own]).all(axis=1)]
        colours = people.shirt[own]
        colours = colours[colours.sum(axis=1) > 0]
        spans[number] = {
            "side": side,
            "own": own,
            "first": int(people.row[own[0]]),
            "last": int(people.row[own[-1]]),
            "start": people.path[known[0]],
            "end": people.path[known[-1]],
            "colour": np.median(colours, axis=0) if len(colours) else np.zeros(3),
            "rows": len(own),
        }
    roster = Roster([], [], [], [], [None, None])
    for side in (0, 1):
        there = np.zeros(int(people.row.max()) + 2 if len(people.row) else 2, np.int32)
        tracks = []
        for n in sorted((n for n in spans if spans[n]["side"] == side), key=lambda n: -spans[n]["rows"]):
            rows = people.row[spans[n]["own"]]
            if (there[rows] >= on_court).mean() > CROWDED:
                continue
            there[rows] += 1
            tracks.append(n)
        tracks.sort(key=lambda n: spans[n]["first"])
        if not tracks:
            continue
        weight = np.array([spans[n]["rows"] for n in tracks], float)
        colours = np.array([spans[n]["colour"] for n in tracks])
        team_colour = _weighted_median(colours, weight)
        roster.team_colour[side] = tuple(float(c) for c in team_colour)
        identities: list[dict] = []
        for n in tracks:
            span = spans[n]
            other = float(np.linalg.norm(span["colour"] - team_colour)) > LIBERO_GAP
            best, best_cost = None, None
            for identity in identities:
                if identity["last"] >= span["first"]:
                    continue  # that player is on the court at the same time
                waited = (span["first"] - identity["last"]) / fps
                away = float(np.linalg.norm(span["start"] - identity["end"]))
                cost = away / (1.0 + LINK_MS * min(waited, 3.0))
                cost += 1.5 * (identity["other"] != other)
                cost += 0.002 * float(np.linalg.norm(span["colour"] - identity["colour"]))
                if best_cost is None or cost < best_cost:
                    best, best_cost = identity, cost
            if best is None and len(identities) >= IDS:
                # every identity is still on the court for a moment more: the one that leaves first
                best, best_cost = min(identities, key=lambda identity: identity["last"]), 0.0
            fits = best is not None and (best_cost < 1.0 or len(identities) >= IDS)
            if not fits:
                best = {"index": len(roster.ids), "other": other, "colours": [], "rows": 0}
                identities.append(best)
                roster.ids.append("")
                roster.team.append(side)
                roster.libero.append(False)
                roster.colour.append((0.0, 0.0, 0.0))
                roster.number.append(None)
            best.update(
                last=max(best.get("last", -1), span["last"]), end=span["end"], colour=span["colour"], other=other
            )
            best["colours"].append((span["rows"], span["colour"]))
            best["rows"] += span["rows"]
            people.player[span["own"]] = best["index"]
            people.team[span["own"]] = side
        # the names: the players most seen first (A1 is whoever is on the court the longest)
        ranked = sorted(identities, key=lambda i: -i["rows"])
        for position, identity in enumerate(ranked):
            index = identity["index"]
            rows = np.array([r for r, _ in identity["colours"]], float)
            colour = _weighted_median(np.array([c for _, c in identity["colours"]]), rows)
            roster.ids[index] = f"{'AB'[side]}{position + 1}"
            roster.colour[index] = tuple(float(c) for c in colour)
            roster.libero[index] = bool(float(np.linalg.norm(colour - team_colour)) > LIBERO_GAP)
    return roster


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1, y1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x2, y2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area - inter, 1e-9)


def lineup_tracks(people: People, lineup: dict, frames: np.ndarray) -> tuple[dict[int, str], set[int]]:
    """The tracks the line-up names ({track: identity}) and those it says are not players. `lineup`:
    {"moments": {view: {"frame": video frame, "players": [{"box", "id"}], "others": [{"box"}]}}} (see app.py);
    each box is the detection of that frame that overlaps it most."""
    named: dict[int, str] = {}
    out: set[int] = set()
    for moment in (lineup or {}).get("moments", {}).values():
        row = int(np.clip(np.searchsorted(frames, int(moment["frame"])), 0, max(0, len(frames) - 1)))
        here = np.flatnonzero((people.row == row) & (people.track >= 0))
        if not len(here):
            continue
        for kind in ("players", "others"):
            for item in moment.get(kind) or []:
                overlap = _iou(np.asarray(item["box"], float), people.box[here])
                best = int(np.argmax(overlap))
                if overlap[best] < PICK_IOU:
                    continue
                track = int(people.track[here[best]])
                if kind == "others":
                    out.add(track)
                elif track not in named and item["id"] not in named.values():
                    named[track] = str(item["id"])
    return named, out - set(named)


def name_lineup(
    people: People,
    chosen: dict[int, int],
    named: dict[int, str],
    fps: float,
    net_y: float,
    on_court: int = 6,
    numbers: dict[int, int] | None = None,
    said: dict[str, int] | None = None,
) -> Roster:
    """`name` with a line-up: `named` {track: identity} are the players confirmed (their tracks are players
    whatever `chosen` says), the other tracks of `chosen` go to them or to a new identity of their team, or to
    nobody (see the module's doc). The team of a track that is not named is the team named on its side.
    `numbers` {track: shirt number read}: the same number in a team is one player, two numbers are two; `said`
    {identity: number}: the numbers the owner gave (an identity named in the line-up takes the tracks that
    read its number). Without a line-up (`named` empty) the side of the net is the team."""
    numbers = numbers or {}
    said = said or {}
    people.player = np.full(len(people.row), -1, np.int32)
    people.team = np.full(len(people.row), -1, np.int32)
    spans = {}
    for number in set(chosen) | set(named):
        own = np.flatnonzero(people.track == number)
        own = own[np.argsort(people.row[own])]
        known = own[np.isfinite(people.path[own]).all(axis=1)]
        if not len(known):
            continue
        colours = people.shirt[own]
        colours = colours[colours.sum(axis=1) > 0]
        side = chosen.get(number)
        if side is None:
            side = int(np.median(people.path[known, 1]) > net_y)
        spans[number] = {
            "side": side,
            "own": own,
            "first": int(people.row[own[0]]),
            "last": int(people.row[own[-1]]),
            "start": people.path[known[0]],
            "end": people.path[known[-1]],
            "colour": np.median(colours, axis=0) if len(colours) else np.zeros(3),
            "rows": len(own),
        }
    named = {n: identity for n, identity in named.items() if n in spans}
    # the team of each side of the net: the team most named there
    votes = np.zeros((2, 2))
    for n, identity in named.items():
        votes[spans[n]["side"], "AB".index(identity[0])] += 1
    team_of_side = [int(np.argmax(votes[side])) if votes[side].any() else -1 for side in (0, 1)]
    for side in (0, 1):
        if team_of_side[side] < 0:
            other = team_of_side[1 - side]
            team_of_side[side] = 1 - other if other >= 0 else side
    size = int(people.row.max()) + 2 if len(people.row) else 2
    there = np.zeros((2, size), np.int32)
    identities: dict[str, dict] = {}

    def give(n: int, identity: dict) -> None:
        span = spans[n]
        identity["pieces"].append((span["first"], span["last"], span["start"], span["end"]))
        identity["colours"].append((span["rows"], span["colour"]))
        identity["rows"] += span["rows"]
        identity["own"].append(span["own"])
        there[identity["team"], people.row[span["own"]]] += 1

    for n, label in sorted(named.items(), key=lambda item: item[1]):
        if label not in identities:
            identities[label] = {
                "team": "AB".index(label[0]),
                "pieces": [],
                "colours": [],
                "rows": 0,
                "tracks": [],
                "own": [],
                "number": said.get(label),
            }
        identities[label]["tracks"].append(n)
        give(n, identities[label])
    # the tracks whose number was read first (they make the identities), the longest first
    order = sorted((n for n in spans if n not in named), key=lambda n: (n not in numbers, -spans[n]["rows"]))
    for n in order:
        span = spans[n]
        team = team_of_side[span["side"]]
        if (there[team, people.row[span["own"]]] >= on_court).mean() > CROWDED:
            continue  # one too many on the court for that team the whole time: not a player
        number = numbers.get(n)

        def clash(identity: dict) -> bool:
            """That identity has this number but cannot be this track: seen at the same time, or in a shirt of
            another colour (the libero's number is the libero's alone)."""
            if identity["team"] != team or identity["number"] != number:
                return False
            if any(not (last < span["first"] or first > span["last"]) for first, last, _, _ in identity["pieces"]):
                return True
            colour = _weighted_median(
                np.array([c for _, c in identity["colours"]]), np.array([r for r, _ in identity["colours"]], float)
            )
            return float(np.linalg.norm(span["colour"] - colour)) > LIBERO_GAP

        if number is not None and any(clash(identity) for identity in identities.values()):
            number = None  # a misreading
        best, best_cost = None, None
        for identity in identities.values():
            if identity["team"] != team:
                continue
            if number is not None and identity["number"] is not None and identity["number"] != number:
                continue  # another number: another player
            if any(not (last < span["first"] or first > span["last"]) for first, last, _, _ in identity["pieces"]):
                continue  # that player is seen at the same time
            cost = None
            for first, last, start, end in identity["pieces"]:
                if last < span["first"]:  # the player was there before: did this piece follow on?
                    waited, away = (span["first"] - last) / fps, float(np.linalg.norm(span["start"] - end))
                else:  # the player is there after it: does this piece lead there?
                    waited, away = (first - span["last"]) / fps, float(np.linalg.norm(start - span["end"]))
                piece = away / (1.0 + LINK_MS * min(waited, 3.0))
                cost = piece if cost is None else min(cost, piece)
            colour = _weighted_median(
                np.array([c for _, c in identity["colours"]]), np.array([r for r, _ in identity["colours"]], float)
            )
            cost += 0.002 * float(np.linalg.norm(span["colour"] - colour))
            if number is not None and identity["number"] == number:
                cost = -1.0  # the same number: that player
            if best_cost is None or cost < best_cost:
                best, best_cost = identity, cost
        mine = [label for label, identity in identities.items() if identity["team"] == team]
        if best is not None and best_cost < JOIN_COST:
            pass
        elif len(mine) < IDS:
            taken = {int(label[1:]) for label in mine}
            label = f"{'AB'[team]}{min(k for k in range(1, IDS + len(taken) + 1) if k not in taken)}"
            best = identities[label] = {
                "team": team,
                "pieces": [],
                "colours": [],
                "rows": 0,
                "tracks": [],
                "own": [],
                "number": None,
            }
        elif best is None or best_cost >= FULL_COST:
            continue  # fits no player of a full team: nobody
        if number is not None and best["number"] is None:
            best["number"] = number
        best["tracks"].append(n)
        give(n, best)
    roster = Roster([], [], [], [], [None, None])
    for team in (0, 1):
        mine = sorted((label for label, i in identities.items() if i["team"] == team), key=lambda s: int(s[1:]))
        if not mine:
            continue
        everything = [pair for label in mine for pair in identities[label]["colours"]]
        team_colour = _weighted_median(
            np.array([c for _, c in everything]), np.array([r for r, _ in everything], float)
        )
        roster.team_colour[team] = tuple(float(c) for c in team_colour)
        for label in mine:
            identity = identities[label]
            index = len(roster.ids)
            colour = _weighted_median(
                np.array([c for _, c in identity["colours"]]), np.array([r for r, _ in identity["colours"]], float)
            )
            roster.ids.append(label)
            roster.team.append(team)
            roster.colour.append(tuple(float(c) for c in colour))
            roster.libero.append(bool(float(np.linalg.norm(colour - team_colour)) > LIBERO_GAP))
            roster.number.append(identity["number"])
            for own in identity["own"]:
                people.player[own] = index
                people.team[own] = team
    return roster


def _weighted_median(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    out = np.zeros(values.shape[1])
    for k in range(values.shape[1]):
        order = np.argsort(values[:, k])
        total = np.cumsum(weight[order])
        out[k] = values[order[np.searchsorted(total, total[-1] / 2)], k]
    return out


def read(
    found: dict,
    calibration: Calibration,
    lineup: dict | None = None,
    readings: dict | None = None,
    said: dict[str, int] | None = None,
) -> tuple[People, Roster]:
    """Everything above, in order; with the owner's line-up when there is one (see app.py), the shirt numbers
    read (`readings`, numbers.py) and the numbers the owner gave the identities (`said`)."""
    fps = found["meta"]["fps"] / found["meta"]["stride"]
    people = place(found, calibration)
    people.track = follow(people, len(found["frame"]))
    people.track = shirts.cut(people.track, people.row, people.box, readings)
    settle(people, calibration, fps)
    chosen = choose(people, calibration, fps)
    on_court = 6 if calibration.court.attack_lines else 2
    named, out = lineup_tracks(people, lineup, found["frame"]) if lineup else ({}, set())
    kept = {n: side for n, side in chosen.items() if n not in out}
    read_numbers = {n: number for n, number in shirts.of_tracks(people.track, readings).items() if n in kept}
    if not named and not read_numbers:
        return people, name(people, kept, fps, on_court)
    return people, name_lineup(people, kept, named, fps, calibration.court.net_y, on_court, read_numbers, said)


def movement(
    people: People, roster: Roster, fps: float, court_length: float, court_width: float, cell_m: float = 1.0
) -> list[dict]:
    """Of each player: seconds seen, metres covered, top speed, sprints, jumps, best jump, heat map. `people`
    may be the steady tracks (smooth.tracks), whose `est` marks the frames filled in: not counted as seen."""
    out = []
    estimated = getattr(people, "est", None)
    for index in range(len(roster.ids)):
        own = np.flatnonzero(people.player == index)
        own = own[np.argsort(people.row[own], kind="stable")]
        seen_rows = int(len(own) - (estimated[own].sum() if estimated is not None else 0))
        path, rows, jump = people.path[own], people.row[own], people.jump[own]
        guessed = estimated[own] if estimated is not None else np.zeros(len(own), bool)
        known = np.isfinite(path).all(axis=1)
        path, rows, jump, guessed = path[known], rows[known], jump[known], guessed[known]
        distance, top, sprints = 0.0, 0.0, 0
        if len(path) > 2:
            dt = np.diff(rows) / fps
            step = np.linalg.norm(np.diff(path, axis=0), axis=1)
            together = dt < 0.5
            speed = np.where(together, step / np.maximum(dt, 1e-6), 0.0)
            speed = np.where(speed > SPEED_MAX_MS, 0.0, speed)
            speed = _smooth(speed, max(3, int(round(0.4 * fps)) | 1))
            moving = speed > 0.3  # under this the feet's noise, not a step
            distance = float((speed * dt)[together & moving].sum())
            # the top speed and the sprints are measured: a stretch filled in between two sightings is not
            measured = ~(guessed[1:] | guessed[:-1])
            fair = speed[measured] if measured.sum() > 10 else speed
            top = float(np.percentile(fair, 99.5)) if len(fair) > 10 else float(fair.max())
            fast = (speed * 3.6 >= SPRINT_KMH) & measured
            sprints = sum(1 for a, b in _runs(fast) if dt[a:b].sum() >= SPRINT_MIN_S)
        jumps = [float(jump[a:b].max()) for a, b in _runs(jump > 0)]
        jumps = [j for j in jumps if j >= JUMP_MIN_M]
        cells_y, cells_x = int(np.ceil(court_length / cell_m)), int(np.ceil(court_width / cell_m))
        heat = None
        if len(path) > 10:
            inside = (path[:, 0] >= 0) & (path[:, 0] < court_width) & (path[:, 1] >= 0) & (path[:, 1] < court_length)
            grid = np.zeros((cells_y, cells_x))
            np.add.at(grid, ((path[inside, 1] // cell_m).astype(int), (path[inside, 0] // cell_m).astype(int)), 1)
            if grid.sum() > 0:
                heat = {"cell_m": cell_m, "share": np.round(grid / grid.sum(), 4).tolist()}
        out.append(
            {
                "seen_s": round(seen_rows / fps, 1),
                "distance_m": round(distance, 1),
                "top_speed_kmh": round(top * 3.6, 1),
                "sprints": int(sprints),
                "jumps": len(jumps),
                "jump_height_m": round(max(jumps), 2) if jumps else None,
                "heatmap": heat,
            }
        )
    return out
