"""All the cameras in one pitch: one position per player, 10 times a second (step `fuse`).

Each camera has its players (`identify`, camera by camera). `fuse`:
1. pairs them across cameras: two players of two cameras often alone at the same place at the same time are one
   person (same team only, the pairs seen together the longest first). It works for 2 cameras as for 4: each
   camera is paired with the players fused so far;
2. checks every piece of track against the other cameras: when a nearer camera clearly sees someone else at that
   place, the piece goes to that player (a camera mixes up teammates mostly when they are far from it);
3. gives each player one position 10 times a second, from every camera that sees them. A camera knows well in
   which direction someone is (the middle of a box) and badly how far (the bottom of a box, a pixel of which is
   4 cm of pitch at 10 m and 40 cm at 30 m): each camera counts for what it knows (`merged`). When two cameras
   still disagree by more than 2.5 m, the nearer one is kept. A player hidden from one camera stays seen by the
   other.

The ball seen by two cameras at once is where their two lines of sight cross (`cross`): its place and its height
to 10-30 cm, in the air too, where one camera alone only knows how far it is from its width of a few pixels (a
metre or two). And since a ball goes fast, how close the two lines pass tells whether the two clocks agree: the
cameras are lined up to the hundredth of a second with it (`ball_offset`), the sound having said it to a few.

Before that, the cameras measure each other (`depth_bias`): the bottom of a box is the front foot, not the middle
of the body, so each camera places people too close to itself, the further the more. Seen by one camera then by the
other, a player would jump by a metre. With two cameras at opposite corners (30 Nov match) they disagreed by 1.0 m
(median); by 0.28 m once each was corrected by what the other one says.

Writes, in the run folder: positions.csv (time, player, x, y, the cameras that saw them) and players.json (the
players of the match, with their pieces of track in each camera). `football stats positions.csv` gives match.json.
"""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RATE = 10.0  # positions per second in positions.csv
NEAR_M = 1.5  # two cameras see the same person when they place them this close...
ALONE_M = 2.5  # ...and nobody else is this close (in either camera)
MIN_TOGETHER_S = 10  # two players of two cameras seen together at least this long can be paired
MOVE_SHARE = 0.6  # a piece goes to another player when, on most of the instants a nearer camera sees it...
MOVE_MIN_S = 2.0  # ...(at least this long), that camera sees that other player there
SPLIT_S = 1.5  # a track is cut where a nearer camera sees it go from one player to another, each of the two
#                      seen there (alone) for this long at least
SETTLE_S = 3.0  # two cameras that place a player metres apart for a while: the one that is wrong is told by
#                      where they both placed him at most this long before and after (see `settle`)
SETTLE_MIN_S = 0.5  # ...a while: this long at least (shorter, two players crossing: `positions` keeps the nearer one)
SHIRT_SHARE = 0.85  # ...and to a player of the other team (this camera mistook a shirt: a pale bib over a white
SHIRT_MIN_S = 4.0  # shirt, seen from far) only when the nearer camera sees him there nearly all that time, this long
CONFLICT_M = 2.5  # two cameras placing one player further apart than this: keep the nearer camera
DEPTH_NEAR_M = 3.0  # to measure how a camera misjudges distances: two cameras see one person this close...
DEPTH_ALONE_M = 4.0  # ...nobody else being this close (in either camera)...
DEPTH_MIN = 300  # ...on this many instants at least (30 s in all), else nothing is corrected
DEPTH_MAX_M = 2.0  # ...and nobody is moved further than this
DEPTH_COND = 30.0  # lines of sight that tell the cameras apart: the measure is no worse conditioned than this
CROSS_GAP_M = 1.0  # two cameras see one ball: their lines of sight pass this close to each other...
CROSS_SINE = 0.17  # ...and cross at 10 degrees at least (its sine): along one line, two cameras say no more than one
CROSS_NEAR_S = 0.009  # the ball "at the same instant" in the other camera: between its frames just before and after
#                        (its line of sight worked out between the two), or in the one this close when one is missing
CROSS_HIGH_M = 8.0  # no ball higher than this
SYNC_REACH_S = 0.15  # the clocks of two cameras lined up with the ball: no more than this is added to what the match
SYNC_STEP_S = 0.005  # file says (the sound gives it to 0.05 s), tried by steps of this
SYNC_MIN = 300  # ...when the ball is seen by both at once this many times at least
SYNC_GAIN_M = 0.03  # ...and the lines of sight pass this much closer at the best shift than at the worst
RANGE_M = 0.3  # how well a camera knows how far someone stands: this, plus RANGE_PER_M2 x distance² (a row of
RANGE_PER_M2 = 0.0012  # pixels at the feet is 4 cm of pitch at 10 m, 40 cm at 30 m, and the feet are known to 2-3)
SIDE_M = 0.15  # ...and in which direction: this, plus SIDE_PER_M x distance (the middle of a box is known to
SIDE_PER_M = 0.005  # a few pixels whatever the distance)
BALL = "ball"  # the ball's rows in positions.csv
BALL_CONF = 0.25  # ball boxes kept from tracks.csv, when there is no detections.csv to follow the ball in (ball.py)
BALL_SPEED = 35.0  # m/s: the ball cannot be further than this from where it was (a hard shot ~ 30 m/s)
BALL_LOST_S = 2.0  # unseen longer than this: the next sighting starts afresh
BALL_FILL_S = 1.5  # holes shorter than this are filled in a straight line
BALL_MARGIN_M = 1.5  # a ball this far off the pitch is still the ball (on the boards, in the net: see on_pitch)
AIR_MARGIN_M = 3.0  # ...this far when it is in the air: placed from its width in pixels, to a metre or two
AIR_CALM_S = 0.25  # ...so averaged over this spread (seconds) while it flies
LONE_S = 0.3  # the ball seen for less than this, with nothing LONE_GAP_S before nor after, LONE_M from where it
LONE_GAP_S = 0.7  # was before and is after: not the ball (a shoe the detector liked for an instant)
LONE_M = 5.0
COAST_S = 1.0  # the ball lost while it moves: it goes on its way for this long, slowing down (COAST_SLOW per
COAST_SLOW = 0.8  # second), no further than the boards; lost while still, it stays there for as long
HOLD_S = 1.5  # the ball lost at a player's feet (CARRY_M), going with him: it stays with him this long
COAST_MIN = 1.5  # m/s: slower than this, the ball is "still"
CARRY_M = 1.5  # the ball lost at a player's feet (this close) and found again at his feet: he kept it, it is
CARRY_MAX_S = 10.0  # where he is all that time (hidden by his legs, by someone in front), for this long at most
UNSEEN_PASS_S = 3.0  # lost at a player's feet and found at another one's this long after at most: a straight line
BRIDGE_S = 3.0  # a player unseen for less than this, between two places he can run to (BRIDGE_SPEED): he went
BRIDGE_SPEED = 7.0  # straight from one to the other (positions.csv then names no camera for those instants)
STEADY_S = 1.0  # a position further than SLIP_M from the median of its neighbours over this long is a slip
SLIP_M = 1.5  # (a box on someone else for an instant, a camera disagreeing): replaced by its neighbours
SMOOTH_S = 0.3  # then a gaussian average of this spread (seconds): no more shaking dots, no delay
MEND_S = 3.0  # a player jumping further than he can run (BRIDGE_SPEED, 1 m of slack), within reach again of
#                      where he was at most this long after (or before): what is in between is not him there
KEEPER_SHARE = 0.6  # a player standing in one goal zone this share of the time seen is that goal's goalkeeper
KEEPER_MIN_S = 3.0  # a goalkeeper already found (teams.py: by his colour, by the goal he keeps) seen this long in a
#                     goal zone: of the team defending that goal (a camera that follows play shows him 14 s)
GOAL_DEPTH_M = 0.8  # nobody stands further than this behind a goal line (the depth of a small goal)
FIELDS = ["time", "player", "name", "team", "x_m", "y_m", "cameras", "z_m"]
UNKNOWN = "?"  # unknown.csv: a piece of track `identify` gave to nobody, of a known team: id "?<team>.<n>"
UNKNOWN_NEAR_M = 1.0  # ...left out where it is this close to a player of its team (the same person, twice)

Pieces = list[tuple[int, int, int]]  # (track, first frame, last frame), as in players.json


@dataclass
class View:
    """What one camera saw: its players (players.json) and where each track was, in match time."""

    camera: str
    position: np.ndarray  # the camera on the pitch (x, y)
    players: dict[str, dict]  # id -> entry of players.json
    tracks: dict[int, np.ndarray]  # track -> rows (frame, time, x_m, y_m), on the pitch, in match time
    said: dict[str, list] = field(default_factory=dict)  # what the owner said in this camera's names.yaml:
    #                                      name -> [(track, match time or None)], "this piece of track is him"
    held: dict[int, list] = field(default_factory=dict)  # the players found as the owner named them (cards.py):
    #                                      track -> [(first frame, last frame, name)], "all of this is him"

    @property
    def own(self) -> set[str]:
        """The names the owner gave himself in this camera (not the ones a shirt number read gave)."""
        return set(self.said) | {name for spans in self.held.values() for *_, name in spans}

    def named(self, piece) -> set[str]:
        """The names the owner gave this piece of track: the piece of that track seen at the time he named
        (names.yaml), else the player found he named that it was a piece of (cards.json)."""
        rows = self.tracks.get(piece[0])
        if rows is None or not (self.said or self.held):
            return set()
        mine = rows[(rows[:, 0] >= piece[1]) & (rows[:, 0] <= piece[2]), 1]
        if not len(mine):
            return set()
        pointed = {
            name
            for name, anchors in self.said.items()
            for track, at in anchors
            if track == piece[0] and (at is None or mine[0] - 1.0 <= at <= mine[-1] + 1.0)
        }
        if pointed or piece[0] not in self.held:
            return pointed
        from .cards import HELD_SHARE, owner

        name, frames = owner(self.held, piece[0], piece[1], piece[2])
        return {name} if name and frames >= HELD_SHARE * (piece[2] - piece[1] + 1) else set()

    def path(self, pieces: Pieces) -> np.ndarray:
        """Rows (time, x_m, y_m) of these pieces, in time order."""
        parts = [
            self.tracks[t][(self.tracks[t][:, 0] >= a) & (self.tracks[t][:, 0] <= b), 1:4]
            for t, a, b in pieces
            if t in self.tracks
        ]
        if not parts:
            return np.zeros((0, 3))
        rows = np.concatenate(parts)
        return rows[np.argsort(rows[:, 0], kind="stable")]


def sample(path: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Position at each time from a path (time, x, y); NaN when nothing within half a step."""
    out = np.full((len(times), 2), np.nan)
    if not len(path):
        return out
    i = np.clip(np.searchsorted(path[:, 0], times), 1, max(len(path) - 1, 1))
    i0 = np.maximum(i - 1, 0)
    nearest = np.where(
        np.abs(path[i0, 0] - times) < np.abs(path[np.minimum(i, len(path) - 1), 0] - times),
        i0,
        np.minimum(i, len(path) - 1),
    )
    close = np.abs(path[nearest, 0] - times) <= 0.5 / RATE + 1e-6
    out[close] = path[nearest[close], 1:3]
    return out


def load_view(camera: str, folder: Path, calibration, offset_s: float) -> View:
    """A camera's players and its tracks on the pitch (feet), from tracks.csv and players.json."""
    from .drift import follow
    from .ground import place
    from .identify import read
    from .naming import read_names
    from .stats import on_pitch
    from .teams import load_people

    calibration = follow(calibration, folder)  # the camera may have turned since it was calibrated
    found = read(folder / "players.json")
    if found is None:
        raise FileNotFoundError(f"{folder / 'players.json'} not found: run `football identify` for {camera}")
    tracks = {}
    for tid, r in load_people(folder / "tracks.csv")[0].items():
        metres, _ = place(calibration, r[:, 1], r[:, 2:6])  # the feet, or where they must be (legs hidden)
        inside = on_pitch(metres, calibration.length_m, calibration.width_m, goal_width_m=calibration.goal_width_m)
        if inside.any():
            # a goalkeeper measured metres behind his line stands in his goal: just behind it
            x = np.clip(metres[inside, 0], -GOAL_DEPTH_M, calibration.length_m + GOAL_DEPTH_M)
            tracks[tid] = np.c_[r[inside, 0], r[inside, 1] + offset_s, x, metres[inside, 1]]
    said = {
        name: [(track, None if at is None else at + offset_s) for track, at in anchors]
        for name, anchors in read_names(folder / "names.yaml").items()
    }
    from . import cards

    held = cards.spans(cards.read(folder.parent), camera, players_only=True)
    return View(camera, calibration.model.position()[:2], {p["id"]: p for p in found["players"]}, tracks, said, held)


def grid(views: list[View], play: tuple[float | None, float | None] = (None, None)) -> np.ndarray:
    """The common times, RATE per second, over the time any camera sees anything, within the play (match file,
    known.start and known.end: before and after, nobody is anywhere, so nothing is counted)."""
    ends = [(r[0, 1], r[-1, 1]) for v in views for r in v.tracks.values() if len(r)]
    if not ends:
        return np.zeros(0)
    start, stop = min(a for a, _ in ends), max(b for _, b in ends)
    times = np.round(np.arange(np.floor(start * RATE), np.ceil(stop * RATE) + 1) / RATE, 3)
    first, last = play
    keep = (times >= (-np.inf if first is None else first - 1e-6)) & (
        times <= (np.inf if last is None else last + 1e-6)
    )
    return times[keep]


def alone_together(a: np.ndarray, b: np.ndarray, near: float = NEAR_M, alone: float = ALONE_M) -> np.ndarray:
    """a (T, A, 2), b (T, B, 2) positions (NaN = unseen) -> (T, A) index in b of the one person alone at the same
    place (within `near`) as each of a (-1 when none, or when someone else is within `alone`)."""
    out = np.full(a.shape[:2], -1)
    for t in range(a.shape[0]):
        if np.isnan(a[t, :, 0]).all() or np.isnan(b[t, :, 0]).all():
            continue
        d = np.linalg.norm(a[t][:, None] - b[t][None], axis=2)
        d = np.where(np.isnan(d), np.inf, d)
        d_aa = np.linalg.norm(a[t][:, None] - a[t][None], axis=2)
        d_aa = np.where(np.isnan(d_aa), np.inf, d_aa)
        np.fill_diagonal(d_aa, np.inf)
        for i in np.flatnonzero(~np.isnan(a[t, :, 0])):
            j = int(np.argmin(d[i]))
            if d[i, j] <= near and np.sort(d[i])[1:2].min(initial=np.inf) >= alone and d_aa[i].min() >= alone:
                out[t, i] = j
    return out


def sight(points: np.ndarray, camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far each point (N, 2) is from a camera standing at `camera`, and in which direction (unit vectors)."""
    away = np.asarray(points, float).reshape(-1, 2) - np.asarray(camera, float)[:2]
    far = np.linalg.norm(away, axis=1)
    return far, away / np.maximum(far, 1e-9)[:, None]


def depth_bias(views: list["View"], times: np.ndarray) -> dict[str, tuple[float, float]]:
    """How each camera misjudges distances, told by the other cameras: (a, b) per camera, someone r metres from it
    being placed a + b·r² metres too far along its line of sight (negative: too close, the usual case).
    Measured on the instants two cameras see one person alone at about the same place: the gap between their two
    positions is what the first camera adds along its line of sight, less what the second adds along its own.
    Lines of sight that cross tell the two apart; cameras standing side by side cannot (nothing is corrected
    then, nor with one camera, nor with too few such instants). {} when nothing can be said."""
    seen = [v for v in views if v.players]
    if len(seen) < 2 or not len(times):
        return {}
    where = {v.camera: np.stack([sample(v.path(p["pieces"]), times) for p in v.players.values()], axis=1) for v in seen}
    column = {v.camera: 2 * k for k, v in enumerate(seen)}
    rows, gaps = [], []
    for i, a in enumerate(seen):
        for b in seen[i + 1 :]:
            match = alone_together(where[a.camera], where[b.camera], DEPTH_NEAR_M, DEPTH_ALONE_M)
            t, k = np.nonzero(match >= 0)
            if not len(t):
                continue
            pa, pb = where[a.camera][t, k], where[b.camera][t, match[t, k]]
            (ra, ua), (rb, ub) = sight(pa, a.position), sight(pb, b.position)
            block = np.zeros((len(t), 2, 2 * len(seen)))
            block[:, :, column[a.camera]], block[:, :, column[a.camera] + 1] = ua, ua * (ra**2)[:, None]
            block[:, :, column[b.camera]], block[:, :, column[b.camera] + 1] = -ub, -ub * (rb**2)[:, None]
            rows.append(block.reshape(-1, 2 * len(seen)))
            gaps.append((pa - pb).reshape(-1))
    if not rows or sum(len(g) for g in gaps) < 2 * DEPTH_MIN:
        return {}
    design, gap = np.concatenate(rows), np.concatenate(gaps)
    scale = np.abs(design).max(axis=0)  # the r² columns are hundreds of times the others
    if (scale == 0).any():
        return {}
    design = design / scale
    if np.linalg.cond(design) > DEPTH_COND:
        return {}
    weight = np.ones(len(gap))
    for _ in range(10):  # the pairs that are not one person (two players crossing) weigh less and less
        root = np.sqrt(weight)
        found = np.linalg.lstsq(design * root[:, None], gap * root, rcond=None)[0]
        left = np.abs(gap - design @ found)
        spread = 1.4826 * float(np.median(left)) + 1e-9
        weight = np.where(left < 2 * spread, 1.0, 2 * spread / np.maximum(left, 1e-9))
    found = found / scale
    return {v.camera: (float(found[column[v.camera]]), float(found[column[v.camera] + 1])) for v in seen}


def pushed(points: np.ndarray, camera: np.ndarray, bias: tuple[float, float]) -> np.ndarray:
    """Points (N, 2) seen by a camera, put back where they are: moved along its line of sight by what it
    misjudges at that distance (`depth_bias`), DEPTH_MAX_M at most."""
    far, way = sight(points, camera)
    off = np.clip(bias[0] + bias[1] * far**2, -DEPTH_MAX_M, DEPTH_MAX_M)
    return np.asarray(points, float).reshape(-1, 2) - off[:, None] * way


def merged(points: np.ndarray, cameras: np.ndarray) -> np.ndarray:
    """One position from what several cameras say (points (C, 2), each camera standing at cameras (C, 2)): each
    one trusted along its line of sight to RANGE_M + RANGE_PER_M2·r² and across it to SIDE_M + SIDE_PER_M·r. Two
    cameras whose lines of sight cross place someone better than either knows how far he is."""
    total, target = np.zeros((2, 2)), np.zeros(2)
    for point, camera in zip(np.asarray(points, float), np.asarray(cameras, float)):
        far, way = sight(point, camera)
        along, across = way[0], np.array([-way[0, 1], way[0, 0]])
        trust = (
            np.outer(along, along) / (RANGE_M + RANGE_PER_M2 * far[0] ** 2) ** 2
            + np.outer(across, across) / (SIDE_M + SIDE_PER_M * far[0]) ** 2
        )
        total += trust
        target += trust @ point
    return np.linalg.solve(total, target)


@dataclass
class Fused:
    """A player of the match: their pieces of track in each camera."""

    id: str
    team: str | None
    role: str
    names: dict[str, str | None]  # camera -> name given in that camera
    views: dict[str, str] = field(default_factory=dict)  # camera -> the player id there it was paired with
    pieces: dict[str, Pieces] = field(default_factory=dict)  # camera -> pieces of track
    numbers: dict[str, int | None] = field(default_factory=dict)  # camera -> the shirt number read in that camera

    @property
    def name(self) -> str | None:
        return next((n for n in self.names.values() if n), None)

    @property
    def number(self) -> int | None:
        return next((n for n in self.numbers.values() if n is not None), None)


def pair(views: list[View], times: np.ndarray) -> tuple[list[Fused], list[tuple[str, str]]]:
    """Pairs the players of all the cameras. The first camera (the one that sees most) gives the players; each other
    camera's players join the fused player they are seen alone with the longest (same team, at least
    MIN_TOGETHER_S, one each). Returns the fused players and the (camera, id) left alone."""
    first = views[0]
    fused = [
        Fused(
            pid,
            p.get("team"),
            p.get("role", "player"),
            {first.camera: p.get("name")},
            {first.camera: pid},
            {first.camera: [tuple(x) for x in p["pieces"]]},
            {first.camera: p.get("number")},
        )
        for pid, p in first.players.items()
    ]
    alone = []
    for view in views[1:]:
        ids = list(view.players)
        mine = np.stack([sample(view.path(view.players[i]["pieces"]), times) for i in ids], axis=1)
        # a name the owner gave in two cameras is one person: paired by it, whatever the positions say
        told = {f.name: f for f in fused if f.name and any(f.name in v.own for v in views if v.camera in f.names)}
        taken_f, taken_v = set(), set()
        for pid in ids:
            name = view.players[pid].get("name")
            f = told.get(name) if name in view.own else None
            if f is not None and f.id not in taken_f and view.camera not in f.pieces:
                f.views[view.camera] = pid
                f.names[view.camera] = name
                f.numbers[view.camera] = view.players[pid].get("number")
                f.pieces[view.camera] = [tuple(x) for x in view.players[pid]["pieces"]]
                taken_f.add(f.id)
                taken_v.add(pid)
        score = Counter()
        for other in views:
            members = [f for f in fused if other.camera in f.pieces]
            if not members or other is view:
                continue
            theirs = np.stack([sample(other.path(f.pieces[other.camera]), times) for f in members], axis=1)
            match = alone_together(theirs, mine)
            for k, f in enumerate(members):
                for j, n in Counter(match[:, k][match[:, k] >= 0]).items():
                    score[(f.id, ids[j])] += n
        for (fid, pid), n in sorted(score.items(), key=lambda kv: -kv[1]):
            f = next(x for x in fused if x.id == fid)
            if fid in taken_f or pid in taken_v or n < MIN_TOGETHER_S * RATE:
                continue
            if f.team and view.players[pid].get("team") and f.team != view.players[pid]["team"]:
                continue
            name = view.players[pid].get("name")
            if name in view.own and f.name in told and name != f.name:
                continue  # two names of the owner's: two people
            f.views[view.camera] = pid
            f.names[view.camera] = view.players[pid].get("name")
            f.numbers[view.camera] = view.players[pid].get("number")
            f.pieces[view.camera] = [tuple(x) for x in view.players[pid]["pieces"]]
            taken_f.add(fid)
            taken_v.add(pid)
        alone += [(view.camera, pid) for pid in view.players if pid not in taken_v]
    return fused, alone


def _overlaps(a: np.ndarray, b: np.ndarray, margin: float = 0.2) -> bool:
    """Two time spans (arrays of times) overlap by more than `margin` seconds."""
    return len(a) > 0 and len(b) > 0 and min(a[-1], b[-1]) - max(a[0], b[0]) > margin


def _told(view: View, others: list[View], where: dict, mine: np.ndarray, any_camera: bool = False) -> np.ndarray:
    """For each instant of `mine` (T, 2: a piece of `view`, NaN when unseen): the index of the fused player another
    camera sees there, alone, that camera being nearer to the place than `view` is (or any camera: `any_camera`);
    -1 when no camera says."""
    out = np.full(len(mine), -1)
    seen = ~np.isnan(mine[:, 0])
    if not seen.any():
        return out
    said = np.full(int(seen.sum()), -1)
    for other in others:
        match = alone_together(mine[seen][:, None], where[other.camera][seen])[:, 0]
        nearer = np.linalg.norm(mine[seen] - other.position, axis=1) < np.linalg.norm(
            mine[seen] - view.position, axis=1
        )
        said = np.where((said < 0) & (match >= 0) & (nearer | any_camera), match, said)
    out[seen] = said
    return out


def split(views: list[View], fused: list[Fused], times: np.ndarray, alone: list[tuple[str, str]]) -> int:
    """A track that goes from one player to another on the way (two players crossing far from its camera, the box
    leaving with the wrong one) is cut there: where a nearer camera sees one player at its place for SPLIT_S or
    more, then another one for as long. Each part becomes a piece of its own, which `repair` then gives to whom it
    belongs. Without this, a piece that is half one player and half another stays whole with the first, and for
    half of it the two cameras place him metres apart. Returns how many cuts were made."""
    cuts = 0
    for view in views:
        others = [v for v in views if v is not view]
        if not others:
            continue
        where = {
            v.camera: np.stack([sample(v.path(f.pieces.get(v.camera, [])), times) for f in fused], axis=1)
            for v in others
        }
        holders = [f.pieces[view.camera] for f in fused if f.pieces.get(view.camera)]
        holders += [view.players[pid]["pieces"] for camera, pid in alone if camera == view.camera]
        for pieces in holders:
            for piece in list(pieces):
                piece = tuple(piece)
                said = _told(view, others, where, sample(view.path([piece]), times))
                known = np.flatnonzero(said >= 0)
                while True:  # the players said for less than SPLIT_S in a row do not count
                    runs, start = [], 0
                    for k in range(1, len(known) + 1):
                        if k == len(known) or said[known[k]] != said[known[start]]:
                            runs.append((start, k))
                            start = k
                    short = [r for r in runs if r[1] - r[0] < SPLIT_S * RATE]
                    if not short or len(runs) == 1:
                        break
                    a, b = min(short, key=lambda r: r[1] - r[0])
                    known = np.delete(known, np.arange(a, b))
                if len(runs) < 2:
                    continue
                rows = view.tracks.get(piece[0], np.zeros((0, 4)))
                rows = rows[(rows[:, 0] >= piece[1]) & (rows[:, 0] <= piece[2])]
                # cut half way between the last instant of one player and the first of the next
                edges = [(times[known[a[1] - 1]] + times[known[b[0]]]) / 2 for a, b in zip(runs[:-1], runs[1:])]
                frames = [int(rows[rows[:, 1] <= edge, 0].max()) for edge in edges if (rows[:, 1] <= edge).any()]
                frames = sorted({f for f in frames if piece[1] <= f < piece[2]})
                if not frames:
                    continue
                starts = [piece[1]] + [f + 1 for f in frames]
                ends = frames + [piece[2]]
                index = next(k for k, p in enumerate(pieces) if tuple(p) == piece)
                kind = type(pieces[index])
                pieces[index : index + 1] = [kind((piece[0], a, b)) for a, b in zip(starts, ends)]
                cuts += len(frames)
    return cuts


def _cut(view: View, piece: tuple, start: float, end: float) -> tuple[list[tuple], tuple | None, float]:
    """A piece (track, first frame, last frame) of `view` cut by a span of match time: the parts outside it, the
    part inside (None when the piece is not seen in that span) and how long that part lasts (seconds)."""
    rows = view.tracks.get(piece[0])
    if rows is None:
        return [piece], None, 0.0
    rows = rows[(rows[:, 0] >= piece[1]) & (rows[:, 0] <= piece[2])]
    inside = rows[(rows[:, 1] >= start) & (rows[:, 1] <= end)]
    if not len(inside):
        return [piece], None, 0.0
    first, last = int(inside[0, 0]), int(inside[-1, 0])
    # less than half a second left at an end of the piece goes with the part inside: no crumbs
    if (rows[:, 0] < first).any() and inside[0, 1] - rows[0, 1] < 0.5:
        first = piece[1]
    if (rows[:, 0] > last).any() and rows[-1, 1] - inside[-1, 1] < 0.5:
        last = piece[2]
    outside = [(piece[0], piece[1], first - 1)] if first > piece[1] else []
    outside += [(piece[0], last + 1, piece[2])] if last < piece[2] else []
    return outside, (piece[0], first, last), float(inside[-1, 1] - inside[0, 1])


def settle(views: list[View], fused: list[Fused], times: np.ndarray, log: list | None = None) -> list[tuple]:
    """Two cameras that place one player metres apart (CONFLICT_M) for a while: one of them follows someone else
    under his name. Which one? Not always the further one. But just before and just after they agree on where he
    is (SETTLE_S at most): the camera whose version does not join up with that (he would have to go faster than
    BRIDGE_SPEED) is the one that is wrong. What it had of him over that stretch is taken from him (the piece
    cut there when it goes on) and returned as (camera, piece, team), for `repair` to give to whoever the other
    cameras see there.
    When that does not tell (both versions join up, or neither, or the cameras agreed neither before nor after:
    the start of the match, a player one camera then loses), the other players do: a camera that places him where
    the other camera sees someone else (alone, most of that time: MOVE_SHARE) is contradicted twice by it, on who
    is there and on where he is. If only one of the two cameras is, it is the one that is wrong. Both, or
    neither: nothing is touched, and `positions` keeps the nearer camera, as before.
    Before all that, the owner: when he named the piece one of the two cameras follows over that stretch as this
    very player (names.yaml), and not the other camera's, the other camera is the one that is wrong (30 Nov match:
    two players in bibs swapped by the nearer camera when they crossed; the owner had named one of them in the
    other camera six seconds later, and the fusion still believed the nearer one)."""
    by_camera = {v.camera: v for v in views}
    freed = []
    reach = int(SETTLE_S * RATE)
    everyone = {
        v.camera: np.stack([sample(v.path(g.pieces.get(v.camera, [])), times) for g in fused], axis=1) for v in views
    }
    index = {g.id: k for k, g in enumerate(fused)}
    for f in fused:
        cams = [c for c, p in f.pieces.items() if p and c in by_camera]
        for n, ca in enumerate(cams):
            for cb in cams[n + 1 :]:
                seen = {c: sample(by_camera[c].path(f.pieces[c]), times) for c in (ca, cb)}
                gap = np.linalg.norm(seen[ca] - seen[cb], axis=1)  # NaN when one of them does not see him
                with np.errstate(invalid="ignore"):
                    apart, agreed = gap > CONFLICT_M, gap <= NEAR_M
                bad = np.flatnonzero(apart)
                if not len(bad):
                    continue
                middle = (seen[ca] + seen[cb]) / 2
                starts = np.r_[0, np.flatnonzero(np.diff(bad) > 0.5 * RATE) + 1]
                for a, b in zip(starts, np.r_[starts[1:], len(bad)]):
                    first, last = int(bad[a]), int(bad[b - 1])
                    if last - first + 1 < SETTLE_MIN_S * RATE:
                        continue
                    before = next((k for k in range(first - 1, max(first - reach, 0) - 1, -1) if agreed[k]), None)
                    after = next((k for k in range(last + 1, min(last + reach, len(times) - 1) + 1) if agreed[k]), None)
                    wrong = {}
                    for c in (ca, cb):  # does this camera's version join up with where both placed him?
                        wrong[c] = any(
                            anchor is not None
                            and float(np.linalg.norm(seen[c][edge] - middle[anchor]))
                            > 1.0 + BRIDGE_SPEED * abs(edge - anchor) / RATE
                            for anchor, edge in ((before, first), (after, last))
                        )
                    mine = {n for n in f.names.values() if n}
                    told = {
                        c: any(
                            by_camera[c].named(p) & mine
                            for p in f.pieces[c]
                            if _overlaps(by_camera[c].path([p])[:, 0], times[first : last + 1], 0.0)
                        )
                        for c in (ca, cb)
                    }
                    if told[ca] != told[cb]:  # the owner said who that is, in one of the two cameras
                        wrong = {c: not told[c] for c in (ca, cb)}
                    if wrong[ca] == wrong[cb]:  # the other players, then
                        run = bad[a:b]
                        for c, other in ((ca, cb), (cb, ca)):
                            there = alone_together(seen[c][run][:, None], everyone[other][run])[:, 0]
                            wrong[c] = bool(np.mean((there >= 0) & (there != index[f.id])) >= MOVE_SHARE)
                    if wrong[ca] == wrong[cb]:
                        continue
                    camera = ca if wrong[ca] else cb
                    view, kept = by_camera[camera], []
                    for piece in f.pieces[camera]:
                        outside, inside, lasts = _cut(
                            view, tuple(piece), float(times[first]) - 0.5 / RATE, float(times[last]) + 0.5 / RATE
                        )
                        if inside is not None and outside and lasts < 0.3 * (last - first) / RATE:
                            # the edge of a piece that ends or starts there, not the stretch itself: left whole
                            outside, inside = [tuple(piece)], None
                        kept += outside
                        if inside is not None:
                            freed.append((camera, inside, f.team))
                            if log is not None:
                                log.append((camera, inside, f.id, None))
                    f.pieces[camera] = kept
    return freed


def repair(
    views: list[View],
    fused: list[Fused],
    times: np.ndarray,
    alone: list[tuple[str, str]],
    rounds: int = 2,
    log: list | None = None,
    loose: list[tuple] | None = None,
) -> int:
    """Piece by piece, the nearer camera decides: when, on most of the instants another camera sees a piece's
    place (alone) and is nearer to it, that camera sees another fused player there, the piece goes to that player.
    Even to a player of the other team, when it sees him there nearly all along (SHIRT_SHARE, SHIRT_MIN_S): a
    camera that tells the shirts apart badly gives a player of one team to the other, and he would be in two
    places at once. The pieces of players paired with nobody (`alone`) go to whoever another camera sees there,
    near or far. Returns how many pieces moved; `log` gets (camera, piece, from player or None, to player (None:
    taken from its player and given to nobody)) for each move."""
    by_camera = {v.camera: v for v in views}
    orphans = [
        (camera, tuple(p), by_camera[camera].players[pid].get("team"))
        for camera, pid in alone
        for p in by_camera[camera].players[pid]["pieces"]
    ]
    orphans += list(loose or [])  # pieces taken from a player (`settle`): to whoever another camera sees there
    moved = 0
    for _ in range(rounds):
        before = moved
        for view in views:
            others = [v for v in views if v is not view]
            where = {
                v.camera: np.stack([sample(v.path(f.pieces.get(v.camera, [])), times) for f in fused], axis=1)
                for v in others
            }
            owned = [(f, piece, f.team) for f in fused for piece in f.pieces.get(view.camera, [])]
            owned += [(None, piece, team) for camera, piece, team in orphans if camera == view.camera]
            for owner, piece, team in owned:
                if owner is not None:  # a swap earlier in this round may have given it to someone else
                    owner = next((f for f in fused if piece in f.pieces.get(view.camera, [])), None)
                    if owner is None:
                        continue
                elif (view.camera, piece, team) not in orphans:
                    continue
                mine = sample(view.path([piece]), times)
                seen = ~np.isnan(mine[:, 0])
                if seen.sum() < MOVE_MIN_S * RATE:
                    continue
                votes, looked = Counter(), 0
                for other in others:
                    match = alone_together(mine[seen][:, None], where[other.camera][seen])[:, 0]
                    trusted = (match >= 0) & (
                        (
                            np.linalg.norm(mine[seen] - other.position, axis=1)
                            < np.linalg.norm(mine[seen] - view.position, axis=1)
                        )
                        | (owner is None)
                    )
                    looked += int(trusted.sum())
                    votes.update(fused[k].id for k in match[trusted])
                if not votes:
                    continue
                best, n = votes.most_common(1)[0]
                target = next(x for x in fused if x.id == best)
                if target is owner or n < MOVE_MIN_S * RATE or n < MOVE_SHARE * looked:
                    continue
                if owner is not None and view.named(piece) & {name for name in owner.names.values() if name}:
                    continue  # the owner said this piece is this player: the other camera is the one mistaken
                shirt = bool(target.team and team and target.team != team)  # the shirt this camera saw was wrong
                if shirt and (owner is None or n < SHIRT_MIN_S * RATE or n < SHIRT_SHARE * looked):
                    continue
                # this camera swapped the two players: what the target had here at that time goes back to the owner
                span = view.path([piece])[:, 0]
                clash = [
                    p for p in target.pieces.get(view.camera, []) if len(span) and _overlaps(view.path([p])[:, 0], span)
                ]
                if clash and owner is None:
                    continue  # nobody to swap with: the target is already seen here by this camera
                if any(view.named(p) & {name for name in target.names.values() if name} for p in clash):
                    continue  # ...in a piece the owner named as him: it is the other camera that swapped them
                if clash and shirt:
                    # not this player's piece, but the other one is already followed here: it is nobody's
                    owner.pieces[view.camera].remove(piece)
                    moved += 1
                    if log is not None:
                        log.append((view.camera, piece, owner.id, None))
                    continue
                if owner is None:
                    orphans.remove((view.camera, piece, team))
                else:
                    owner.pieces[view.camera].remove(piece)
                    owner.pieces[view.camera] += clash
                target.pieces[view.camera] = [p for p in target.pieces.get(view.camera, []) if p not in clash]
                target.pieces[view.camera].append(piece)
                moved += 1
                if log is not None:
                    log.append((view.camera, piece, owner.id if owner else None, target.id))
        if moved == before:
            break
    return moved


def positions(views: list[View], fused: list[Fused], times: np.ndarray) -> tuple[dict[str, np.ndarray], dict, dict]:
    """Each fused player's position at each time: from every camera that sees them, each trusted for what it
    knows (`merged`); when cameras disagree by more than CONFLICT_M, the nearer one only, the same one for as long
    as they disagree (the nearer on average over that stretch: taken instant by instant, a player half way between
    two cameras would jump from one version to the other). Returns id -> (T, 2), the cameras that saw each player
    at each time, and counts."""
    by_camera = {v.camera: v for v in views}
    out, cams, counts = {}, {}, Counter()
    for f in fused:
        seen = [(c, sample(by_camera[c].path(p), times), by_camera[c].position) for c, p in f.pieces.items() if p]
        result = np.full((len(times), 2), np.nan)
        who = [""] * len(times)
        if seen:
            pos = np.stack([s for _, s, _ in seen], axis=1)  # (T, C, 2)
            dist = np.stack([np.linalg.norm(s - cam, axis=1) for _, s, cam in seen], axis=1)  # (T, C)
            apart = []  # the instants the cameras disagree
            for t in range(len(times)):
                ok = ~np.isnan(dist[t])
                if not ok.any():
                    continue
                p = pos[t][ok]
                names = [c for (c, _, _), k in zip(seen, ok) if k]
                counts["seen"] += 1
                if len(p) == 1:
                    result[t], who[t] = p[0], names[0]
                    counts["one camera"] += 1
                elif np.max(np.linalg.norm(p[:, None] - p[None], axis=2)) > CONFLICT_M:
                    apart.append(t)
                    counts["conflict"] += 1
                else:
                    cameras = np.array([cam for (_, _, cam), k in zip(seen, ok) if k])
                    result[t], who[t] = merged(p, cameras), "+".join(names)
                    counts["several cameras"] += 1
            apart = np.array(apart, int)
            starts = np.r_[0, np.flatnonzero(np.diff(apart) > 0.5 * RATE) + 1] if len(apart) else []
            for a, b in zip(starts, np.r_[starts[1:], len(apart)]):
                run = apart[a:b]
                far = np.where(np.isnan(dist[run]), 0.0, dist[run]).sum(axis=0) / np.maximum(
                    (~np.isnan(dist[run])).sum(axis=0), 1
                )
                far[(~np.isnan(dist[run])).sum(axis=0) == 0] = np.inf
                near = int(np.argmin(far))  # the nearer camera over the stretch
                for t in run:
                    k = near if not np.isnan(dist[t, near]) else int(np.nanargmin(dist[t]))
                    result[t], who[t] = pos[t, k], seen[k][0]
        out[f.id], cams[f.id] = result, who
    return out, cams, dict(counts)


def mend(path: np.ndarray) -> np.ndarray:
    """A player's positions (T, 2), NaN when unseen, without the stretches he cannot have been at: he jumps
    further than he can run (BRIDGE_SPEED, 1 m of slack), jumps again MEND_S later at most, and is then within
    reach of where he was before the first jump. A track born on a player half hidden behind another puts him
    metres too far for a second or two (the bottom of his box is his waist): the stretch between the two jumps
    is taken out, `bridge` then draws him straight through. A jump he does not come back from stays: the
    identity went to someone else, and that must show."""
    out = path.copy()
    known = np.flatnonzero(~np.isnan(out[:, 0]))
    if len(known) < 3:
        return out

    def within_reach(a: int, b: int) -> bool:
        return float(np.linalg.norm(out[b] - out[a])) <= 1.0 + BRIDGE_SPEED * (b - a) / RATE

    jumps = [int(j) for j in range(len(known) - 1) if not within_reach(known[j], known[j + 1])]
    n = 0
    while n < len(jumps):
        before = known[jumps[n]]
        back = next(
            (
                k
                for k in range(n + 1, len(jumps))
                if known[jumps[k] + 1] - before <= MEND_S * RATE and within_reach(before, known[jumps[k] + 1])
            ),
            None,
        )
        if back is None:
            n += 1
            continue
        out[known[jumps[n] + 1 : jumps[back] + 1]] = np.nan
        n = back + 1
    return out


def steady(path: np.ndarray) -> np.ndarray:
    """A player's positions (T, 2), NaN when unseen, made steadier: a position far from the median of its
    neighbours (STEADY_S) is replaced, then a gaussian average (SMOOTH_S), centred (no delay). Holes stay holes.
    On a 53-minute match, 5 % of the steps were faster than 10 m/s before (dots shaking on the top view)."""
    import warnings

    from numpy.lib.stride_tricks import sliding_window_view

    ok = ~np.isnan(path[:, 0])
    if ok.sum() < 3:
        return path
    half = max(1, int(STEADY_S * RATE / 2))
    windows = sliding_window_view(
        np.pad(path, ((half, half), (0, 0)), constant_values=np.nan), 2 * half + 1, axis=0
    )  # (T, 2, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # windows with nobody seen
        median = np.nanmedian(windows, axis=2)
    count = (~np.isnan(windows[:, 0, :])).sum(axis=1)
    slip = ok & (count >= 3) & (np.linalg.norm(path - median, axis=1) > SLIP_M)
    sigma = SMOOTH_S * RATE
    radius = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    good = ok & ~slip
    # a jump that lasts (the identity went to someone else, or came back) is not smoothed into a run: each stretch
    # between two jumps is smoothed on its own, the jump stays a jump (and `stats` leaves it out of the speeds)
    kept = np.flatnonzero(good)
    jumps = kept[1:][np.linalg.norm(np.diff(path[kept], axis=0), axis=1) > SLIP_M + 10.0 / RATE * np.diff(kept)]
    out = np.full_like(path, np.nan)
    for a, b in zip(np.r_[0, jumps], np.r_[jumps, len(path)]):
        weight = good[a:b].astype(float)
        if not weight.any():
            continue
        total = np.convolve(weight, kernel, "full")[radius : radius + b - a]  # centred, any length
        for j in range(2):
            summed = np.convolve(np.where(weight > 0, path[a:b, j], 0.0), kernel, "full")[radius : radius + b - a]
            out[a:b, j] = np.where(ok[a:b] & (total > 1e-6), summed / np.maximum(total, 1e-9), np.nan)
    return out


def goalkeepers_by_goal(
    fused: list["Fused"], where: dict, ball: np.ndarray | None, length_m: float, width_m: float, team_of=None, game=None
) -> list[tuple[str, str | None, str]]:
    """A player who stands in a goal zone most of the time (KEEPER_SHARE) is a goalkeeper, of the team that defends
    that goal: a goalkeeper often wears no bib (or another shirt) and the colours put him in the other team. A
    goalkeeper found before on a pitch where goalkeepers stay in goal (teams.py: the goalkeeper of one end) gets the
    team of the goal he keeps as soon as he is seen KEEPER_MIN_S in a goal zone. Which goal each team defends comes
    from the outfield players and the kick-offs (events.team_sides). A player named
    after someone of the match file keeps that person's team (`team_of(name)`): the owner knows better. `game`: the
    game played (formats.Format: its goal zone; None: five-a-side). Returns the players moved: (id, team by colour,
    team by goal)."""
    from .events import DEFINITIONS, in_goal_zone, team_sides

    if not fused:
        return []
    d = game.event_definitions(DEFINITIONS) if game else DEFINITIONS
    players = np.stack([where[f.id] for f in fused])
    sides = team_sides(players, [f.team for f in fused], ball, length_m, width_m, d)
    if len(sides) != 2:
        return []
    zone = in_goal_zone(players, length_m, width_m, d)
    in_goal = bool(game and game.play.keeper_reach)  # goalkeepers who stay in goal: found before, by teams.py
    moved = []
    for k, f in enumerate(fused):
        seen = ~np.isnan(players[k, :, 0])
        inside = np.flatnonzero(zone[k] & seen)
        if in_goal and f.role == "goalkeeper":  # found keeping goal before: only his team is to tell
            if len(inside) < KEEPER_MIN_S * RATE:
                continue
        elif seen.sum() < 60 * RATE or len(inside) < KEEPER_SHARE * seen.sum():
            continue
        goal_x = np.where(players[k, inside, 0] < length_m / 2, 0.0, length_m)
        team = max(sides, key=lambda t: int((sides[t][inside] == goal_x).sum()))
        f.role = "goalkeeper"
        if team_of and f.name and team_of(f.name):
            continue
        if team != f.team:
            moved.append((f.id, f.team, team))
            f.team = team
    return moved


def load_balls(folder: Path, calibration, offset_s: float) -> np.ndarray:
    """A camera's ball on the pitch: rows (time, x_m, y_m, conf, height in m), in match time. The ball followed
    through the video (ball.csv, made here from detections.csv when missing or older), placed by ball.lift: where
    the bottom of its box meets the ground when it rolls, along its line of sight at the distance its width tells
    when it flies; and by ball.fly on the flights its path tells, where their fall says. Then four more columns:
    the line of sight to the middle of the box (a unit vector on the pitch, heights upwards), for `cross`, and 1
    when the camera alone places that ball on the pitch (0: only its line of sight is worth something, e.g. a high
    ball the camera places far off the pitch, or one in the air that ball.fly cannot place).
    Without ball.csv, the ball boxes of tracks.csv, on the ground (five columns)."""
    from . import ball as following
    from .ball import blur_px, fly, follow_file, lift, read
    from .drift import FILE, follow
    from .stats import on_pitch

    calibration = follow(calibration, folder)  # the camera may have turned since it was calibrated
    path, detections = folder / "ball.csv", folder / "detections.csv"
    # made again when the detections are newer, or the camera's movement, or the way to follow the ball (ball.py):
    # 3 s for a match
    made_from = [p for p in (detections, folder / FILE, Path(following.__file__)) if p.exists()]
    newer = max(p.stat().st_mtime for p in made_from)
    if detections.exists() and (not path.exists() or path.stat().st_mtime < newer):
        follow_file(detections, path, calibration)
    if path.exists():
        found = read(path)
        if not len(found):
            return np.zeros((0, 5))
        boxes = calibration.still(found[:, 1], found[:, 3:7])  # as the calibration frame would show them
        place, kind = lift(calibration.model, boxes, blur_px(calibration.model, boxes), found[:, 1], found[:, 2])
        place, kind = fly(calibration.model, boxes, found[:, 1], place, kind)  # the flights its path tells
        rolling = (kind == 0) & on_pitch(
            place[:, :2], calibration.length_m, calibration.width_m, BALL_MARGIN_M, calibration.goal_width_m
        )
        flying = (kind == 1) & on_pitch(place[:, :2], calibration.length_m, calibration.width_m, AIR_MARGIN_M)
        alone = rolling | flying
        middle = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
        sight = calibration.model.rays(middle) @ calibration.model.rotation
        sight = sight / np.linalg.norm(sight, axis=1)[:, None]
        sight[:, 2] *= following._up(calibration.model)  # heights count upwards
        keep = (kind >= 0) & np.isfinite(sight).all(axis=1)
        with np.errstate(invalid="ignore"):
            where = np.where(alone[:, None], place[:, :2], np.nan)
        return np.c_[
            found[:, 1] + offset_s, where, found[:, 2], np.where(flying, place[:, 2], 0.0), sight, alone.astype(float)
        ][keep]
    else:
        rows = []
        with (folder / "tracks.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["kind"] == "ball" and float(r["conf"]) >= BALL_CONF:
                    rows.append(
                        (float(r["time"]), (float(r["x1"]) + float(r["x2"])) / 2, float(r["y2"]), float(r["conf"]))
                    )
        rows = np.array(rows, float).reshape(-1, 4)
    if not len(rows):
        return np.zeros((0, 5))
    metres = calibration.to_pitch(rows[:, 1:3], rows[:, 0])
    inside = on_pitch(metres, calibration.length_m, calibration.width_m, BALL_MARGIN_M, calibration.goal_width_m)
    return np.c_[rows[inside, 0] + offset_s, metres[inside], rows[inside, 3], np.zeros(int(inside.sum()))]


def bridge(path: np.ndarray) -> np.ndarray:
    """A player's positions (T, 2) with the short holes filled: unseen for BRIDGE_S at most between two places he
    can run to, he went straight from one to the other."""
    out = path.copy()
    known = np.flatnonzero(~np.isnan(path[:, 0]))
    for a, b in zip(known, known[1:]):
        gap = (b - a) / RATE
        if b - a > 1 and gap <= BRIDGE_S and np.linalg.norm(path[b] - path[a]) <= 1.0 + BRIDGE_SPEED * gap:
            share = (np.arange(a + 1, b) - a)[:, None] / (b - a)
            out[a + 1 : b] = path[a] + (path[b] - path[a]) * share
    return out


def carry(ball: np.ndarray, where: dict[str, np.ndarray]) -> np.ndarray:
    """The ball (T, 2) with the holes a player explains filled: lost at a player's feet and found again at his
    feet (CARRY_MAX_S at most), it stayed with him; lost at one's feet and found at another's soon after
    (UNSEEN_PASS_S), it went straight. Else the hole stays a hole."""
    out = ball.copy()
    if not where:
        return out
    ids = sorted(where)
    paths = np.stack([where[pid] for pid in ids])  # (P, T, 2)
    known = np.flatnonzero(~np.isnan(ball[:, 0]))

    def holder(k):
        with np.errstate(invalid="ignore"):
            gap = np.linalg.norm(paths[:, k] - ball[k], axis=1)
        gap = np.where(np.isnan(gap), np.inf, gap)
        p = int(np.argmin(gap))
        return p if gap[p] <= CARRY_M else None

    for a, b in zip(known, known[1:]):
        if b - a <= 1:
            continue
        gap = (b - a) / RATE
        if gap > CARRY_MAX_S:
            continue
        p, q = holder(a), holder(b)
        if p is None or q is None:
            continue
        share = (np.arange(a + 1, b) - a)[:, None] / (b - a)
        if p == q:
            his = paths[p, a + 1 : b]
            offset = (ball[a] - paths[p, a]) * (1 - share) + (ball[b] - paths[p, b]) * share
            straight = ball[a] + (ball[b] - ball[a]) * share
            out[a + 1 : b] = np.where(np.isnan(his), straight, his + offset)  # him unseen too: a straight line
        elif gap <= UNSEEN_PASS_S:
            out[a + 1 : b] = ball[a] + (ball[b] - ball[a]) * share
    return out


def ball_path(balls: dict[str, np.ndarray], positions_of: dict[str, np.ndarray], times: np.ndarray):
    """The ball at each time (T, 2), NaN when unknown, and the cameras that saw it: `ball_track` without the
    heights."""
    return ball_track(balls, positions_of, times)[:2]


def period(rows: np.ndarray) -> float:
    """Seconds between two frames of the camera these rows (time first) come from."""
    steps = np.diff(np.unique(rows[:, 0])) if len(rows) else np.zeros(0)
    steps = steps[(steps > 1e-4) & (steps < 0.2)]
    return float(np.median(steps)) if len(steps) else 0.04


def crossing(a: np.ndarray, b: np.ndarray, origin_a: np.ndarray, origin_b: np.ndarray, shift: float = 0.0) -> dict:
    """For each sighting of the ball by camera A that camera B has at the same instant: where their two lines of
    sight pass closest. a, b = rows of `load_balls` in time order (line of sight in columns 5 to 7); the cameras
    stand at origin_a, origin_b (x, y, height); `shift` is added to B's times. B's line of sight at A's instant is
    worked out between its frames just before and after, or is that of the one within CROSS_NEAR_S.
    Returns arrays, one entry per such sighting: `row` (index in a), `point` (x, y, height: between the two lines,
    nearer the line of the nearer camera), `gap` (metres between the lines), `sine` (of the angle they cross at),
    `conf` (B's score), `ahead` (False: the lines only meet behind a camera), `before`, `after` (the rows of b
    used; -1 for none)."""
    empty = {
        "row": np.zeros(0, int),
        "point": np.zeros((0, 3)),
        "gap": np.zeros(0),
        "sine": np.zeros(0),
        "conf": np.zeros(0),
        "ahead": np.zeros(0, bool),
        "before": np.zeros(0, int),
        "after": np.zeros(0, int),
    }
    if not len(a) or not len(b) or a.shape[1] < 8 or b.shape[1] < 8:
        return empty
    tb, last = b[:, 0] + shift, len(b) - 1
    after = np.searchsorted(tb, a[:, 0])
    before = after - 1
    t_before = np.where(before >= 0, tb[np.clip(before, 0, last)], -np.inf)
    t_after = np.where(after <= last, tb[np.clip(after, 0, last)], np.inf)
    both = t_after - t_before <= 1.5 * period(b)
    only_before = ~both & (a[:, 0] - t_before <= CROSS_NEAR_S)
    only_after = ~both & ~only_before & (t_after - a[:, 0] <= CROSS_NEAR_S)
    with np.errstate(invalid="ignore"):
        share = np.where(both, (a[:, 0] - t_before) / np.maximum(t_after - t_before, 1e-9), 0.0)
    share = np.where(only_after, 1.0, share)
    use = np.flatnonzero(both | only_before | only_after)
    if not len(use):
        return empty
    i, j, w = np.clip(before, 0, last)[use], np.clip(after, 0, last)[use], share[use]
    there = (1 - w)[:, None] * b[i, 5:8] + w[:, None] * b[j, 5:8]
    there = there / np.linalg.norm(there, axis=1)[:, None]
    here = a[use, 5:8]
    apart = np.asarray(origin_a, float) - np.asarray(origin_b, float)
    cos, d, e = (here * there).sum(axis=1), here @ apart, there @ apart
    sine2 = np.maximum(1 - cos**2, 1e-9)
    along_a, along_b = (cos * e - d) / sine2, (e - cos * d) / sine2
    on_a, on_b = origin_a + along_a[:, None] * here, origin_b + along_b[:, None] * there
    trust_a, trust_b = 1 / np.maximum(along_a, 1.0), 1 / np.maximum(along_b, 1.0)  # the nearer camera aims better
    point = (on_a * trust_a[:, None] + on_b * trust_b[:, None]) / (trust_a + trust_b)[:, None]
    return {
        "row": use,
        "point": point,
        "gap": np.linalg.norm(on_a - on_b, axis=1),
        "sine": np.sqrt(sine2),
        "conf": (1 - w) * b[i, 3] + w * b[j, 3],
        "ahead": (along_a > 0) & (along_b > 0),
        "before": np.where(w < 1, i, -1),
        "after": np.where(w > 0, j, -1),
    }


def _slower_first(balls: dict[str, np.ndarray], a: str, b: str) -> tuple[str, str]:
    """The two cameras, the one with fewer frames a second first: the ball is crossed at its instants, the line of
    sight of the other being worked out between two of its frames."""
    return (a, b) if period(balls[a]) >= period(balls[b]) else (b, a)


def ball_offset(reference: np.ndarray, other: np.ndarray, origin: np.ndarray, origin_other: np.ndarray) -> float:
    """Seconds to add to the times of camera `other` for the two cameras to see the ball at the same place at the
    same time: the shift at which their lines of sight pass closest (a ball at 20 m/s is 20 cm further every
    hundredth of a second). 0.0 when the ball is seen by both too rarely, or when no shift is clearly the best
    (a ball that hardly moves tells nothing)."""
    if not len(reference) or not len(other) or reference.shape[1] < 8 or other.shape[1] < 8:
        return 0.0
    swapped = period(reference) < period(other)  # the lines are crossed at the slower camera's instants
    a, b, origin_a, origin_b = (
        (other, reference, origin_other, origin) if swapped else (reference, other, origin, origin_other)
    )
    shifts = np.arange(-SYNC_REACH_S, SYNC_REACH_S + SYNC_STEP_S / 2, SYNC_STEP_S)
    costs = np.full(len(shifts), np.nan)
    for n, shift in enumerate(shifts):
        found = crossing(a, b, origin_a, origin_b, shift)
        use = found["ahead"] & (found["sine"] >= CROSS_SINE)
        if use.sum() >= SYNC_MIN:
            costs[n] = float(np.minimum(found["gap"][use], 2 * CROSS_GAP_M).mean())
    if np.isnan(costs).any():
        return 0.0
    best = int(np.argmin(costs))
    if best in (0, len(shifts) - 1) or costs.max() - costs[best] < SYNC_GAIN_M:
        return 0.0
    left, mid, right = costs[best - 1 : best + 2]  # the bottom of the parabola through the three
    bend = left - 2 * mid + right
    shift = shifts[best] + (0.5 * (left - right) / bend * SYNC_STEP_S if bend > 1e-12 else 0.0)
    return float(-shift if swapped else shift)  # shifting the reference by s = shifting the other by -s


def cross(balls: dict[str, np.ndarray], origins: dict[str, np.ndarray], length: float, width: float):
    """The ball where the lines of sight of two cameras cross: balls = camera -> rows of `load_balls`, origins =
    camera -> where it stands (x, y, height). Returns the sightings each camera is left with on its own, and a
    list of ((camera, camera), rows (time, x, y, both scores added, height)): the ball seen by both at once, the
    two lines passing within CROSS_GAP_M of each other at an angle (CROSS_SINE), on the pitch and no higher than
    CROSS_HIGH_M. Under AIR_M the ball is on the ground (height 0, as a camera alone says it)."""
    from .ball import AIR_M
    from .stats import on_pitch

    left = {c: np.ones(len(rows), bool) for c, rows in balls.items()}
    crossed = []
    cams = [c for c, rows in balls.items() if len(rows) and rows.shape[1] >= 8 and c in origins]
    for n, one in enumerate(cams):
        for two in cams[n + 1 :]:
            a, b = _slower_first(balls, one, two)
            found = crossing(balls[a], balls[b], origins[a], origins[b])
            point = found["point"]
            good = (
                found["ahead"]
                & (found["gap"] <= CROSS_GAP_M)
                & (found["sine"] >= CROSS_SINE)
                & (point[:, 2] <= CROSS_HIGH_M)
                & (point[:, 2] >= -CROSS_GAP_M)
            )
            good[good] = on_pitch(point[good, :2], length, width, AIR_MARGIN_M)
            if not good.any():
                continue
            rows = found["row"][good]
            height = np.where(point[good, 2] >= AIR_M, point[good, 2], 0.0)
            crossed.append(
                ((a, b), np.c_[balls[a][rows, 0], point[good, :2], balls[a][rows, 3] + found["conf"][good], height])
            )
            left[a][rows] = False  # not counted a second time, each camera on its own
            for used in (found["before"][good], found["after"][good]):
                left[b][used[used >= 0]] = False
    return {c: rows[left[c]] for c, rows in balls.items()}, crossed


def ball_track(
    balls: dict[str, np.ndarray], positions_of: dict[str, np.ndarray], times: np.ndarray, crossed: list | None = None
):
    """The ball at each time (T, 2), NaN when unknown, the cameras that saw it, and its height (T,). balls =
    camera -> rows of load_balls (time, x, y, conf and, when known, height); positions_of = camera -> where the
    camera stands; crossed = the ball placed by two cameras together (`cross`), which counts as a camera standing
    right next to it. Sightings of several cameras within 2 m are one ball (the nearer camera counting more); the
    ball is followed from one instant to the next (no faster than BALL_SPEED), which leaves out balls of
    neighbouring pitches and false detections; a sighting alone in time and far from the others is left out
    (`lone`); holes shorter than BALL_FILL_S are filled in a straight line; in the air its place is averaged
    (`calm`), except where two cameras placed it together."""
    candidates = defaultdict(list)  # instant index -> [(x, y, conf, cameras, distance to the camera, height)]

    def add(row, cameras, far):
        t, x, y, conf = row[:4]
        k = int(round((t - times[0]) * RATE)) if len(times) else 0
        if 0 <= k < len(times) and abs(times[k] - t) <= 0.5 / RATE + 1e-6:
            candidates[k].append(
                (
                    x,
                    y,
                    conf,
                    cameras,
                    far
                    if far is not None
                    else float(np.hypot(x - positions_of[cameras[0]][0], y - positions_of[cameras[0]][1])),
                    float(row[4]) if len(row) > 4 else 0.0,
                )
            )

    for camera, rows in balls.items():
        for row in rows:
            if len(row) < 9 or row[8] > 0:  # a sighting the camera places on the pitch by itself
                add(row, (camera,), None)
    for cameras, rows in crossed or []:
        for row in rows:
            add(row, tuple(cameras), 0.0)
    out = np.full((len(times), 2), np.nan)
    height = np.full(len(times), np.nan)
    seen_by = [""] * len(times)
    exact = np.zeros(len(times), bool)
    last, last_k = None, -(10**9)
    for k in range(len(times)):
        here = candidates.get(k, [])
        if not here:
            continue
        clusters = []  # sightings within 2 m: one ball, nearer cameras weighing more
        for x, y, conf, camera, d, h in sorted(here, key=lambda c: -c[2]):
            for c in clusters:
                if np.hypot(c["x"] - x, c["y"] - y) < 2.0:
                    c["items"].append((x, y, conf, camera, d, h))
                    break
            else:
                clusters.append({"x": x, "y": y, "items": [(x, y, conf, camera, d, h)]})
        for c in clusters:
            # placed by two cameras together: that is where it is, whatever each one says on its own
            told = [item for item in c["items"] if len(item[3]) > 1] or c["items"]
            w = np.array([1 / max(item[4], 3.0) ** 2 for item in told])
            xy = np.array([item[:2] for item in told])
            c["x"], c["y"] = (xy * w[:, None]).sum(axis=0) / w.sum()
            c["h"] = float((np.array([item[5] for item in told]) * w).sum() / w.sum())
            c["cameras"] = sorted({camera for item in c["items"] for camera in item[3]})
            c["score"] = sum(item[2] for item in c["items"]) + 0.5 * (len(c["cameras"]) - 1)
        gap = (k - last_k) / RATE
        if last is not None and gap <= BALL_LOST_S:
            reach = 2.0 + BALL_SPEED * gap
            near = [c for c in clusters if np.hypot(c["x"] - last[0], c["y"] - last[1]) <= reach]
            if not near:
                continue
            best = min(near, key=lambda c: np.hypot(c["x"] - last[0], c["y"] - last[1]))
        else:
            best = max(clusters, key=lambda c: c["score"])
        out[k] = best["x"], best["y"]
        height[k] = best["h"]
        seen_by[k] = "+".join(best["cameras"])
        exact[k] = any(len(item[3]) > 1 for item in best["items"])
        last, last_k = (best["x"], best["y"]), k
    for k in np.flatnonzero(lone(out)):
        out[k], height[k], seen_by[k] = np.nan, np.nan, ""
    out = np.where(exact[:, None], out, calm(out, height))
    known = np.flatnonzero(~np.isnan(out[:, 0]))
    for a, b in zip(known, known[1:]):  # short holes: straight line
        if 1 < b - a <= BALL_FILL_S * RATE:
            for k in range(a + 1, b):
                out[k] = out[a] + (out[b] - out[a]) * (k - a) / (b - a)
                height[k] = height[a] + (height[b] - height[a]) * (k - a) / (b - a)
    return out, seen_by, height


def lone(ball: np.ndarray) -> np.ndarray:
    """(T,) True for the sightings that are not the ball: seen for less than LONE_S, nothing for LONE_GAP_S before
    nor after, and LONE_M or more from where the ball was last and is next (within BALL_LOST_S of each). The
    detector likes a shoe or a hand for an instant; the ball is seen for longer, or near where it was."""
    out = np.zeros(len(ball), bool)
    known = np.flatnonzero(~np.isnan(ball[:, 0]))
    if len(known) < 3:
        return out
    starts = np.r_[0, np.flatnonzero(np.diff(known) > LONE_GAP_S * RATE) + 1]
    ends = np.r_[starts[1:], len(known)]
    for n, (a, b) in enumerate(zip(starts, ends)):
        first, last = known[a], known[b - 1]
        if last - first >= LONE_S * RATE or n == 0 or n == len(starts) - 1:
            continue
        before, after = known[a - 1], known[b]
        if first - before > BALL_LOST_S * RATE or after - last > BALL_LOST_S * RATE:
            continue
        if np.linalg.norm(ball[first] - ball[before]) >= LONE_M and np.linalg.norm(ball[after] - ball[last]) >= LONE_M:
            out[first : last + 1] = True
    return out


def calm(ball: np.ndarray, height: np.ndarray) -> np.ndarray:
    """The ball (T, 2) with its places in the air averaged (gaussian, AIR_CALM_S, centred): a ball in the air is
    placed from its width in pixels, a metre or two off from one instant to the next. Each flight on its own (the
    instants in the air in a row, holes of 0.3 s allowed), with where it left the ground and where it came down
    when they are seen just before and after."""
    from .ball import AIR_M

    out = ball.copy()
    with np.errstate(invalid="ignore"):
        air = np.flatnonzero(~np.isnan(ball[:, 0]) & (height >= AIR_M))
    if not len(air):
        return out
    sigma = AIR_CALM_S * RATE
    starts = np.r_[0, np.flatnonzero(np.diff(air) > 3) + 1]
    for a, b in zip(starts, np.r_[starts[1:], len(air)]):
        run = list(air[a:b])
        ends = [k for k in (run[0] - 1, run[-1] + 1) if 0 <= k < len(ball) and not np.isnan(ball[k, 0])]
        use = np.array(sorted(run + ends))
        for k in run:
            w = np.exp(-0.5 * ((use - k) / sigma) ** 2)
            out[k] = (ball[use] * w[:, None]).sum(axis=0) / w.sum()
    return out


def coast(ball: np.ndarray, where: dict[str, np.ndarray], length_m: float, width_m: float) -> np.ndarray:
    """The ball (T, 2) with the start of each hole filled by where it must be: lost at the feet of a player it
    was going with (CARRY_M), it stays with him (HOLD_S); lost on its way, it goes on in a straight line, slowing
    down (COAST_S, COAST_SLOW), and stops at the boards; lost lying still, it stays there. The ball of the radar no
    longer vanishes the instant the detector misses it, nor jumps: what is filled here names no camera."""
    out = ball.copy()
    known = np.flatnonzero(~np.isnan(ball[:, 0]))
    if len(known) < 2:
        return out
    paths = np.stack([where[pid] for pid in sorted(where)]) if where else np.zeros((0, len(ball), 2))
    ends = known[np.r_[np.diff(known) > 1, True]]  # the last instant before each hole
    for a in ends:
        if a + 1 >= len(ball):
            continue
        hole = int(np.argmax(~np.isnan(ball[a + 1 :, 0]))) if (~np.isnan(ball[a + 1 :, 0])).any() else len(ball) - a - 1
        recent = known[(known >= a - 3) & (known <= a)]
        speed = (ball[a] - ball[recent[0]]) / ((a - recent[0]) / RATE) if len(recent) > 1 else np.zeros(2)
        holder = None
        if len(paths):
            with np.errstate(invalid="ignore"):
                gap = np.linalg.norm(paths[:, a] - ball[a], axis=1)
            gap = np.where(np.isnan(gap), np.inf, gap)
            if gap.min() <= CARRY_M:
                p = int(np.argmin(gap))
                his = (
                    (paths[p, a] - paths[p, max(a - 3, 0)]) * RATE / 3
                    if not np.isnan(paths[p, max(a - 3, 0), 0])
                    else np.zeros(2)
                )
                if np.linalg.norm(speed - his) <= 3.0:
                    holder = p
        if holder is not None:
            n = min(hole, int(HOLD_S * RATE))
            his = paths[holder, a + 1 : a + 1 + n]
            ahead = np.isnan(his[:, 0])
            n = int(np.argmax(ahead)) if ahead.any() else n  # as long as he is seen
            out[a + 1 : a + 1 + n] = his[:n] + (ball[a] - paths[holder, a])
            continue
        n = min(hole, int(COAST_S * RATE))
        if np.linalg.norm(speed) < COAST_MIN:
            out[a + 1 : a + 1 + n] = ball[a]
            continue
        t = np.arange(1, n + 1) / RATE
        gone = (1 - np.exp(-COAST_SLOW * t)) / COAST_SLOW
        ahead = ball[a] + speed * gone[:, None]
        ahead[:, 0] = np.clip(ahead[:, 0], -GOAL_DEPTH_M, length_m + GOAL_DEPTH_M)
        ahead[:, 1] = np.clip(ahead[:, 1], 0.0, width_m)
        out[a + 1 : a + 1 + n] = ahead
    return out


def write_positions(
    path: Path,
    times: np.ndarray,
    fused: list[Fused],
    where: dict,
    cams: dict,
    ball: np.ndarray | None = None,
    ball_cams: list | None = None,
    ball_height: np.ndarray | None = None,
) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for k, t in enumerate(times):
            for p in fused:
                xy = where[p.id][k]
                if not np.isnan(xy[0]):
                    writer.writerow(
                        [
                            t,
                            p.id,
                            p.name or "",
                            p.team or "",
                            round(float(xy[0]), 2),
                            round(float(xy[1]), 2),
                            cams[p.id][k],
                            "",
                        ]
                    )
            if ball is not None and not np.isnan(ball[k, 0]):
                high = None if ball_height is None or np.isnan(ball_height[k]) else round(float(ball_height[k]), 1)
                writer.writerow(
                    [
                        t,
                        BALL,
                        "",
                        "",
                        round(float(ball[k, 0]), 2),
                        round(float(ball[k, 1]), 2),
                        (ball_cams or [""] * len(times))[k],
                        "" if high is None else high,
                    ]
                )
    return path


def unknown_paths(
    views: list[View], run_dir: Path, times: np.ndarray, teams: set[str], fused: list[Fused], where: dict
) -> dict[str, tuple[str, np.ndarray]]:
    """The pieces of track `identify` left out (players.json of each camera, "left_out") that it put in a team:
    {"?<team>.<n>": (team, (T, 2) on the time grid)}. Somebody of that team was there, whoever he is: with a camera
    that follows play from far, those are often the player who has the ball (match of 16 Dec, wide 4K: 161 of the
    193 instants the ball was at someone's feet in the first 30 s), and without them nobody has it, so no pass and
    no shot. Where a player of the team stands within UNKNOWN_NEAR_M, the piece is him seen twice: left out there."""
    out = {}
    mates = defaultdict(list)
    for f in fused:
        if f.team in teams and f.id in where:
            mates[f.team].append(where[f.id])
    for view in views:
        path = run_dir / view.camera / "players.json"
        if not path.exists():
            continue
        left = json.loads(path.read_text(encoding="utf-8")).get("left_out") or []
        for track, first, last, *rest in left:
            team = rest[0] if rest else None
            rows = view.tracks.get(int(track))
            if team not in teams or rows is None:
                continue
            rows = rows[(rows[:, 0] >= first) & (rows[:, 0] <= last)]
            if len(rows) < 2:
                continue
            xy = sample(rows[np.argsort(rows[:, 1])][:, 1:4], times)
            if mates[team]:
                with np.errstate(invalid="ignore"):
                    gaps = np.linalg.norm(np.stack(mates[team]) - xy[None], axis=2)
                    near = np.fmin.reduce(gaps, axis=0) <= UNKNOWN_NEAR_M
                xy[near] = np.nan
            if (~np.isnan(xy[:, 0])).sum() >= 2:
                out[f"{UNKNOWN}{team}.{len(out) + 1}"] = (team, xy)
    return out


def write_unknown(path: Path, times: np.ndarray, unknown: dict[str, tuple[str, np.ndarray]]) -> Path:
    """unknown.csv: the rows of positions.csv for the pieces of unknown_paths (no name, no camera column)."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for pid, (team, xy) in unknown.items():
            for k in np.flatnonzero(~np.isnan(xy[:, 0])):
                writer.writerow([times[k], pid, "", team, round(float(xy[k, 0]), 2), round(float(xy[k, 1]), 2), "", ""])
    return path


def read_positions(path: Path, ball: bool = False) -> dict[str, dict]:
    """positions.csv -> {player: {"name", "team", "rows": (N, 3) time, x, y, "seen": (N,) a camera saw them then
    (False: the position is worked out from the instants around), "several": (N,) several cameras did, "z": (N,)
    height in m, NaN when not told}} (the ball too when asked)."""
    out = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["player"] == BALL and not ball:
                continue
            p = out.setdefault(
                r["player"],
                {"name": r["name"] or None, "team": r["team"] or None, "rows": [], "seen": [], "several": [], "z": []},
            )
            p["rows"].append((float(r["time"]), float(r["x_m"]), float(r["y_m"])))
            p["seen"].append(bool(r.get("cameras")))
            p["several"].append("+" in (r.get("cameras") or ""))
            p["z"].append(float(r["z_m"]) if r.get("z_m") else np.nan)
    for p in out.values():
        p["rows"] = np.array(p["rows"])
        p["seen"] = np.array(p["seen"], bool)
        p["several"] = np.array(p["several"], bool)
        p["z"] = np.array(p["z"], float)
    return out


def mark_goalkeepers(
    fused: list[Fused],
    where: dict,
    times: np.ndarray,
    config,
    length_m: float,
    width_m: float,
    share: float = 0.5,
    game=None,
):
    """A team with a fixed goalkeeper in its own shirt colour: its goalkeeper is the player who spends most of the
    time in a goal zone (more than `share` of the time seen). `game`: the game played (formats.Format: its goal
    zone; None: five-a-side)."""
    from .stats import DEFINITIONS, in_goal

    definitions = game.keeper_definitions(DEFINITIONS) if game else DEFINITIONS
    for team in config.teams:
        mine = [f for f in fused if f.team == team.id]
        if team.goalkeeper != "fixed" or not mine or any(f.role == "goalkeeper" for f in mine):
            continue
        best, best_share = None, share
        for f in mine:
            ok = ~np.isnan(where[f.id][:, 0])
            if ok.sum() < 10:
                continue
            s = float(in_goal(times[ok], where[f.id][ok], length_m, width_m, definitions).mean())
            if s > best_share:
                best, best_share = f, s
        if best is not None:
            best.role = "goalkeeper"


def seen_per_instant(views: list[View], fused: list[Fused], times: np.ndarray, where: dict) -> dict:
    """Players seen at each instant, on average: by each camera alone (its own players), and fused."""
    out = {
        v.camera: sum(int((~np.isnan(sample(v.path(p["pieces"]), times)[:, 0])).sum()) for p in v.players.values())
        / len(times)
        for v in views
    }
    out["fused"] = sum(int((~np.isnan(where[f.id][:, 0])).sum()) for f in fused) / len(times)
    return out


def run(run_dir: Path, config) -> dict:
    """The whole step: every camera of the match file, with its folder run_dir/<camera> (tracks.csv,
    players.json), its calibration and its time offset."""
    from .pitch import Calibration

    views, balls, calibs, origins = [], {}, {}, {}
    for camera in config.cameras:
        if camera.offset_s is None:
            raise ValueError(f"camera {camera.id}: offset_s is unknown (run `football sync`, or set it by hand)")
        calib = Calibration.load(camera.calibration or Path(config.path).parent / "calib" / f"{camera.id}.json")
        calibs[camera.id] = calib
        balls[camera.id] = load_balls(run_dir / camera.id, calib, camera.offset_s)
        origins[camera.id] = np.r_[calib.model.position()[:2], abs(calib.model.position()[2])]  # heights upwards
    # the clocks, lined up with the ball: what each camera's times get on top of the match file's offset
    first = config.cameras[0].id
    sync = {c.id: ball_offset(balls[first], balls[c.id], origins[first], origins[c.id]) for c in config.cameras[1:]}
    for camera in config.cameras:
        late = sync.get(camera.id, 0.0)
        balls[camera.id][:, 0] += late
        views.append(load_view(camera.id, run_dir / camera.id, calibs[camera.id], camera.offset_s + late))
    views.sort(key=lambda v: -sum(len(r) for r in v.tracks.values()))  # the camera that sees most gives the players
    times = grid(views, (config.known.start, config.known.end))
    if not len(times):
        raise ValueError("nothing seen between the start and the end of play (match file, known.start / known.end)")
    bias = depth_bias(views, times)  # the cameras measure each other, then each one is put right
    for view in views:
        if view.camera in bias:
            for rows in view.tracks.values():
                rows[:, 2:4] = pushed(rows[:, 2:4], view.position, bias[view.camera])
                rows[:, 2] = np.clip(rows[:, 2], -GOAL_DEPTH_M, calib.length_m + GOAL_DEPTH_M)
    fused, alone = pair(views, times)
    moves = []
    cuts = split(views, fused, times, alone) if len(views) > 1 else 0
    moved = repair(views, fused, times, alone, log=moves) if len(views) > 1 else 0
    freed, taken = [], 0
    for _ in range(2 if len(views) > 1 else 0):
        # what a camera followed under the wrong name goes to whoever the other cameras see there. Twice: two
        # players swapped by one camera are each "contradicted twice" until one of them is put right
        loose = settle(views, fused, times, log=moves)
        if not loose:
            break
        freed += loose
        taken += len(loose)
        moved += repair(views, fused, times, [], log=moves, loose=freed)
        freed = [
            (camera, piece, team)
            for camera, piece, team in freed
            if not any(piece in f.pieces.get(camera, []) for f in fused)
        ]
    where, cams, counts = positions(views, fused, times)
    counts["depth"] = {camera: [round(a, 3), round(b, 6)] for camera, (a, b) in bias.items()}
    counts["tracks cut"] = cuts
    counts["taken back"] = taken
    shaky = _fast_steps(where)
    where = {pid: bridge(steady(mend(path))) for pid, path in where.items()}
    counts["steps faster than 10 m/s"] = {"before": shaky, "after": _fast_steps(where)}
    alone_balls, crossed = cross(balls, origins, calib.length_m, calib.width_m)
    ball, ball_cams, ball_height = ball_track(alone_balls, {v.camera: v.position for v in views}, times, crossed)
    counts["sync"] = {camera: round(late, 3) for camera, late in sync.items()}
    counts["ball crossed"] = sum("+" in c for c in ball_cams)
    counts["ball seen"] = int((~np.isnan(ball[:, 0])).sum())
    with np.errstate(invalid="ignore"):
        counts["ball in the air"] = int((ball_height >= 0.4).sum())
    ball = carry(ball, where)  # the instants filled name no camera
    ball = coast(ball, where, calib.length_m, calib.width_m)
    from .formats import of as game_of

    game = game_of(config, calib.goal_width_m)
    mark_goalkeepers(fused, where, times, config, calib.length_m, calib.width_m, game=game)
    keepers = goalkeepers_by_goal(fused, where, ball, calib.length_m, calib.width_m, config.team_of, game)
    counts["ball"] = int((~np.isnan(ball[:, 0])).sum())
    counts["ball by camera"] = {
        c: len({int(round(t * RATE)) for t in rows[(rows[:, 8] > 0) if rows.shape[1] > 8 else slice(None), 0]})
        for c, rows in balls.items()
    }
    write_positions(run_dir / "positions.csv", times, fused, where, cams, ball, ball_cams, ball_height)
    unknown = unknown_paths(views, run_dir, times, {t.id for t in config.teams}, fused, where)
    write_unknown(run_dir / "unknown.csv", times, unknown)
    counts["unknown pieces"] = len(unknown)
    offsets = {c.id: round(c.offset_s + sync.get(c.id, 0.0), 3) for c in config.cameras}
    document = {
        "format": "nitofoot.players",
        "version": 1,
        "cameras": [v.camera for v in views],
        "offsets_s": {v.camera: offsets[v.camera] for v in views},
        "players": [
            {
                "id": f.id,
                "name": f.name,
                "number": f.number,
                "team": f.team,
                "role": f.role,
                "paired": f.views,
                "pieces": {c: [list(p) for p in sorted(ps, key=lambda p: p[1])] for c, ps in f.pieces.items()},
            }
            for f in fused
        ],
        "left_alone": [list(a) for a in alone],
        "moved_pieces": moved,
        "moved": [[c, *map(int, p), a, b] for c, p, a, b in moves],
        "counts": counts,
        "goalkeepers_moved": [list(k) for k in keepers],
    }
    (run_dir / "players.json").write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    names = defaultdict(set)
    for f in fused:
        names[f.id].update(n for n in f.names.values() if n)
    return {
        "fused": fused,
        "alone": alone,
        "moved": moved,
        "counts": counts,
        "times": times,
        "where": where,
        "seen": seen_per_instant(views, fused, times, where),
        "views": views,
        "keepers": keepers,
        "name_conflicts": {k: v for k, v in names.items() if len(v) > 1},
    }


def _fast_steps(where: dict) -> float:
    """Share of the steps from one instant to the next faster than 10 m/s (impossible: shaking or swaps)."""
    fast = total = 0
    for path in where.values():
        step = np.linalg.norm(np.diff(path, axis=0), axis=1)
        step = step[~np.isnan(step)]
        fast, total = fast + int((step > 10.0 / RATE).sum()), total + len(step)
    return round(fast / total, 4) if total else 0.0
