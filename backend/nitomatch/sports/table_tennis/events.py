"""From the ball's path to the rallies: who served, every stroke with where it landed, who won the point and how.

The laws leave little to guess once the bounces are read: whoever hit the last ball that bounced on the opponent's half
won the rally, whatever came next (a ball in the net, out, or not touched at all). What is left is how sure that last
bounce is, and what the loser did with the ball (ending.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import arcs as arcmod
from . import ball as ballmod
from . import ending, let, reading, ready
from .going import LIVELY, Going
from .reading import BOUNCE, HIT, SERVE, SERVED, Chain, Event, Eye
from .table import BALL_R, LENGTH, NET_Y, WIDTH

JOIN_S = 0.25  # stretches of video read this close are one
FOLLOWED = 3  # strokes seen after one that nobody saw, for the rally to have gone on
GLUE_S = 1.6  # two chains this close are one rally, unless the second one starts with a serve
HIDDEN_S = 4.0  # ... and this close, when a player hid the ball and nobody stopped playing in between
HIDING = 0.45  # of the table, for a second: a player stood in front of it, and may have hidden the ball
SERVE_WORTH = 0.6  # what a serve explains better than any other stroke, at least, when the players never stopped
PACE_S = 0.55  # between two strokes, in a rally too short to tell its own
NEXT_S = 0.6  # what is seen this long before a serve is about the next point
ALONE, READ = 0.5, 0.2  # what the judge of the endings is worth, and the last bounce read, in log odds
GUESSED = 0.5  # how good the events of an ending are
HOW = {ending.BACK_NET: "net", ending.NET: "net", ending.BACK_OUT: "out", ending.OUT: "out"}
# around the table, where a ball seen is surely ours: (metres past the end lines, past the side lines, how high)
AROUND = ((0.5, 0.4, 1.2), (2.2, 0.4, 0.6))
FASTEST_WAYS = (14.0, 34.0, 14.0)  # m/s the ball may do across the table, along it, and up or down
CELL = 16  # pixels, of the map of the places where another table's ball is seen
STILL_S = 12.0  # a mark is on one spot this long before and after
ENOUGH = 6.0  # frames there before it counts
FADE_M = 0.8  # it is less and less so this far beyond


@dataclass
class Stretch:
    """A part of the video read frame by frame, without a cut: the ball's track from frame f0."""

    f0: int
    f1: int
    track: ballmod.Track


@dataclass
class Rally:
    events: list[Event]
    score: float
    server: int | None = None  # the end the serve came from
    server_sure: float = 0.5
    winner: int | None = None  # the end that won it
    how: str | None = None
    sure: float = 0.5  # of the winner
    stretch: int = 0
    let: float = 1.0  # how many times likelier than usual it is that the serve was played again (let.py)

    @property
    def f0(self) -> float:
        return self.events[0].f

    @property
    def f1(self) -> float:
        return self.events[-1].f

    @property
    def strokes(self) -> list[int]:
        return _strokes(self.events)


def _strokes(ev: list[Event]) -> list[int]:
    return [i for i, e in enumerate(ev) if e.kind in (SERVE, HIT)]


def parts(read: np.ndarray, cuts, fps: float) -> list[tuple[int, int]]:
    """The frames read one by one, by stretch: joined over short holes, split at the cuts."""
    edge = np.flatnonzero(np.diff(np.r_[0, read.astype(int), 0]))
    regs: list[list[int]] = []
    cuts = [int(c) for c in cuts]
    for a, b in zip(edge[::2], edge[1::2]):
        if regs and a - regs[-1][1] <= JOIN_S * fps and not any(regs[-1][1] - 1 <= c <= a + 1 for c in cuts):
            regs[-1][1] = int(b)
        else:
            regs.append([int(a), int(b)])
    out = []
    for a, b in regs:
        inside = [c for c in cuts if a < c < b]
        out += [(u, v) for u, v in zip([a, *inside], [*inside, b]) if v - u > 0.3 * fps]
    return out


def ours(cands: list[np.ndarray], cam) -> list[np.ndarray]:
    """How likely each candidate is this table's ball, by where it is seen: 1 over the table and around it, less and
    less further off. In a hall the next table's ball is as bright as ours, and in the picture as soon as ours hides."""
    eye = Eye(cam)
    box = np.array(
        [[x, y, z] for dy, dx, h in AROUND for x in (-dx, WIDTH + dx) for y in (-dy, LENGTH + dy) for z in (-0.1, h)]
    )
    box = box[(box @ eye.P[2, :3] + eye.P[2, 3]) > 0.5]
    hull = cv2.convexHull(eye.project(box).astype(np.float32))[:, 0].astype(float)
    if cv2.contourArea(hull.astype(np.float32), oriented=True) < 0:
        hull = hull[::-1]
    side = np.roll(hull, -1, axis=0) - hull
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    metre = eye.scale(np.array([WIDTH / 2, NET_Y, 0.0]))
    out = []
    for c in cands:
        d = c[:, None, :2] - hull[None]
        off = (d[..., 0] * side[None, :, 1] - d[..., 1] * side[None, :, 0]).max(axis=1) / metre
        out.append(np.clip(1.0 - off / FADE_M, 0.0, 1.0))
    return out


def limits(cam, fps: float) -> np.ndarray:
    """(places, 3, 2): how far the picture of the ball may go between two frames, near one end, the net and the other
    end. All it can do is a hexagon, the sum of what it does along the three ways of the table: each pair of sides is
    given by its normal, over its distance."""
    eye = Eye(cam)
    out = []
    for y in (-0.5, NET_Y, LENGTH + 0.5):
        p = np.array([WIDTH / 2, y, 0.3])
        ways = np.array([eye.project(p + 0.1 * e) - eye.project(p - 0.1 * e) for e in np.eye(3)]) / 0.2
        ways *= np.array(FASTEST_WAYS)[:, None] / fps
        rows = []
        for w in ways:
            n = np.array([-w[1], w[0]])
            rows.append(n / max(float(np.abs(ways @ n).sum()), 1e-9))
        out.append(rows)
    return np.array(out)


def islands(tr: ballmod.Track, fps: float, reach: float) -> list[np.ndarray]:
    """The frames seen, by run of one ball: cut at the holes, and at the leaps no ball does before slowing down."""
    fs = np.flatnonzero(tr.seen)
    if len(fs) < 2:
        return [fs] if len(fs) else []
    gap = np.diff(fs)
    v = np.linalg.norm(np.diff(tr.xy[fs], axis=0), axis=1) / gap
    calm = np.minimum(np.r_[np.inf, v[:-1]], np.r_[v[1:], np.inf])
    return np.split(fs, np.flatnonzero((gap > 0.2 * fps) | ((v > 0.25 * reach) & (v > 3.0 * calm))) + 1)


def elsewhere(stretches: list[Stretch], cam, size: tuple[int, int], fps: float, reach: float) -> np.ndarray:
    """(rows, columns) of `CELL` pixels, 0..1: how likely a ball seen there is ours, learnt from the whole video, whose
    pictures are of this `size`. A run that bounces beside our table, and never on it, is another table's ball; it comes back to the same places."""
    eye = Eye(cam)
    ours_n, others_n = np.zeros((2, size[1] // CELL + 1, size[0] // CELL + 1))
    for s in stretches:
        tr = s.track
        brks, _ = arcmod.breaks(tr, fps, 1.4 * reach)
        off = [(b.f, d) for b in brks if (d := _bounced_off(b, eye)) is not None]
        for run in islands(tr, fps, reach):
            at = [d for f, d in off if run[0] <= f <= run[-1]]
            home, away = sum(d < 0.05 for d in at), sum(d > 0.3 for d in at)
            if home == away:
                continue
            c, r = (tr.xy[run] // CELL).astype(int).T
            ok = (c >= 0) & (r >= 0) & (c < ours_n.shape[1]) & (r < ours_n.shape[0])
            np.add.at(ours_n if home > away else others_n, (r[ok], c[ok]), 1.0)
    ours_n, others_n = (cv2.GaussianBlur(n, (0, 0), 1.0) for n in (ours_n, others_n))
    return (ours_n + ENOUGH) / (ours_n + others_n + ENOUGH)


def _bounced_off(b: arcmod.Break, eye: Eye) -> float | None:
    """How far beside our table (metres, 0: on it) the ball bounces at this break, None if it is no plain bounce: it
    came down, goes up, and keeps its way."""
    q = eye.on_plane(b.xy, BALL_R)
    if q is None or not np.isfinite(b.va[0]) or not np.isfinite(b.vb[0]):
        return None
    up = eye.project(q + [0, 0, 0.1]) - eye.project(q)
    up = up / max(float(np.linalg.norm(up)), 1e-6)
    aside = np.array([-up[1], up[0]])
    if b.vb @ up > -1.5 or b.va @ up < 1.5:
        return None
    if abs((b.va - b.vb) @ aside) > 0.5 * abs(b.vb @ aside) + 1.5:
        return None
    return float(np.hypot(max(-q[0], q[0] - WIDTH, 0.0), max(-q[1], q[1] - LENGTH, 0.0)))


def follow_ball(seen, cam, reach: float) -> tuple[list[Stretch], np.ndarray]:
    """The ball by stretch of video, twice: the first time tells where another table's ball shows up. That map comes
    second (`elsewhere`)."""
    fps, far = seen.fps, limits(cam, seen.fps)
    cands = [(a, b, ballmod.drop_static(seen.ball[a:b], fps)) for a, b in parts(seen.read, seen.cuts, fps)]
    near = [ours(c, cam) for _, _, c in cands]
    out = [Stretch(a, b, ballmod.link(c, fps, reach, w, far)) for (a, b, c), w in zip(cands, near)]
    zone = elsewhere(out, cam, (seen.width, seen.height), fps, reach)
    if zone.min() > 0.5:
        return out, zone
    for i, ((a, b, c), w) in enumerate(zip(cands, near)):
        cells = [(k[:, :2] // CELL).astype(int) for k in c]
        z = [zone[k[:, 1].clip(0, zone.shape[0] - 1), k[:, 0].clip(0, zone.shape[1] - 1)] for k in cells]
        out[i] = Stretch(a, b, ballmod.link(c, fps, reach, [u * v for u, v in zip(w, z)], far))
    return out, zone


def around(ball: list[np.ndarray], f0: int, f1: int, lo: int, hi: int, fps: float, cam, zone) -> list[np.ndarray]:
    """The candidates of the frames f0..f1, each weighed by how likely it is ours; frames outside lo..hi are empty.
    Marks that never move are left out, but not a ball that lies on the table for a while."""
    empty = np.zeros((0, 3), np.float32)
    got = [np.asarray(ball[f][:, :3], np.float32) if lo <= f < hi and len(ball[f]) else empty for f in range(f0, f1)]
    some = range(max(lo, f0 - int(STILL_S * fps)), min(hi, f1 + int(STILL_S * fps)), max(1, round(fps / 6)))
    looks = [ball[f][:, :2] for f in some if len(ball[f])]
    out = []
    for c, w in zip(got, ours(got, cam)):
        if len(c) and looks:
            still = np.array([[np.abs(k - p).max(axis=1).min() < 3.0 for k in looks] for p in c[:, :2]]).mean(axis=1)
            cell = (c[:, :2] // CELL).astype(int)
            near = zone[cell[:, 1].clip(0, zone.shape[0] - 1), cell[:, 0].clip(0, zone.shape[1] - 1)]
            c = np.c_[c[:, :2], c[:, 2] * w * near][still < 0.35]
        out.append(c)
    return out


def rallies(stretches: list[Stretch], zone, ball, players, cam, fps: float, reach: float) -> list[Rally]:
    """Every rally of the video, in time order. `ball`: the candidates of every frame, `zone`: where ours is seen."""
    out: list[Rally] = []
    eye = Eye(cam)
    chains = [reading.read(s.track, players, cam, fps, reach, s.f0) for s in stretches]
    long = [(c.f0, c.f1) for of in chains for c in of if len(_strokes(c.events)) >= ready.LONG]
    going = Going(players, cam, fps, long)
    for k, s in enumerate(stretches):
        got: list[Rally] = []
        for c in chains[k]:
            if got and _same(got[-1], c, fps):
                got[-1].events += _bridge(got[-1].events[-1], c.events[0]) + c.events
                got[-1].score += c.score
                continue
            more = _went_on(got[-1], c, going, s, players, cam, fps, reach) if got else None
            if more is not None:
                got[-1].events = _hidden_play(got[-1].events, list(more.events), players, eye, fps)
                got[-1].score += more.score
            else:
                got.append(Rally(list(c.events), c.score, stretch=k))
        for r in got:
            r.events = _until_dead(r.events)
        for r, after in zip(got, [*got[1:], None]):
            until = s.f1 / fps if after is None else after.f0 / fps - NEXT_S
            finish(r, max(until, r.f1 / fps + 0.3), ball, s, zone, players, eye, cam, fps)
            r.let = let.doubt(r.events, s.track, s.f0, going, eye, fps)
        out += got
    return ready.played(out, players, cam, fps)


def _same(r: Rally, c: Chain, fps: float) -> bool:
    return c.f0 - r.f1 <= GLUE_S * fps and c.events[0].kind not in (SERVE, SERVED)


def _went_on(r: Rally, c: Chain, going: Going, s: Stretch, players, cam, fps: float, reach: float) -> Chain | None:
    """`c` when it is the same point as `r` although the ball was lost for a while: a player stood in front of it, none
    of them stopped, and no serve opens it. None when it is another point."""
    if c.f0 - r.f1 > HIDDEN_S * fps or not going.through(r.f1, c.f0) or going.hiding(r.f1, c.f0) < HIDING:
        return None
    if c.events[0].kind not in (SERVE, SERVED):
        return c
    if not going.through(r.f1, c.f0, LIVELY):
        return None
    # a ball that comes back in sight looks like a serve now and then: is it as good without one?
    a, b = max(s.f0, int(c.f0 - 0.1 * fps)), min(s.f1, int(c.f1 + 0.5 * fps))
    t = s.track
    seen = ballmod.Track(t.xy[a - s.f0 : b - s.f0], t.seen[a - s.f0 : b - s.f0], t.score[a - s.f0 : b - s.f0])
    other = max(reading.read(seen, players, cam, fps, reach, a, serves=False), key=lambda x: x.score, default=None)
    return other if other is not None and c.score - other.score < SERVE_WORTH else None


def _hidden_play(before: list[Event], after: list[Event], players, eye: Eye, fps: float) -> list[Event]:
    """The events of a point whose ball was hidden for a while, with as many strokes in the hole as its pace asks: each
    from where its player stood, each bounce in the middle of its half."""
    at = [[ev[i].f for i in _strokes(ev)] for ev in (before, after)]
    steps = np.concatenate([np.diff(f) for f in at])
    pace = float(np.median(steps)) if len(steps) else PACE_S * fps
    a, b = before[-1], after[0]
    least = len(_bridge(a, b))
    # a stroke and its bounce are one step of the pace; the ball comes back to the same end every other stroke
    more = max(0, round(((b.f - a.f) / pace - (least + 1) / 2) / 2))
    unseen = _bridge(a, b, more)
    for e in unseen:
        e.played = True
        near = players.near(players.slots(e.end)[0], int(round(e.f))) if e.kind == HIT else None
        if near is not None:
            e.p = np.array([*near, 0.2])
        elif e.kind == HIT:
            e.p = np.array([WIDTH / 2, -0.4 if e.end == 0 else LENGTH + 0.4, 0.2])
        else:
            e.p = np.array([WIDTH / 2, (0.5 if e.end == 0 else 1.5) * NET_Y, BALL_R])
        e.xy = eye.project(e.p)
    return before + unseen + after


def _until_dead(ev: list[Event]) -> list[Event]:
    """The events up to a stroke nobody saw that hardly any follows: the ball was dead, and is given back."""
    for i in range(len(ev) - 1, 1, -1):
        if ev[i].played:  # the players went on: the ball was not dead
            continue
        if ev[i].kind == HIT and ev[i].hidden and sum(e.kind == HIT and not e.hidden for e in ev[i:]) < FOLLOWED:
            ev = ev[:i]
    return ev


def _bridge(a: Event, b: Event, more: int = 0) -> list[Event]:
    """The events nobody saw between two chains of one rally, as the laws put them. `more`: how many times the ball
    went to the other end and back on top of the least it takes."""
    out: list[Event] = []
    kind, end = a.kind, a.end
    for _ in range(4 + 4 * more):
        kind, end = {BOUNCE: (HIT, end), SERVE: (SERVED, end)}.get(kind, (BOUNCE, 1 - end))
        if kind == b.kind and end == b.end:
            if not more:
                break
            more -= 1
        out.append(Event(0.0, kind, end, (a.p + b.p) / 2, (a.xy + b.xy) / 2, hidden=True))
    else:
        return []
    for i, e in enumerate(out):
        e.f = a.f + (b.f - a.f) * (i + 1) / (len(out) + 1)
    return out


def finish(r: Rally, until: float, ball, s: Stretch, zone, players, eye: Eye, cam, fps: float) -> None:
    """Who served, who won, and how. The last bounce read says it by itself, but it is also the worst seen: every way
    the point may have ended from there is tried against the ball seen until `until` (seconds)."""
    ev = r.events
    first = ev[0]
    if first.kind in (SERVE, SERVED):
        r.server = first.end
        r.server_sure = 0.95 if first.kind == SERVE and len(ev) > 2 and not ev[1].hidden else 0.85
    last = max((i for i, e in enumerate(ev) if e.kind == BOUNCE), default=None)
    if last is None:
        if first.kind == SERVE and len(ev) >= 2:
            r.winner, r.how, r.sure = 1 - first.end, "serve_fault", 0.6
        return
    b = ev[last]
    r.winner, r.how, r.sure = 1 - b.end, "winner", 0.6
    got = None
    if last:
        a = ev[last - 1]
        f0, f1 = int(a.f), int(b.f + (ending.LOOK_S + 0.1) * fps) + 1
        near = around(ball, f0, f1, s.f0, s.f1, fps, cam, zone)
        got = ending.judge(near, f0, a.f / fps, a.p, b.f / fps, b.p, until, players, eye, fps)
    if got is None:
        del ev[last + 1 :]
        return
    odds = ALONE * np.log(got.lost / (1.0 - got.lost)) + READ
    lost = 1.0 / (1.0 + np.exp(-odds))  # by the player at the last bounce read
    if (lost > 0.5) != (got.lost > 0.5):
        got = got.other
    r.winner = 1 - b.end if lost > 0.5 else b.end
    r.sure = float(max(lost, 1.0 - lost))
    r.how = HOW.get(got.way, "winner")
    if got.way in (ending.NET, ending.OUT):  # that bounce was none
        del ev[last:]
        if ev[-1].kind in (SERVE, SERVED):
            r.how = "serve_fault"
        return
    stroke = ev[last + 1] if len(ev) > last + 1 else None
    del ev[last + 1 :]
    if got.way == ending.KEPT:
        return
    t, p = got.hit
    if stroke is None or got.way == ending.BACK_IN:
        stroke = Event(t * fps, HIT, b.end, p, eye.project(p), GUESSED)
    ev.append(stroke)
    if got.way == ending.BACK_IN:
        t, p = got.land
        ev.append(Event(t * fps, BOUNCE, 1 - b.end, p, eye.project(p), GUESSED))


def reach_px(cam, fps: float) -> float:
    """How far, in pixels, the ball may go between two frames (a smash at 30 m/s, seen from the side)."""
    eye = Eye(cam)
    near = max(eye.scale(np.array([WIDTH / 2, y, 0.2])) for y in (-0.5, LENGTH / 2, LENGTH + 0.5))
    return 30.0 / fps * near
