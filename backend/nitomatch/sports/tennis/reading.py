"""The hits, the bounces and the ball in the net, read together from the ball's path.

The ball's picture path is a chain of smooth curves; it breaks where the ball bounces, is hit, or is stopped by the
net. What each break is cannot be told alone: the reading is the chain of events that explains the path best, under
the grammar of a rally (dynamic programming, `read_chain`):

  * a hit by one end, then a bounce in the other half, then a hit by that end (or a volley: no bounce between);
  * a bounce, a second bounce or the net ends the rally;
  * between two events the ball flies. The two events say where the ball was in 3D: at the hitter's distance from
    the camera for a hit, on the ground for a bounce. Gravity and air drag leave one flight between two points in a
    given time: it is projected to the picture and compared with the ball seen there. A bounce taken for a hit, or
    the next court's ball, gives a flight that does not fit;
  * breaks left unexplained and moments when the ball is not seen cost something.

Read once from the picture alone, the hits tell how late the sound is (sound.py); the second reading then also hears
them: a hit without its sound is less likely, one hidden in a hole of the track is put where it is heard, and every
contact is timed by its sound, to 20 ms instead of 100.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import ball as ballmod
from .court import PADEL, LENGTH, NET_Y, WIDTH, Court
from .players import cuts
from .sound import Sound, delay_of
from .stopped import NetFoot
from .swing import Swings
from .touch import Signs

DRAG_K = 0.0195  # as flight.py
G = 9.81
FIT_S = 0.22  # seconds of path fitted on each side of a break
BREAK_GAP_S = 0.45  # a break may hide in a hole of the track this long
MIN_FLIGHT_S = 0.08
MAX_FLIGHT_S = 2.8
REACH_X = 2.1  # metres sideways between a hitter's feet and the ball
REACH_Z = 3.3
TOL_M = 0.46 if PADEL else 0.35  # how far (metres, at the ball's distance) a right flight passes from the ball seen
START_COST = 2.35 if PADEL else 2.6
BEST_FLIGHT = 1.7  # what a flight that fits the ball seen perfectly is worth
SKIP_COST = 0.52 if PADEL else 0.8
SOUND_WORTH = 0.75  # of what the sound says, next to what the picture does

HIT, BOUNCE, NET = "hit", "bounce", "net"


# ------------------------------------------------------------------ breaks of the path
@dataclass
class Break:
    f: float  # sample (fractional)
    xy: np.ndarray  # picture point
    vb: np.ndarray  # picture velocity before, after (pixels per sample; NaN when the path starts or ends there)
    va: np.ndarray
    clear: float  # 0..1: how surely the path breaks there
    before: int  # piece of track that arrives, that leaves (-1: none)
    after: int
    hole: tuple[float, float] | None = None  # the ball is not seen between these samples: it may break anywhere there


def _poly(t: np.ndarray, p: np.ndarray, at: float):
    """Quadratic (line for few points) through p(t): (value at `at`, velocity at `at`, residual sum of squares)."""
    deg = 2 if len(t) >= 5 else 1
    A = np.vander(t - at, deg + 1, increasing=True)
    c, *_ = np.linalg.lstsq(A, p, rcond=None)
    r = p - A @ c
    return c[0], c[1], float((r**2).sum()), c


def _meet(cl: np.ndarray, cr: np.ndarray, lo: float, hi: float) -> float:
    """When the curve before and the curve after are closest (polynomials around the same time)."""
    ts = np.linspace(lo, hi, 21)
    d = sum(cl[k] * ts[:, None] ** k for k in range(len(cl))) - sum(cr[k] * ts[:, None] ** k for k in range(len(cr)))
    return float(ts[int(np.argmin((d**2).sum(axis=1)))])


def breaks_of(tr: ballmod.Track, piece: ballmod.Piece, index: int, sps: float) -> list[Break]:
    """Breaks inside one piece of track: where two curves explain the path much better than one."""
    fs = np.arange(piece.f0, piece.f1 + 1)
    fs = fs[tr.seen[fs]]
    xy = tr.xy[fs]
    n = len(fs)
    k = max(4, int(round(FIT_S * sps)))
    if n < 6:
        return []
    stat = np.zeros(n)
    got: list = [None] * n
    for j in range(2, n - 2):
        lo, hi = max(0, j - k), min(n, j + k + 1)
        t = fs[lo:hi].astype(float)
        f = float(fs[j])
        at = j - lo
        one = _poly(t, xy[lo:hi], f)
        best = None
        # the break lies at the sample, or between it and the next: the sample belongs to one side or the other
        for a, b in ((at + 1, at), (at + 1, at + 1)):
            if a < 3 or len(t) - b < 3:
                continue
            left, right = _poly(t[:a], xy[lo : lo + a], f), _poly(t[b:], xy[lo + b : hi], f)
            sse = left[2] + right[2]
            if best is None or sse < best[0]:
                best = (sse, left, right)
        if best is None:
            continue
        sse, left, right = best
        jump = float(np.hypot(*(right[1] - left[1])))
        speed = float(max(np.hypot(*left[1]), np.hypot(*right[1])))
        noise = 1.0 + 0.0009 * speed**2 + sse / max(1, hi - lo - 5)
        gain = (one[2] - sse) / noise
        if jump < 0.6 or jump < 0.12 * speed or gain < 8.0:
            continue
        stat[j] = gain
        got[j] = (left, right, jump, speed)
    out = []
    w = max(2, int(round(0.09 * sps)))
    for j in np.flatnonzero(stat > 0):
        if stat[j] < stat[max(0, j - w) : j + w + 1].max():
            continue
        left, right, jump, speed = got[j]
        dt = _meet(left[3], right[3], -1.2, 1.2)
        p = 0.5 * (left[0] + left[1] * dt + right[0] + right[1] * dt)
        if np.hypot(*(p - xy[j])) > 2.0 * max(4.0, speed):
            p, dt = xy[j], 0.0
        clear = float(np.clip(np.log10(stat[j] / 8.0) / 1.5, 0.05, 1.0)) * float(np.clip(jump / 2.0, 0.3, 1.0))
        out.append(Break(float(fs[j]) + dt, p.copy(), left[1], right[1], clear, index, index))
    return out


def _end_speed(tr: ballmod.Track, piece: ballmod.Piece, last: bool) -> tuple[float, np.ndarray, np.ndarray]:
    fs = np.arange(piece.f0, piece.f1 + 1)
    fs = fs[tr.seen[fs]]
    fs = fs[-5:] if last else fs[:5]
    f = float(fs[-1] if last else fs[0])
    p, v, *_ = _poly(fs.astype(float), tr.xy[fs], f)
    return f, p, v


def all_breaks(tracks: list[ballmod.Track], ps: list[ballmod.Piece], sps: float, reach_px) -> list[Break]:
    """Breaks inside the pieces, at their ends, and in the holes between one piece and another."""
    nan = np.full(2, np.nan)
    out: list[Break] = []
    starts, ends = [], []
    for i, p in enumerate(ps):
        tr = tracks[p.track]
        out += breaks_of(tr, p, i, sps)
        f, xy, v = _end_speed(tr, p, last=False)
        starts.append((f, xy, v))
        out.append(Break(f, xy, nan, v, 0.0, -1, i))
        f, xy, v = _end_speed(tr, p, last=True)
        ends.append((f, xy, v))
        out.append(Break(f, xy, v, nan, 0.0, i, -1))
    for i, (fa, pa, va) in enumerate(ends):
        for j, (fb, pb, vb) in enumerate(starts):
            gap = fb - fa
            if i == j or not 0 < gap <= BREAK_GAP_S * sps:
                continue
            if np.hypot(*(pb - pa)) > (reach_px(pa) + reach_px(pb)) / 2 * gap * 1.3 + 8:
                continue
            # where both extensions pass closest to each other inside the hole
            ts = np.linspace(0, gap, 12)
            a = pa + va * ts[:, None]
            b = pb + vb * (ts - gap)[:, None]
            k = int(np.argmin(np.hypot(*(a - b).T)))
            out.append(Break(fa + float(ts[k]), (a[k] + b[k]) / 2, va, vb, 0.3, i, j, (fa, fb)))
    out.sort(key=lambda b: b.f)
    return out


# ------------------------------------------------------------------ events
@dataclass
class Event:
    f: float
    kind: str  # HIT | BOUNCE | NET
    xy: np.ndarray
    p: np.ndarray  # the ball in 3D, court metres
    score: float
    brk: Break
    slot: int = -1
    end: int = -1  # of a hit: the hitter's end; of a bounce: the half it falls in
    serve: float = 0.0  # of a hit: how much it looks like a serve (0..1)
    feet: np.ndarray | None = None
    wall: str | None = None


@dataclass
class Link:
    """The flight between two events, as the reading sees it (closed form)."""

    speed: float  # m/s off the first event
    err: float  # median distance to the ball seen, in tolerances
    seen: int
    net_z: float | None
    wall: str | None = None


@dataclass
class Path:
    """The ball seen, whatever the piece: observations of each piece by sample."""

    tracks: list[ballmod.Track]
    pieces: list[ballmod.Piece]

    def between(self, a: Break, b: Break) -> tuple[np.ndarray, np.ndarray]:
        """Samples and points seen between two breaks, on the piece that leaves the first and the one that arrives
        at the second."""
        fs, uv = [], []
        ids = [a.after] if a.after == b.before else [a.after, b.before]
        upto = a.f
        for i in ids:
            if i < 0:
                continue
            p = self.pieces[i]
            tr = self.tracks[p.track]
            lo = int(np.floor(max(upto, p.f0 - 1))) + 1
            hi = int(np.ceil(min(b.f, p.f1 + 1))) - 1
            if hi < lo:
                continue
            f = np.arange(lo, hi + 1)
            f = f[tr.seen[f]]
            if len(f):
                fs.append(f)
                uv.append(tr.xy[f])
                upto = float(f[-1])
        if not fs:
            return np.zeros(0, int), np.zeros((0, 2))
        return np.concatenate(fs), np.concatenate(uv)


def _at_depth(cam, xy: np.ndarray, y: float) -> np.ndarray | None:
    """The point of the pixel's ray on the vertical plane at court depth `y`."""
    c, ray = cam.ray(np.asarray(xy, float))
    if abs(ray[1]) < 1e-6:
        return None
    s = (y - c[1]) / ray[1]
    return c + s * ray if s > 0 else None


def _box_gap(xy: np.ndarray, box: np.ndarray) -> float:
    """Distance from a pixel to a player's box, in body heights (0 inside)."""
    if not np.isfinite(box[0]):
        return 0.6
    dx = max(box[0] - xy[0], 0.0, xy[0] - box[2])
    dy = max(box[1] - xy[1], 0.0, xy[1] - box[3])
    return float(np.hypot(dx, dy)) / max(box[3] - box[1], 8.0)


def _serving_place(pos: np.ndarray, end: int) -> bool:
    y_in = float(pos[1]) if end == 0 else LENGTH - float(pos[1])
    if PADEL:
        return -0.45 <= y_in <= 3.55
    return -2.8 <= y_in <= 0.9


TOSS_S = 0.2


def _looks_served(e: Event, b: Break, path: Path, players, cam, sps: float) -> float:
    """0..1: how much a hit looks like a serve. The ball met high, or falling from high (the toss) just before, and
    the arms up."""
    if e.feet is None or not _serving_place(e.feet, e.end):
        return 0.0
    if PADEL:
        # Underhand after a bounce. Keep a soft margin for depth errors.
        return float(np.clip((1.55 - e.p[2]) / 0.75, 0, 1)) if e.p[2] > 0.08 else 0.0
    high = e.serve
    if b.before >= 0:
        p = path.pieces[b.before]
        tr = path.tracks[p.track]
        for f in range(max(p.f0, int(e.f - TOSS_S * sps)), min(p.f1, int(e.f)) + 1):
            if tr.seen[f] and np.isfinite(players.pos[e.slot, f, 0]):
                q = _at_depth(cam, tr.xy[f], float(e.p[1]))
                if q is not None and abs(q[0] - e.feet[0]) < 1.5 and q[2] < 5.0:
                    high = max(high, float(np.clip((q[2] - 2.1) / 0.5, 0.0, 1.0)))
    a, z = max(0, int(e.f - 0.35 * sps)), int(e.f) + 1
    k, box = players.kpts[e.slot, a:z], players.bbox[e.slot, a:z]
    up = 0.0
    if len(k):
        tall = box[:, 3] - box[:, 1]
        with np.errstate(invalid="ignore"):
            over = (k[:, 0, 1] - np.minimum(k[:, 9, 1], k[:, 10, 1])) / tall  # a wrist above the nose
            up = float(np.mean(over > 0.12))
    arms = min(1.0, up / 0.4)
    return float(np.clip(high * (0.3 + 0.7 * arms) + 0.25 * arms, 0.0, 1.0))


def _hit_event(b: Break, f: float, xy: np.ndarray, s: int, players, cam) -> tuple[float, Event] | None:
    """The hit player `s` would have made at sample `f` with the ball at `xy`: (how far from likely, the event)."""
    if PADEL and not 0 <= f < players.pos.shape[1] - 0.5:
        return None
    i = int(np.clip(round(f), 0, players.pos.shape[1] - 1))
    pos = players.pos[s, i]
    if not np.isfinite(pos[0]):
        return None
    end = int(players.side[s])
    fwd = 0.4 if end == 0 else -0.4  # the ball is met a little in front of the feet
    q = _at_depth(cam, xy, float(pos[1]) + fwd)
    if q is None:
        return None
    dx, z = abs(float(q[0] - pos[0])), float(q[2])
    if dx > REACH_X + 0.5 or not -0.6 <= z <= REACH_Z + 0.5:
        return None
    gap = _box_gap(xy, players.bbox[s, i])
    if gap > 0.9:
        return None
    far = max(0.0, dx - 1.3) / 0.6
    cost = far**2 + (max(0.0, z - 2.9) / 0.4) ** 2 + (max(0.0, 0.05 - z) / 0.3) ** 2 + (gap / 0.45) ** 2
    if cost > 4.0:
        return None
    q[2] = np.clip(q[2], 0.1, REACH_Z)
    serve = float(np.clip((z - 1.8) / 0.5, 0.0, 1.0)) if _serving_place(pos, end) else 0.0
    return cost, Event(
        f, HIT, np.asarray(xy, float).copy(), q, 0.4 + 0.9 * b.clear - 0.5 * cost, b, s, end, serve, pos.copy()
    )


SURE = 4.0  # score of a chain that explains the ball well
NEAR_S = 0.12  # how far from a break its sound may put the hit
LOST_TO_RACKET_S = 0.3  # a fast ball close to the camera is lost this long before it reaches the racket


def _heard(sound: Sound | None, f: float, p: np.ndarray, cam, sps: float) -> float:
    """What the sound adds to the score of a hit at sample f, the ball at p."""
    if sound is None:
        return 0.0
    return SOUND_WORTH * sound.says(f / sps, float(np.linalg.norm(p - cam.center)))


def events_of(
    brks: list[Break], path: Path, players, court: Court, cam, sps: float, sound: Sound | None = None
) -> list[Event]:
    """What each break could be."""
    out: list[Event] = []
    for b in brks:
        # --- a hit: there, or where the path goes on to when the ball is lost before the racket (found again after)
        lost, found = not np.isfinite(b.va[0]), not np.isfinite(b.vb[0])
        steps = np.arange(0.0, LOST_TO_RACKET_S * sps + 0.1) if lost or found else np.zeros(1)
        if found:
            steps = -steps
        elif b.hole is not None and sound is not None:
            steps = np.r_[0.0, np.arange(np.ceil(b.hole[0]), b.hole[1] + 0.01) - b.f]
        inside = None
        if sound is not None and b.before == b.after:  # seen a little before or after the ball really turned
            inside = path.tracks[path.pieces[b.before].track]
            w = int(NEAR_S * sps)
            near = np.arange(int(np.floor(b.f)) - w, int(np.ceil(b.f)) + w + 1)
            near = near[(near >= path.pieces[b.before].f0) & (near <= path.pieces[b.before].f1)]
            steps = np.r_[0.0, near[inside.seen[near]] - b.f]
        for s in range(players.pos.shape[0]):
            best = None
            for d in steps:
                v = b.va if found or (d > 0 and not lost) else b.vb  # along the path before the hit, or after it
                xy = b.xy if not d else inside.xy[int(round(b.f + d))] if inside is not None else b.xy + v * d
                got = _hit_event(b, b.f + d, xy, s, players, cam)
                if got is None:
                    continue
                c = got[0] + 0.4 * abs(d) / (LOST_TO_RACKET_S * sps)
                c -= 2.0 * _heard(sound, b.f + d, got[1].p, cam, sps)  # as the event's score counts the cost by half
                if best is None or c < best[0] - 1e-6:
                    best = (c, got[1])
            if best is not None:
                best[1].serve = _looks_served(best[1], b, path, players, cam, sps)
                out.append(best[1])
        # --- a bounce
        g = court.to_court(b.xy)
        if -5.0 <= g[0] <= WIDTH + 5.0 and -8.0 <= g[1] <= LENGTH + 9.0:
            c, _ = cam.ray(b.xy)
            depth = float(np.linalg.norm(np.array([g[0], g[1], 0.0]) - c))
            px_m = float(cam.K[0, 0]) / max(depth, 1.0)
            score = 0.25 + 0.7 * b.clear
            if np.isfinite(b.vb[0]) and np.isfinite(b.va[0]):
                up = -(b.va[1] - b.vb[1]) * sps / px_m  # m/s gained upwards
                if up < 1.0:  # the ground pushes the ball up, nothing else
                    score -= min(3.0, 1.2 * (1.0 - up))
                elif up > 26.0:
                    score -= min(2.0, 0.15 * (up - 26.0))
                turn = b.vb[0] * b.va[0]
                if turn < 0 and min(abs(b.vb[0]), abs(b.va[0])) * sps / px_m > 2.5:
                    score -= 1.5  # it does not turn the ball back sideways
            else:
                score -= 0.5
            out.append(Event(b.f, BOUNCE, b.xy, np.array([g[0], g[1], 0.0]), score, b, end=0 if g[1] < NET_Y else 1))
        # --- stopped by the net
        q = _at_depth(cam, b.xy, NET_Y)
        if q is not None and -1.0 <= q[0] <= WIDTH + 1.0 and 0.0 <= q[2] <= 1.15:
            after = 0.0 if not np.isfinite(b.va[0]) else float(np.hypot(*b.va))
            before = float(np.hypot(*b.vb)) if np.isfinite(b.vb[0]) else 0.0
            if before > 1.5 and after < 0.5 * before:
                out.append(Event(b.f, NET, b.xy, q, 0.1 + 0.6 * b.clear, b))
    return out


# ------------------------------------------------------------------ flights between events
def flight_between(p0: np.ndarray, p1: np.ndarray, T: float, t: np.ndarray) -> tuple[np.ndarray, float]:
    """Positions at times t (seconds after the first event) of a ball that goes from p0 to p1 in T seconds, and the
    speed it leaves at. Drag slows it along its way; gravity bends it."""
    d = float(np.hypot(*(p1[:2] - p0[:2])))
    v = (np.exp(DRAG_K * min(d, 45.0)) - 1.0) / (DRAG_K * T)
    s = np.log1p(DRAG_K * v * t) / max(np.log1p(DRAG_K * v * T), 1e-9) if v > 1e-3 else t / T
    vz = (p1[2] - p0[2] + 0.5 * G * T * T) / T
    out = np.empty((len(t), 3))
    out[:, :2] = p0[:2] + (p1[:2] - p0[:2]) * s[:, None]
    out[:, 2] = p0[2] + vz * t - 0.5 * G * t * t
    return out, float(np.hypot(v, vz))


def link_events(a: Event, b: Event, path: Path, cam, sps: float) -> tuple[float, Link] | None:
    """How well the ball flew from one event to the next: (score, what was measured), None when it could not."""
    T = (b.f - a.f) / sps
    if not MIN_FLIGHT_S <= T <= MAX_FLIGHT_S:
        return None
    if a.kind == NET or (a.kind == BOUNCE and b.kind == NET):
        return None
    d = float(np.hypot(*(b.p[:2] - a.p[:2])))
    v = d / T
    score = 0.0
    if a.kind == HIT:
        if b.kind == HIT:
            if b.end == a.end or T < 0.22 or not 6.0 <= v <= 62.0:
                return None
            deep = abs(float(b.p[1]) - NET_Y) > 6.4
            score -= 0.9 if deep else 0.2  # from the back of the court, the ball bounced before
        elif b.kind == BOUNCE:
            if not 3.0 <= v <= 65.0:
                return None
            if b.end == a.end:
                return None
        elif not 4.0 <= v <= 65.0:
            return None
    else:  # after a bounce
        if b.kind == HIT:
            if b.end != a.end or not 1.0 <= v <= 45.0:
                return None
        else:  # a second bounce
            if T < 0.15 or v > 25.0 or b.end != a.end:
                return None
            score -= 0.3
    fs, uv = path.between(a.brk, b.brk)
    fs_t = (fs - a.f) / sps
    n = max(1, int(np.ceil(b.f) - np.floor(a.f)) - 1)
    share = min(1.0, len(fs) / n)
    pts, speed = flight_between(a.p, b.p, T, fs_t) if len(fs) else (np.zeros((0, 3)), v)
    err = 0.0
    wall = None
    if len(fs):
        uvp = cam.project(pts)
        depth = np.linalg.norm(pts - cam.center, axis=1)
        px_m = float(cam.K[0, 0]) / np.maximum(depth, 1.0)
        tol = TOL_M * px_m + 2.5 * cam.height / 1080.0
        # the ends are only known to an arm's length and to a few pixels: a flight may drift by a share of its length
        r = np.linalg.norm(uvp - uv, axis=1) / tol
        err = float(np.mean(np.minimum(r, 4.0) ** 2) ** 0.5)
        if PADEL and a.kind == BOUNCE and b.kind == HIT:
            from .glass import reflected

            err, wall = reflected(a.p, b.p, fs_t, T, cam, uv, tol, err)
        score += (BEST_FLIGHT - min(4.0, 0.75 * err**2)) * min(1.0, 0.35 + share)
    score -= 1.1 * (1.0 - share)
    if a.brk.after != b.brk.before:
        score -= 0.7
    net_z = None
    if a.kind == HIT and (a.p[1] - NET_Y) * (b.p[1] - NET_Y) < 0:
        ts = np.linspace(0, T, 40)
        q, _ = flight_between(a.p, b.p, T, ts)
        k = int(np.argmin(np.abs(q[:, 1] - NET_Y)))
        net_z = float(q[k, 2])
        if net_z < 0.75:  # through the net
            score -= min(3.0, 2.5 * (0.75 - net_z))
    return score, Link(speed=speed, err=err, seen=len(fs), net_z=net_z, wall=wall)


# ------------------------------------------------------------------ the best chain
@dataclass
class Chain:
    events: list[Event]
    links: list[Link] = field(default_factory=list)
    score: float = 0.0


def read_chain(
    evs: list[Event], brks: list[Break], path: Path, cam, sps: float, sound: Sound | None = None
) -> list[Chain]:
    """The rallies: chains of events with the best total score, one after the other in time."""
    evs = sorted(evs, key=lambda e: e.f)
    n = len(evs)
    if not n:
        return []
    # breaks a chain passes over without explaining them, per piece
    by_piece: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(len(path.pieces)):
        inner = [b for b in brks if b.before == i and b.after == i]
        by_piece[i] = (np.array([b.f for b in inner]), np.cumsum([0.0] + [b.clear for b in inner]))

    def skipped(a: Break, b: Break) -> float:
        tot = 0.0
        for i in {a.after, b.before}:
            if i < 0:
                continue
            f, c = by_piece[i]
            lo, hi = np.searchsorted(f, a.f + 1.5), np.searchsorted(f, b.f - 1.5)
            if hi > lo:
                tot += c[hi] - c[lo]
        return min(tot, 4.0)

    f = np.array([e.f for e in evs])
    own = np.array([e.score + (_heard(sound, e.f, e.p, cam, sps) if e.kind == HIT else 0.0) for e in evs])
    best = np.full(n, -np.inf)
    back = np.full(n, -1)
    links: list[Link | None] = [None] * n
    pxy = np.array([e.p[:2] for e in evs])
    end = np.array([e.end for e in evs])
    is_hit = np.array([e.kind == HIT for e in evs])
    # the best total of the rallies that are over before a given sample
    closed_v = np.zeros(n + 1)
    closed_i = np.full(n + 1, -1)
    begins = np.full(n, -1)  # of a chain that starts here: the last event of the rally before
    span = MAX_FLIGHT_S * sps
    rest = 0.8 * sps  # between two rallies
    for j, e in enumerate(evs):
        if e.kind == HIT:
            c = int(np.searchsorted(f, e.f - rest, side="left"))
            best[j] = own[j] - START_COST + 1.6 * e.serve + closed_v[c]
            begins[j] = closed_i[c]
        lo = int(np.searchsorted(f, e.f - span, side="left"))
        # what cannot have flown there is left out at once, and the likeliest are tried first: a chain that could
        # not beat the best one even with a perfect flight ends the search
        T = (e.f - f[lo:j]) / sps
        v = np.hypot(pxy[lo:j, 0] - e.p[0], pxy[lo:j, 1] - e.p[1]) / np.maximum(T, 1e-3)
        ok = np.isfinite(best[lo:j]) & (T >= MIN_FLIGHT_S) & (v <= 65.0)
        if e.kind == HIT:
            ok &= np.where(is_hit[lo:j], (end[lo:j] != e.end) & (T >= 0.22) & (v >= 6.0), end[lo:j] == e.end)
        elif e.kind == BOUNCE:
            ok &= np.where(is_hit[lo:j], end[lo:j] != e.end, end[lo:j] == e.end)
        else:
            ok &= is_hit[lo:j]
        idx = np.flatnonzero(ok) + lo
        for i in idx[np.argsort(-best[idx])]:
            if best[i] + own[j] + BEST_FLIGHT <= best[j]:
                break
            a = evs[i]
            if a.brk is e.brk:
                continue
            if a.kind == BOUNCE and e.kind == BOUNCE and back[i] >= 0 and evs[back[i]].kind == BOUNCE:
                continue
            got = link_events(a, e, path, cam, sps)
            if got is None:
                continue
            total = best[i] + own[j] + got[0] - SKIP_COST * skipped(a.brk, e.brk)
            if total > best[j]:
                best[j], back[j], links[j] = total, i, got[1]
        closed_v[j + 1], closed_i[j + 1] = closed_v[j], closed_i[j]
        if best[j] > closed_v[j + 1]:
            closed_v[j + 1], closed_i[j + 1] = best[j], j
    out = []
    j = int(closed_i[n])
    while j >= 0:
        chain, lk = [], []
        top = best[j]
        while True:
            chain.append(evs[j])
            if back[j] < 0:
                break
            lk.append(links[j])
            j = int(back[j])
        c = Chain(chain[::-1], lk[::-1])
        for event, link in zip(c.events[1:], c.links):
            event.wall = link.wall
        prev = int(begins[j])
        c.score = float(top - (best[prev] if prev >= 0 else 0.0))
        out.append(c)
        j = prev
    return out[::-1]


def _time_hits(chains: list[Chain], sound: Sound, cam, sps: float) -> None:
    """Every contact moved to the clear sound next to it."""
    for c in chains:
        for k, e in enumerate(c.events):
            if e.kind != HIT:
                continue
            got = sound.near(e.f / sps, 0.17, 0.17, float(np.linalg.norm(e.p - cam.center)))
            if not got:
                continue
            t, _ = max(got, key=lambda g: g[1] - abs(g[0] - e.f / sps) / 0.25)
            lo = c.events[k - 1].f + 1.0 if k else -np.inf
            hi = c.events[k + 1].f - 1.0 if k + 1 < len(c.events) else np.inf
            if lo < t * sps < hi:
                e.f = t * sps


def read_ball(cands: list[np.ndarray], players, court: Court, cam, sps: float, rise: np.ndarray | None = None):
    """From the ball's candidates to the rallies: (chains, the ball's track, what tells the touches the path does not).
    `rise`: the video's sound (sound.onsets)."""
    net = NetFoot(cands, cam, sps)  # before the balls that stay put are left out
    cands = ballmod.drop_haunted(ballmod.drop_static(cands, sps), sps, 18.0 * cam.height / 1080.0)
    diag = float(np.hypot(cam.width, cam.height))
    rows = ballmod.row_reach(court, int(cam.height), sps)
    tracks = ballmod.several(cands, sps, diag, reach_rows=rows)
    max_gap = max(1, int(round(0.2 * sps)))
    ps = [p for k, tr in enumerate(tracks) for p in ballmod.pieces(tr, k, max_gap, 60.0 * cam.height / 1080.0)]
    ps = [p for p in ps if tracks[p.track].seen[p.f0 : p.f1 + 1].sum() >= 3]

    def reach_px(p):
        return float(rows[int(np.clip(p[1], 0, len(rows) - 1))])

    brks = all_breaks(tracks, ps, sps, reach_px)
    path = Path(tracks, ps)
    swings = Swings(players, sps)
    evs = events_of(brks, path, players, court, cam, sps)
    if PADEL:
        from .contacts import weigh

        weigh(evs, players, swings, sps)
    chains = read_chain(evs, brks, path, cam, sps)
    sound = None
    for _ in range(2 if rise is not None else 0):
        # from all the shots read, else from the surest rallies only: between the points balls are knocked about
        got = None
        for least in (0.0, SURE):
            hits = [e for c in chains if c.score >= least for e in c.events if e.kind == HIT]
            got = got or delay_of(rise, [(e.f / sps, float(np.linalg.norm(e.p - cam.center))) for e in hits])
        if got is None:
            break
        sound = got
        evs = events_of(brks, path, players, court, cam, sps, sound)
        if PADEL:
            weigh(evs, players, swings, sps)
        chains = read_chain(evs, brks, path, cam, sps, sound)
    if sound is not None:
        _time_hits(chains, sound, cam, sps)
    swings.learn([(e.slot, e.f) for c in chains if c.score >= SURE for e in c.events if e.kind == HIT])
    signs = Signs(players, swings, sound, cands, cam, sps, cuts(players, sps), net)
    return chains, _track_of(chains, path, len(cands), sps), signs


def _track_of(chains: list[Chain], path: Path, n: int, sps: float) -> ballmod.Track:
    """The ball of the rallies read: the pieces their events belong to, 1 s before the first hit (the toss) and until
    the ball is lost after the last event."""
    xy = np.full((n, 2), np.nan)
    seen = np.zeros(n, bool)
    score = np.zeros(n, np.float32)

    def put(i: int, lo: float, hi: float):
        if i < 0:
            return
        p = path.pieces[i]
        tr = path.tracks[p.track]
        a, b = max(p.f0, int(np.ceil(lo))), min(p.f1, int(np.floor(hi)))
        if b >= a:
            sl = slice(a, b + 1)
            xy[sl], seen[sl], score[sl] = tr.xy[sl], tr.seen[sl], tr.score[sl]

    for k, c in enumerate(chains):
        first, last = c.events[0], c.events[-1]
        stop = chains[k + 1].events[0].f - sps if k + 1 < len(chains) else n - 1
        put(first.brk.before, first.f - sps, first.f)
        for a, b in zip(c.events, c.events[1:]):
            put(a.brk.after, a.f, b.f)
            if b.brk.before != a.brk.after:
                put(b.brk.before, a.f, b.f)
        put(last.brk.after, last.f, min(stop, last.f + 1.5 * sps))
    return ballmod.Track(xy=xy, seen=seen, score=score)
