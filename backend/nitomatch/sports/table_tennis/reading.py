"""The strokes and the bounces, read together from the ball's path.

The path breaks (arcs.py) where the ball is hit, bounces, or meets the net. What each break is cannot be told alone.
The reading is the chain of events that explains the path best under the laws of the game, by dynamic programming:

  * a serve: a stroke, a bounce on the server's half, a bounce on the other one;
  * then, in turn, a stroke by the player whose half the ball bounced in, and a bounce on the opponent's half;
  * between two events the ball flies. A bounce gives its place in space (on the table, along the pixel's ray); a
    stroke lies on its ray, somewhere within the player's reach, so several distances are tried. Gravity, the air and
    the spin leave a narrow family of flights between two places in a given time: each is projected to the picture and
    compared with the ball seen there. A break taken for the wrong thing gives a flight that does not fit;
  * breaks left unexplained cost something, and so does each new chain: the least for one that opens with a serve, the
    ball tossed first. The rallies of a stretch of video are chosen together, so that the ball knocked back to the
    server between two points does not join them: it takes too long, or flies as no stroke does.

A chain is a rally: its last bounce tells who won it (events.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import arcs as arcmod
from .ball import Track
from .table import BALL_R, LENGTH, NET_H, NET_Y, WIDTH, half_of

DRAG_K = 0.13  # 1/m: a 40 mm, 2.7 g ball
FALL, FALL_SD = -11.0, 9.0  # m/s2: gravity, less under backspin, up to four times more under a heavy topspin
SWERVE_SD = 6.0  # m/s2, sideways: sidespin
FALLS = (-45.0, 0.0)
REACH = (-0.9, -0.55, -0.25, 0.0, 0.25, 0.55, 0.9)  # metres along the ray, around the point nearest to the body
REACH_M = 1.45  # metres sideways between a player's body and the ball they hit
LOW_Z, HIGH_Z = -0.6, 1.7  # of a stroke, over the table's surface
FASTEST = 36.0  # m/s
EDGE_PX = 5.0  # how far outside the table's picture a bounce may be read, more when the ball is a smear
OVER_M = 1.25  # how far over the table, from the end line, a player may hit a short ball
HOLE_S = 0.5
SERVE, SERVED, BOUNCE, HIT = 0, 1, 2, 3  # a serve's stroke, its first bounce, any other bounce, any other stroke
START = {SERVE: 0.9, SERVED: 1.7, BOUNCE: 2.9, HIT: 2.9}
REST_S = 1.4  # between the last ball of a point and the next serve
TOSS_S = 0.5  # before a serve, the ball is looked at this long
TOSSED = 0.8  # what a toss seen is worth to a serve
WORTH = 2.1  # of a flight that fits perfectly
WORST = -1.1  # ... and of one that does not: a hand or a shoe may have been taken for the ball
SKIP = 0.1  # a clear break left unexplained: the path has some that are nothing
HIDDEN = 1.5  # an event nobody saw, between two that were
HIDDEN_SERVED = 0.9  # ... the first bounce of a serve, often lost against the server
KEEP_SCORE = 0.4  # what a chain must be worth (ready.py asks more of a rally whose players are not seen ready)
TAIL_S = 0.3  # after the last bounce of a point, the ball is looked at this long
KEPT, KEPT_UP = 0.8, 0.85  # what the table leaves of a ball's speed, along it and upwards


@dataclass
class Event:
    f: float
    kind: int
    end: int  # of a stroke: the player's end; of a bounce: the half it falls in
    p: np.ndarray  # table metres
    xy: np.ndarray  # picture
    fit: float = 0.0  # 0..1: how well the flight that leaves it matches the ball seen
    speed: float = 0.0  # m/s when it leaves
    fall: float = 0.0  # vertical acceleration of the flight that leaves it, m/s2
    net_z: float | None = None  # height over the surface when it crosses the net
    hidden: bool = False  # nobody saw it: the laws of the game put it there
    played: bool = False  # ... while the players were seen playing on (going.py)
    tail: float | None = None  # of the last bounce, -1..1: whether the ball seen next left it as a ball does


@dataclass
class Chain:
    events: list[Event]
    score: float
    piece: tuple[int, int] = (0, 0)
    joined: list[int] = field(default_factory=list)

    @property
    def f0(self) -> float:
        return self.events[0].f

    @property
    def f1(self) -> float:
        return self.events[-1].f


class Eye:
    """The camera as arrays: projections and rays of many points at once."""

    def __init__(self, cam):
        self.P = cam.K @ np.c_[cam.R, cam.t]
        self.c = cam.center
        self.back = np.linalg.inv(cam.K @ cam.R)

    def project(self, p: np.ndarray) -> np.ndarray:
        q = p @ self.P[:, :3].T + self.P[:, 3]
        return q[..., :2] / np.where(np.abs(q[..., 2:]) < 1e-6, 1e-6, q[..., 2:])

    def ray(self, xy) -> np.ndarray:
        d = self.back @ np.array([xy[0], xy[1], 1.0])
        return d / np.linalg.norm(d)

    def on_plane(self, xy, z: float) -> np.ndarray | None:
        d = self.ray(xy)
        if abs(d[2]) < 1e-6:
            return None
        s = (z - self.c[2]) / d[2]
        return self.c + s * d if s > 0 else None

    def scale(self, p: np.ndarray) -> float:
        """Pixels per metre at a point."""
        return float(self.P[0, :3] @ self.P[0, :3]) ** 0.5 / max(float(np.linalg.norm(p - self.c)), 0.5)


@dataclass
class Node:
    brk: int
    kind: int
    end: int
    p: np.ndarray
    cost: float


def with_holes(brks: list[arcmod.Break], fps: float, reach: float) -> list[arcmod.Break]:
    """The breaks, and those that may hide in a hole between a stretch of path and the next: where one leads to and
    the other comes from."""
    ends = [b for b in brks if not np.isfinite(b.va[0])]
    starts = [b for b in brks if not np.isfinite(b.vb[0])]
    out = list(brks)
    for a in ends:
        for b in starts:
            gap = b.f - a.f
            if a.piece == b.piece or not 0.5 < gap <= HOLE_S * fps:
                continue
            if np.hypot(*(b.xy - a.xy)) > 1.5 * reach * gap + 10:
                continue
            ts = np.linspace(0, gap, 13)
            pa, pb = a.xy + a.vb * ts[:, None], b.xy + b.va * (ts - gap)[:, None]
            k = int(np.argmin(np.hypot(*(pa - pb).T)))
            out.append(arcmod.Break(a.f + float(ts[k]), (pa[k] + pb[k]) / 2, a.vb, b.va, arcmod.MAYBE, float(gap) / 2))
    return sorted(out, key=lambda b: b.f)


def clearness(b: arcmod.Break) -> float:
    """0..1: how sharply the path breaks."""
    if not np.isfinite(b.va[0]) or not np.isfinite(b.vb[0]):
        return 0.0
    jump = float(np.hypot(*(b.va - b.vb)))
    speed = float(max(np.hypot(*b.va), np.hypot(*b.vb)))
    return float(1.0 - np.exp(-((jump / (0.35 * speed + 2.0)) ** 2)))


def tossed(tr: Track, b: arcmod.Break, f0: int, eye: Eye, p: np.ndarray, fps: float) -> bool:
    """Whether the ball hit at `p` came down on the racket from a toss: seen just above it for a while, never aside."""
    f = b.f - f0
    i = np.arange(max(0, int(f - TOSS_S * fps)), max(0, int(f - 0.02 * fps)))
    i = i[tr.seen[i]] if len(i) else i
    if len(i) < max(4, 0.12 * fps):
        return False
    up = eye.project(p + [0, 0, 0.5]) - eye.project(p)
    metre = 2 * float(np.linalg.norm(up))
    if metre < 1:
        return False
    d = (tr.xy[i] - b.xy) / metre
    high = d @ (up / np.linalg.norm(up))
    aside = np.abs(d @ np.array([-up[1], up[0]]) / np.linalg.norm(up))
    last = i >= f - 0.3 * fps
    return bool(aside[last].max(initial=9.0) < 0.3 and 0.12 < high[last].max() < 2.5 and high.min() > -0.35)


def nodes_of(brks: list[arcmod.Break], eye: Eye, players, tr: Track, f0: int, fps: float) -> list[Node]:
    """What each break could be, with what it costs to believe it."""
    out: list[Node] = []
    reach_ok = REACH_M
    n = players.pos.shape[1]
    for i, b in enumerate(brks):
        q = eye.on_plane(b.xy, BALL_R)
        if q is not None:
            p = np.array([np.clip(q[0], 0, WIDTH), np.clip(q[1], 0, LENGTH), BALL_R])
            off = float(np.hypot(*(eye.project(p) - b.xy)))
            fast = np.nanmax([0.0, np.hypot(*b.va), np.hypot(*b.vb)])
            off /= EDGE_PX + 0.25 * min(fast, 25.0)
            if off < 1.4:
                cost = 0.7 * off**2
                if np.isfinite(b.va[0]) and np.isfinite(b.vb[0]):
                    up = eye.project(q + [0, 0, 0.1]) - eye.project(q)
                    up = up / max(np.linalg.norm(up), 1e-6)
                    jump = b.va - b.vb
                    along = float(jump @ up) / max(float(np.linalg.norm(jump)), 1e-6)
                    cost += 1.6 * max(0.0, 0.75 - along)  # the table only sends the ball up
                    cost += 0.5 * (1.0 - clearness(b))
                else:
                    cost += 0.5
                if cost < 2.6:
                    out += [Node(i, BOUNCE, half_of(p[1]), p, cost), Node(i, SERVED, half_of(p[1]), p, cost)]
        f = int(np.clip(round(b.f), 0, n - 1))
        d = eye.ray(b.xy)
        flat = float(d[:2] @ d[:2])
        for slot in range(len(players.side)):
            end = int(players.side[slot])
            pos = players.near(slot, f)
            known = pos is not None
            if pos is None:
                pos = np.array([WIDTH / 2, -0.7 if end == 0 else LENGTH + 0.7])
            s0 = float((pos - eye.c[:2]) @ d[:2]) / max(flat, 1e-9)
            toss = known and tossed(tr, b, f0, eye, np.array([*pos, 0.2]), fps)
            for ds in REACH:
                p = eye.c + (s0 + ds / max(np.sqrt(flat), 0.2)) * d
                side = float(np.hypot(*(p[:2] - pos)))
                behind = -p[1] if end == 0 else p[1] - LENGTH
                if not LOW_Z <= p[2] <= HIGH_Z or side > reach_ok + (0.0 if known else 0.8) or behind < -OVER_M:
                    continue
                if p[2] < 0 and behind < 0.03 and -0.03 < p[0] < WIDTH + 0.03:  # inside the table
                    continue
                cost = 0.5 * max(0.0, side - 0.8) ** 2 / 0.16 + 0.25 * (1.0 - clearness(b)) + (0.0 if known else 0.5)
                cost += 0.7 * max(0.0, -behind) / OVER_M + (0.35 if not np.isfinite(b.va[0]) else 0.0)
                out += [Node(i, HIT, end, p, cost), Node(i, SERVE, end, p, cost + _serve_cost(p, end) - TOSSED * toss)]
    return out


def _serve_cost(p: np.ndarray, end: int) -> float:
    """A serve is hit behind the end line, over the table's surface and not far above it."""
    behind = -p[1] if end == 0 else p[1] - LENGTH
    return 1.2 * max(0.0, 0.05 - behind) / 0.3 + 0.8 * max(0.0, p[2] - 0.55) / 0.3 + 0.8 * max(0.0, -p[2]) / 0.2


# what may follow what: (kind, kind, same end?, shortest, longest seconds)
MOVES = {
    (SERVE, SERVED): (True, 0.03, 0.55),
    (SERVED, BOUNCE): (False, 0.12, 1.1),
    (BOUNCE, HIT): (True, 0.03, 1.2),
    (HIT, BOUNCE): (False, 0.07, 1.5),
}
# the same with one event nobody saw between the two (its kind, whether it is at the first one's end)
JUMPS = {
    (HIT, HIT): (False, 0.3, 1.7, BOUNCE, False),
    (BOUNCE, BOUNCE): (False, 0.25, 1.7, HIT, True),
    (SERVE, BOUNCE): (False, 0.2, 1.3, SERVED, True),
}
# the longest an event usually waits for the next one (seconds): longer is possible (a lob), less and less likely
USUAL = {(SERVE, SERVED): 0.2, (BOUNCE, HIT): 0.6, (HIT, BOUNCE): 0.85, (HIT, HIT): 1.2, (BOUNCE, BOUNCE): 1.15}
SLOW = 5.0  # the price of each second more


def _late(a: int, b: int, T: float) -> float:
    return SLOW * max(0.0, T - USUAL.get((a, b), 9.0))


def _flights(eye: Eye, a: np.ndarray, b: np.ndarray, T: float, u: np.ndarray, uv: np.ndarray, tol: np.ndarray):
    """The flights from the places `a` (m, 3) to the places `b` (k, 3) in T seconds, against the ball seen at the
    fractions `u` of the way (`uv` pixels, `tol`). For each pair, the vertical pull and the swerve that suit the
    pictures best are found by least squares, held by what spins do. Returns arrays (m, k): misfit, velocity at the
    start (3), vertical speed at the end, height over the net, speed, whether it misses the table's edges, the pull."""
    d = b[None] - a[:, None]
    mean = np.linalg.norm(d, axis=-1) / T
    drag = np.zeros_like(d)
    drag[..., :2] = -DRAG_K * mean[..., None] * d[..., :2] / T
    flat = np.maximum(np.linalg.norm(d[..., :2], axis=-1), 1e-6)
    side = np.stack([-d[..., 1] / flat, d[..., 0] / flat, np.zeros_like(flat)], axis=-1)
    up = np.array([0.0, 0.0, 1.0])
    pull = np.zeros((*d.shape[:2], 2))
    pull[..., 0] = FALL
    if len(u):
        q = 0.5 * T * T * (u * u - u)
        base = a[:, None, None] + d[:, :, None] * u[:, None] + drag[:, :, None] * q[:, None]
        hold = np.diag([1 / FALL_SD**2, 1 / SWERVE_SD**2])
        want = np.array([FALL, 0.0])
        many = min(1.0, 8.0 / len(u))
        for step in range(4):
            p = base + q[:, None] * (pull[..., None, :1] * up + pull[..., None, 1:] * side[:, :, None])
            h = p @ eye.P[:, :3].T + eye.P[:, 3]
            z = np.maximum(h[..., 2:], 1e-6)
            at = h[..., :2] / z
            r = (at - uv) / tol[:, None]
            size = np.linalg.norm(r, axis=-1)
            if step == 3:
                break
            J = []
            for way in (np.broadcast_to(up, side.shape), side):
                g = way @ eye.P[:, :3].T
                J.append((g[:, :, None, :2] - at * g[:, :, None, 2:]) / z * q[:, None] / tol[:, None])
            J = np.stack(J, axis=-1)  # (m, k, t, 2, 2)
            w = many / np.maximum(size, 1.0)
            N = np.einsum("mkt,mktai,mktaj->mkij", w, J, J) + hold
            g = np.einsum("mkt,mktai,mkta->mki", w, J, r) + (pull - want) @ hold
            pull = pull - np.linalg.solve(N, g[..., None])[..., 0]
            pull[..., 0] = np.clip(pull[..., 0], *FALLS)
            pull[..., 1] = np.clip(pull[..., 1], -2.5 * SWERVE_SD, 2.5 * SWERVE_SD)
        worst = np.sort(np.minimum(size**2, 5.0), axis=-1)
        keep = max(1, len(u) - int(0.2 * len(u) + 0.5))  # a shoe or a hand may be among them
        miss = worst[..., :keep].mean(axis=-1)
    else:
        miss = np.full(d.shape[:2], 2.0)
    miss = miss + 0.04 * ((pull[..., 0] - FALL) / FALL_SD) ** 2 + 0.06 * (pull[..., 1] / SWERVE_SD) ** 2
    acc = drag + pull[..., :1] * up + pull[..., 1:] * side
    v0 = d / T - 0.5 * acc * T
    vz1 = v0[..., 2] + acc[..., 2] * T
    net_z = _height_at(NET_Y, a, b, T, v0, acc)
    # through an end line, the ball is over the table's surface or it hits its edge
    edge = [_height_at(y, a, b, T, v0, acc) for y in (0.0, LENGTH)]
    clear = np.all([~(e < -0.03) for e in edge], axis=0)
    return miss, v0, vz1, net_z, np.linalg.norm(v0, axis=-1), clear, pull[..., 0]


def _height_at(y: float, a: np.ndarray, b: np.ndarray, T: float, v0: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """The height of each flight when it crosses the line at `y` along the table (NaN: it does not)."""
    y0, y1 = a[:, None, 1], b[None, :, 1]
    cross = (y0 - y) * (y1 - y) < 0
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(cross, (y - y0) / (y1 - y0), 0.5) * T
    z = a[:, None, 2] + v0[..., 2] * s + 0.5 * acc[..., 2] * s**2
    return np.where(cross, z, np.nan)


def read(tr: Track, players, cam, fps: float, reach: float, f0: int = 0, serves: bool = True) -> list[Chain]:
    """The rallies in a stretch of the video. `tr`: the ball's track, its sample i being frame f0 + i. `serves`: False
    when none can be there."""
    brks, _ = arcmod.breaks(tr, fps, 1.4 * reach, fine=True)
    if len(brks) < 2:
        return []
    for b in brks:
        b.f += f0
    brks = with_holes(brks, fps, reach)
    eye = Eye(cam)
    nodes = [nd for nd in nodes_of(brks, eye, players, tr, f0, fps) if serves or nd.kind not in (SERVE, SERVED)]
    if len(nodes) < 2:
        return []
    seen = np.flatnonzero(tr.seen)
    noise = 2.4 * arcmod.noise(tr, seen) if len(seen) else np.zeros(0)
    return [c for c in _search(nodes, brks, tr, f0, seen, noise, eye, fps) if c.score >= KEEP_SCORE]


def _tail(nd: Node, b: arcmod.Break, came, until: float, tr: Track, f0: int, seen, tol_px, eye: Eye, fps: float):
    """Whether the ball seen after a point's last bounce did bounce there: -1 (no: it went on falling past the end of
    the table, or the net stopped it) to 1, None if it was not seen. `came`: how it arrived (m/s), and how sure that
    is. Its flight is found by least squares, held by what a table leaves of a ball's speed."""
    lo, hi = np.searchsorted(seen + f0, [b.f + 0.4, min(until, b.f + TAIL_S * fps) + 0.1])
    if hi - lo < 3:
        return None
    pick = np.arange(lo, hi)
    t = (seen[pick] + f0 - b.f) / fps
    uv = tr.xy[seen[pick]]
    v, sure = came
    want = np.array([KEPT * v[0], KEPT * v[1], KEPT_UP * abs(v[2]), FALL])
    size = float(np.hypot(v[0], v[1]))
    sd = np.array([*(2 * [0.5 + (0.22 if sure else 0.6) * size]), 0.5 + 0.35 * abs(v[2]), FALL_SD])
    tol = np.hypot(tol_px[pick], 0.045 * eye.scale(nd.p))
    # the ball is at p + v t + g t^2 / 2: linear in (v, g) once multiplied by its depth
    base = eye.P[:, :3] @ nd.p + eye.P[:, 3]
    A = np.zeros((len(t), 2, 4))
    y = np.zeros((len(t), 2))
    for k in (0, 1):
        row = eye.P[k, :3] - uv[:, k, None] * eye.P[2, :3]
        A[:, k, :3], A[:, k, 3] = row * t[:, None], row[:, 2] * t * t / 2
        y[:, k] = uv[:, k] * base[2] - base[k]
    w = 1.0 / (base[2] * tol)
    A, y = (A * w[:, None, None]).reshape(-1, 4), (y * w[:, None]).ravel()
    many = min(1.0, 8.0 / len(t))
    x = np.linalg.solve(many * A.T @ A + np.diag(1 / sd**2), many * A.T @ y + want / sd**2)
    miss = float(np.minimum((A @ x - y) ** 2, 5.0).sum() / len(t)) + 0.35 * float((((x - want) / sd)[:3] ** 2).sum())
    return float(np.clip(1.0 - miss / 1.6, -1.0, 1.0)) * min(1.0, len(t) / (0.12 * fps))


def _search(nodes: list[Node], brks, tr: Track, f0: int, seen, tol_px, eye: Eye, fps: float) -> list[Chain]:
    """The chains worth the most together, in time order, with a rest between one and the next."""
    by: dict[tuple[int, int, int], list[int]] = {}
    for k, nd in enumerate(nodes):
        by.setdefault((nd.brk, nd.kind, nd.end), []).append(k)
    clear = np.array([clearness(b) if b.piece != arcmod.MAYBE else 0.0 for b in brks])
    before = np.r_[0.0, np.cumsum(clear)]
    P = np.array([nd.p for nd in nodes])
    cost = np.array([nd.cost for nd in nodes])
    # `best`: of the chain that ends with this node and of all those before it; `open_at`: what those before it cost
    best = np.full(len(nodes), np.inf)
    open_at = np.zeros(len(nodes))
    past = np.full(len(nodes), -1)  # the last node of the chain before this one's
    back = np.full(len(nodes), -1)
    done: list[tuple[float, float, int]] = []  # (time, cost, last node) of the best that is over by then
    info: list[tuple | None] = [None] * len(nodes)
    times = np.array([b.f for b in brks])
    turns = times[clear > 0.5]  # the clear breaks: what follows one is another flight
    came: list[tuple] = [(np.array([0.0, 0.0, -3.0]), False)] * len(nodes)  # how the ball arrives at a node
    tails: dict[int, float | None] = {}
    known = np.ones(len(nodes))  # how much of the flight that leads to a node was seen

    def closing(k: int) -> float:
        """What the ball seen after node `k` is worth, if the point ends there: it may refute a bounce, and it makes up
        for the flight nobody saw before one."""
        t = tails.get(k) or 0.0
        return WORTH * t * (1.0 if t < 0 else 1.0 - known[k])

    kinds_at: dict[int, list[tuple[int, int]]] = {}
    for i, kind, end in by:
        kinds_at.setdefault(i, []).append((kind, end))
    for j in sorted(kinds_at):
        over = [d for d in done if d[0] <= times[j] - REST_S * fps]
        idle, last = (over[-1][1], over[-1][2]) if over else (0.0, -1)
        for kind_b, end_b in kinds_at[j]:
            kb = by[j, kind_b, end_b]
            best[kb], open_at[kb], past[kb] = idle + START[kind_b] + cost[kb], idle, last
            for i in range(j - 1, -1, -1):
                T = (times[j] - times[i]) / fps
                if T > 2.0:
                    break
                skip = SKIP * float(before[j] - before[i + 1])
                for kind_a, end_a in kinds_at.get(i, []):
                    jump = JUMPS.get((kind_a, kind_b))
                    if jump is not None and (end_a == end_b) == jump[0] and jump[1] <= T <= jump[2]:
                        ka = by[i, kind_a, end_a]
                        a = ka[int(np.argmin(best[ka]))]
                        far = float(np.linalg.norm(P[a] - P[kb[0]])) / T
                        t = best[a] + skip + (HIDDEN_SERVED if kind_a == SERVE else HIDDEN) + _late(kind_a, kind_b, T)
                        for node in kb if far < 25.0 else ():
                            if t + cost[node] < best[node]:
                                best[node], back[node], info[node] = t + cost[node], a, jump[3:]
                                open_at[node], past[node] = open_at[a], past[a]
                                known[node] = 0.0
                                go = (P[node] - P[a]) / (0.65 * T)
                                came[node] = (np.array([0.5 * go[0], go[1], -3.0]), False)
                    rule = MOVES.get((kind_a, kind_b))
                    if rule is None or (end_a == end_b) != rule[0] or not rule[1] <= T <= rule[2]:
                        continue
                    ka = by[i, kind_a, end_a]
                    lo, hi = np.searchsorted(seen + f0, [times[i] + 0.4, times[j] - 0.4])
                    pick = np.arange(lo, hi)
                    if len(pick) > 14:
                        pick = pick[np.linspace(0, len(pick) - 1, 14).astype(int)]
                    fr = seen[pick]
                    mid = (P[ka].mean(axis=0) + P[kb].mean(axis=0)) / 2
                    tol = np.hypot(tol_px[pick], 0.045 * eye.scale(mid)) if len(pick) else np.zeros(0)
                    u = (fr + f0 - times[i]) / (times[j] - times[i])
                    miss, v0, vz1, net_z, speed, clear_of, fall = _flights(eye, P[ka], P[kb], T, u, tr.xy[fr], tol)
                    ok = (speed <= FASTEST) & clear_of
                    if kind_b in (BOUNCE, SERVED):
                        ok &= vz1 < 0
                    if kind_a in (BOUNCE, SERVED):
                        ok &= v0[..., 2] > 0
                    low = np.where(np.isfinite(net_z), np.maximum(0.0, NET_H - 0.04 - net_z), 0.0)
                    want = max(1.0, 0.8 * (times[j] - times[i]) - 1.0)
                    share = min(1.0, len(pick) / min(want, 14.0))
                    worth = np.maximum(WORTH * (1.0 - miss / 1.6), WORST) * share - 0.7 * (1.0 - share)
                    val = -worth + np.minimum(2.0, 15.0 * low) + np.where(ok, 0.0, np.inf)
                    tot = best[ka][:, None] + val + skip + _late(kind_a, kind_b, T)
                    r = np.argmin(tot, axis=0)
                    for c, node in enumerate(kb):
                        t = float(tot[r[c], c]) + cost[node]
                        if t < best[node]:
                            z = net_z[r[c], c]
                            best[node], back[node] = t, ka[r[c]]
                            open_at[node], past[node] = open_at[ka[r[c]]], past[ka[r[c]]]
                            known[node] = share
                            go = 0.9 * (P[node] - P[ka[r[c]]]) / T
                            came[node] = (np.array([go[0], go[1], float(vz1[r[c], c])]), True)
                            info[node] = (
                                float(np.clip(1.0 - miss[r[c], c] / 3.0, 0, 1)) * share,
                                float(speed[r[c], c]), float(fall[r[c], c]), float(z) if np.isfinite(z) else None,
                            )  # fmt: skip
        # the best that is over once this break is past: a chain that ends here, or what was the best before
        after = turns[np.searchsorted(turns, times[j] + 1.0) :]
        until = float(after[0]) if len(after) else np.inf
        for k in (k for kind, end in kinds_at[j] if kind == BOUNCE for k in by[j, kind, end]):
            tails[k] = _tail(nodes[k], brks[j], came[k], until, tr, f0, seen, tol_px, eye, fps)
        close = {k: float(best[k]) - closing(k) for ks in kinds_at[j] for k in by[(j, *ks)]}
        here = min(close, key=close.get)
        if close[here] < (done[-1][1] if done else 0.0):
            done.append((times[j], close[here], here))
    out: list[Chain] = []
    k = done[-1][2] if done else -1
    while k >= 0:
        chain, first = _chain(k, nodes, brks, float(open_at[k] - best[k]) + closing(k), back, info)
        chain.events[-1].tail = tails.get(k)
        if len(chain.events) > 1:  # a slow serve chooses between two readings: it does not make a rally doubtful
            a, b = chain.events[:2]
            chain.score += _late(a.kind, b.kind, (b.f - a.f) / fps) if a.kind == SERVE and not b.hidden else 0.0
        out.append(chain)
        k = int(past[first])
    return out[::-1]


def _chain(k: int, nodes: list[Node], brks, score: float, back: np.ndarray, info) -> tuple[Chain, int]:
    """The chain that ends with node `k`, and its first node."""
    path = [k]
    while back[path[-1]] >= 0:
        path.append(int(back[path[-1]]))
    path.reverse()
    evs = []
    for i, node in enumerate(path):
        nd = nodes[node]
        ev = Event(brks[nd.brk].f, nd.kind, nd.end, nd.p, brks[nd.brk].xy)
        evs.append(ev)
        if i + 1 == len(path):
            break
        nxt, got = nodes[path[i + 1]], info[path[i + 1]]
        if len(got) == 4:
            ev.fit, ev.speed, ev.fall, ev.net_z = got
        else:  # an event nobody saw: half way
            p, end = (nd.p + nxt.p) / 2, nd.end if got[1] else 1 - nd.end
            p[1] = (0.5 * NET_Y if end == 0 else 1.5 * NET_Y) if got[0] != HIT else (-0.4 if end == 0 else LENGTH + 0.4)
            p[2] = BALL_R if got[0] != HIT else 0.2
            f = (brks[nd.brk].f + brks[nxt.brk].f) / 2
            evs.append(Event(f, got[0], end, p, (brks[nd.brk].xy + brks[nxt.brk].xy) / 2, hidden=True))
    return Chain(evs, score), path[0]
