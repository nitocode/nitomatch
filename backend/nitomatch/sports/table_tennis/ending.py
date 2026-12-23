"""How a rally ends: the ways it may have ended, each tried against the ball seen.

The last ball of a point is the hardest one to follow: often a smash, seen on three or four pictures, then a ball in the
net or on the floor. The path read so far stops there, and who won hangs on what follows. So every way to end is played
out from the last bounce that was read, as a ball flies: left alone by the player; given back into the net, out, or good
and left alone in turn; or that last bounce was none, the ball being in the net or past the table. Flights are drawn at
random, the best are kept and drawn again closer (a particle search), and each way is worth the ball seen along its best
flight. Their gaps give how sure the winner is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .table import BALL_R, FLOOR_Z, LENGTH, NET_H, NET_Y, POST_OUT, WIDTH

LOOK_S = 1.1  # the ball is looked at this long after the last bounce read
DRAWS = 600
KEEP = 40
ROUNDS = 5
SEEN = 2.0  # what a ball seen where a flight says is worth
UNSEEN = 0.35  # what it costs when it is not seen there, less for a fast one
NEAR_PX, NEAR_M = 4.0, 0.045  # how close is there: pixels, and metres at the table
SOFT = 0.6  # a gap of 1 / SOFT between two ways makes one e times likelier
# the ways to end, with what each costs before looking: the more numbers it has to fit with, the more it must explain
KEPT, BACK_NET, BACK_OUT, BACK_IN, NET, OUT = range(6)
PRIOR = {KEPT: 0.0, BACK_NET: 6.0, BACK_OUT: 4.0, BACK_IN: 8.0, NET: -2.0, OUT: -2.0}
G = 9.8


@dataclass
class Ending:
    way: int
    lost: float  # 0..1: how likely the player at the last bounce read lost the point
    hit: tuple[float, np.ndarray] | None = None  # the stroke that gave the ball back: seconds, place
    land: tuple[float, np.ndarray] | None = None  # where that ball bounced
    worth: dict | None = None
    other: Ending | None = None  # the best ending with the other winner


class Sight:
    """The balls seen around the end of a rally, as arrays: frames `t` (seconds), their candidates and peaks."""

    def __init__(self, cands: list[np.ndarray], f0: int, eye, fps: float, most: int = 4):
        self.eye = eye
        self.fps = fps
        rows = cands
        self.t = np.arange(f0, f0 + len(rows)) / fps
        self.xy = np.full((most, len(rows), 2), -1e5, np.float32)
        self.s = np.zeros((most, len(rows)), np.float32)
        for i, c in enumerate(rows):
            c = c[np.argsort(-c[:, 2])][:most] if len(c) else c
            self.xy[: len(c), i], self.s[: len(c), i] = c[:, :2], c[:, 2]

    def worth(self, p: np.ndarray, loose: float) -> np.ndarray:
        """What the paths `p` (n, frames, 3) are worth; `loose` widens what counts as there."""
        P = self.eye.P.astype(np.float32)
        h = p.astype(np.float32) @ P[:, :3].T + P[:, 3]
        z = np.maximum(h[..., 2], 0.3)
        uv = h[..., :2] / z[..., None]
        scale = float(np.linalg.norm(self.eye.P[0, :3])) / z
        near = loose * (NEAR_PX + NEAR_M * scale)
        hit = np.zeros(z.shape, np.float32)
        for xy, s in zip(self.xy, self.s):  # one candidate of each frame after the other
            d2 = ((uv - xy) ** 2).sum(-1) / near**2
            np.maximum(hit, s * np.exp(-0.5 * np.minimum(d2, 50.0)), out=hit)
        step = np.linalg.norm(np.diff(uv, axis=1, append=uv[:, -1:]), axis=-1)
        missed = UNSEEN * (self.s.max(axis=0) > 0.2)  # where no ball at all is seen, nothing is said
        return (SEEN * hit - missed * (1.0 - hit) / (1.0 + (step / 45.0) ** 2)).sum(axis=1)


def _fly(p0, v0, g, dt):
    """Places `dt` (n, frames) seconds after `p0`, thrown at `v0`, pulled down by `g`."""
    p = p0[:, None] + v0[:, None] * dt[..., None]
    p[..., 2] -= 0.5 * g[:, None] * dt**2
    return p


def _drop(p: np.ndarray, p0, v0, g, dt) -> np.ndarray:
    """The same flights once they meet the floor: they bounce there, lower."""
    vz, h = v0[:, 2], p0[:, 2] - (FLOOR_Z + BALL_R)
    t = (vz + np.sqrt(np.maximum(vz**2 + 2 * g * h, 0.0))) / g
    late = dt - t[:, None]
    down = np.abs(vz - g * t) * 0.72
    z = FLOOR_Z + BALL_R + np.maximum(0.0, down[:, None] * late - 0.5 * g[:, None] * late**2)
    p[..., 2] = np.where(late > 0, z, p[..., 2])
    return p


class _Try:
    """One way to end: its numbers are drawn between `lo` and `hi`; `path` turns them into the ball's places."""

    def __init__(self, way: int, ctx: _Context):
        self.way, self.c = way, ctx
        c = ctx
        frame = 1.0 / c.fps
        span = [(-frame, frame), (-0.08, 0.08), (-0.08, 0.08), (3.0, 32.0)]  # the last flight read: its end, its pull
        rest = [(0.45, 1.15), (0.45, 1.15), (0.5, 1.05), (7.0, 13.0)]  # what the table left of its speed
        back = [(0.04, 1.0)]  # when it was given back
        net = [(0.05, 0.7), (-0.1, WIDTH + 0.1), (0.0, NET_H + 0.01), (-0.9, 0.3), (-0.3, 0.3)]
        out = [(-7.0, 7.0), (-3.0, 24.0), (-3.0, 7.0), (5.0, 25.0)]
        good = [(0.1, 0.95), (0.0, WIDTH), (0.0, NET_Y), (4.0, 32.0), *rest]
        self.dims = np.array(
            {
                KEPT: span + rest,
                BACK_NET: span + rest + back + net,
                BACK_OUT: span + rest + back + out,
                BACK_IN: span + rest + back + good,
                NET: net,
                OUT: out,
            }[way]
        )

    def path(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        """(places (n, frames, 3), cost of each draw, what is worth telling)."""
        c, t = self.c, self.c.sight.t
        n = len(x)
        a = np.broadcast_to(c.p0, (n, 3))
        if self.way in (NET, OUT):
            toward = 1.0 if c.p0[1] < c.pb[1] else -1.0
            dt = np.broadcast_to(np.maximum(t - c.t0, 0.0), (n, len(t)))
            p, cost, _ = (self._net if self.way == NET else self._out)(a, x, dt, toward)
            return p, cost, {}
        tb = c.tb + x[:, 0]
        b = np.stack([c.pb[0] + x[:, 1], c.pb[1] + x[:, 2], np.full(n, BALL_R)], axis=1)
        T = np.maximum(tb - c.t0, 0.04)
        g = x[:, 3]
        v0 = (b - a) / T[:, None]
        v0[:, 2] += 0.5 * g * T
        p = _fly(a, v0, g, np.maximum(t - c.t0, 0.0)[None].repeat(n, 0))
        v1 = np.stack([v0[:, 0] * x[:, 4], v0[:, 1] * x[:, 5], np.abs(v0[:, 2] - g * T) * x[:, 6]], axis=1)
        g1 = x[:, 7]
        dt = np.maximum(t[None] - tb[:, None], 0.0)
        q = _drop(_fly(b, v1, g1, dt), b, v1, g1, dt)
        p = np.where((t[None] > tb[:, None])[..., None], q, p)
        cost = 0.02 * (g - 11.0) ** 2 / 9.0 + np.where(v0[:, 2] - g * T < 0, 0.0, 3.0)
        if self.way == KEPT:
            return p, cost, {}
        th = x[:, 8]
        h = _fly(b, v1, g1, th[:, None])[:, 0]
        # the player gives the ball back from where they can be: not under the table, nor from the wrong side
        toward = 1.0 if c.pb[1] < NET_Y else -1.0
        behind = -h[:, 1] if toward > 0 else h[:, 1] - LENGTH
        cost = cost + 8.0 * np.maximum(0.0, -0.45 - h[:, 2]) + 3.0 * np.maximum(0.0, -behind - 1.1)
        cost = cost + 4.0 * np.maximum(0.0, behind - 3.5) + c.reach_cost(tb + th, h, 0 if toward > 0 else 1)
        start = tb + th
        dt = np.maximum(t[None] - start[:, None], 0.0)
        play = {BACK_NET: self._net, BACK_OUT: self._out, BACK_IN: self._good}[self.way]
        q, more, land = play(h, x[:, 9:], dt, toward)
        p = np.where((t[None] > start[:, None])[..., None], q, p)
        told = {"hit": (start, h)}
        if land is not None:
            told["land"] = (start + land[0], land[1])
        return p, cost + more, told

    def draw(self, rng, n: int) -> np.ndarray:
        """First draws: at random, then led by the balls seen. One of them is taken for a ball of the last flight, on
        the table, at the net or somewhere on its way."""
        lo, hi = self.dims.T
        x = rng.uniform(lo, hi, (n, len(lo)))
        c = self.c
        j, i = np.nonzero(c.sight.s > 0.25)
        if self.way == KEPT or not len(i):
            return x
        own = self.way in (NET, OUT)
        at = 0 if own else 9  # where the numbers of the last flight start
        toward = 1.0 if (c.p0[1] < c.pb[1] if own else c.pb[1] < NET_Y) else -1.0
        if own:
            start, h = np.full(n, c.t0), np.broadcast_to(c.p0, (n, 3))
        else:  # on its way from the last bounce, as it left the table
            x[:, 4:8] = (0.8, 0.8, 0.85, 10.0) + rng.normal(size=(n, 4)) * (0.12, 0.12, 0.08, 0.8)
            x[:, :3] *= 0.3
            x[:, 3] = np.clip(11.0 + rng.normal(size=n) * 5, lo[3], hi[3])
            x = np.clip(x, lo, hi)
            _, _, told = self.path(x)
            start, h = told["hit"]
        k = rng.integers(0, len(i), n)
        seen_t, xy = c.sight.t[i[k]], c.sight.xy[j[k], i[k]]
        d = np.concatenate([xy, np.ones((n, 1))], axis=1) @ c.sight.eye.back.T
        eye = c.sight.eye.c
        T = seen_t - start
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.way == BACK_IN:
                q = eye + (BALL_R - eye[2]) / d[:, 2:3] * d
                far = (q[:, 1] - NET_Y) * toward
                ok = (T > 0.08) & (q[:, 0] > -0.1) & (q[:, 0] < WIDTH + 0.1) & (far > -0.05) & (far < NET_Y + 0.1)
                x[ok, at : at + 3] = np.stack([T, q[:, 0], far], axis=1)[ok]
                x[ok, at + 3] = np.clip(12.0 + rng.normal(size=int(ok.sum())) * 6, 4.0, 32.0)
                x[ok, at + 4 : at + 8] = (0.8, 0.8, 0.85, 10.0) + rng.normal(size=(int(ok.sum()), 4)) * 0.1
            elif self.way in (BACK_NET, NET):
                q = eye + (NET_Y - 0.03 * toward - eye[1]) / d[:, 1:2] * d
                ok = (T > 0.05) & (q[:, 0] > -0.15) & (q[:, 0] < WIDTH + 0.15) & (q[:, 2] > -0.05) & (q[:, 2] < 0.2)
                x[ok, at : at + 3] = np.stack([T, q[:, 0], q[:, 2]], axis=1)[ok]
            else:
                # how far along the ray: about where the ball would be, going straight on
                y = h[:, 1] + toward * rng.uniform(0.3, 4.5, n)
                q = eye + (y - eye[1])[:, None] / d[:, 1:2] * d
                g = rng.uniform(6.0, 18.0, n)
                v = (q - h) / T[:, None]
                v[:, 2] += 0.5 * g * T
                ok = (T > 0.06) & np.isfinite(v).all(axis=1)
                x[ok, at : at + 4] = np.stack([v[:, 0], toward * v[:, 1], v[:, 2], g], axis=1)[ok]
        return np.clip(x, lo, hi)

    @staticmethod
    def _net(a, x, dt, toward):
        """Into the net, then down beside it on the hitter's side."""
        n = len(x)
        T = x[:, 0]
        to = np.stack([x[:, 1], np.full(n, NET_Y - 0.03 * toward), np.maximum(x[:, 2], BALL_R)], axis=1)
        g = np.full(n, G + 2.0)
        v = (to - a) / T[:, None]
        v[:, 2] += 0.5 * g * T
        p = _fly(a, v, g, dt)
        late = np.maximum(dt - T[:, None], 0.0)
        q = np.empty_like(p)
        slow = 1.0 - np.exp(-late / 0.6)
        q[..., 0] = to[:, None, 0] + x[:, 4, None] * 0.6 * slow
        q[..., 1] = to[:, None, 1] + toward * np.minimum(x[:, 3], 0.0)[:, None] * 0.6 * slow
        q[..., 2] = np.maximum(BALL_R, to[:, None, 2] - 0.5 * G * late**2)
        p = np.where((dt > T[:, None])[..., None], q, p)
        speed = np.linalg.norm(v, axis=1)
        cost = 0.4 * np.maximum(0.0, speed - 28.0) + 4.0 * np.maximum(0.0, (a[:, 1] - NET_Y) * toward)
        low = np.min(np.where(_over_table(p) & (dt <= T[:, None]), p[..., 2], 9.0), axis=1)
        return p, cost + 20.0 * np.maximum(0.0, -low), None

    @staticmethod
    def _out(a, x, dt, toward):
        """Anywhere but on the other half: over the end, wide, or straight down."""
        v = np.stack([x[:, 0], toward * x[:, 1], x[:, 2]], axis=1)
        g = x[:, 3]
        p = _drop(_fly(a, v, g, dt), a, v, g, dt)
        # where it comes down to the table's height: not on the other half, and over or around the net before
        t = (v[:, 2] + np.sqrt(np.maximum(v[:, 2] ** 2 + 2 * g * (a[:, 2] - BALL_R), 0.0))) / g
        real = v[:, 2] ** 2 + 2 * g * (a[:, 2] - BALL_R) > 0
        at = a[:, :2] + v[:, :2] * t[:, None]
        far = (at[:, 1] - NET_Y) * toward
        inside = np.minimum(np.minimum(at[:, 0], WIDTH - at[:, 0]), np.minimum(far, NET_Y - far))
        cost = np.where(real, 60.0 * np.maximum(0.0, inside + 0.02), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            tn = np.where(np.abs(v[:, 1]) > 0.1, (NET_Y - a[:, 1]) / v[:, 1], -1.0)
        zn, xn = a[:, 2] + v[:, 2] * tn - 0.5 * g * tn**2, a[:, 0] + v[:, 0] * tn
        meets = (tn > 0) & (xn > -POST_OUT) & (xn < WIDTH + POST_OUT) & (zn < NET_H) & (zn > FLOOR_Z)
        return p, cost + np.where(meets, 6.0, 0.0), None

    @staticmethod
    def _good(a, x, dt, toward):
        """On the other half, and on from there."""
        n = len(x)
        T, g = x[:, 0], x[:, 3]
        y = NET_Y + toward * x[:, 2]
        b = np.stack([x[:, 1], y, np.full(n, BALL_R)], axis=1)
        v = (b - a) / T[:, None]
        v[:, 2] += 0.5 * g * T
        p = _fly(a, v, g, dt)
        v1 = np.stack([v[:, 0] * x[:, 4], v[:, 1] * x[:, 5], np.abs(v[:, 2] - g * T) * x[:, 6]], axis=1)
        late = np.maximum(dt - T[:, None], 0.0)
        q = _drop(_fly(b, v1, x[:, 7], late), b, v1, x[:, 7], late)
        p = np.where((dt > T[:, None])[..., None], q, p)
        with np.errstate(divide="ignore", invalid="ignore"):
            tn = np.where(np.abs(v[:, 1]) > 0.1, (NET_Y - a[:, 1]) / v[:, 1], 0.0)
        zn = a[:, 2] + v[:, 2] * tn - 0.5 * g * tn**2
        speed = np.linalg.norm(v, axis=1)
        cost = 25.0 * np.maximum(0.0, NET_H - 0.02 - zn) + 0.5 * np.maximum(0.0, speed - 30.0)
        cost = cost + np.where(v[:, 2] - g * T < 0, 0.0, 5.0) + 0.02 * (g - 11.0) ** 2 / 9.0
        return p, cost, (T, b)


def _over_table(p: np.ndarray) -> np.ndarray:
    return (p[..., 0] > 0) & (p[..., 0] < WIDTH) & (p[..., 1] > 0) & (p[..., 1] < LENGTH)


@dataclass
class _Context:
    sight: Sight
    fps: float
    t0: float  # the event before the last bounce read, and that bounce: seconds, places
    p0: np.ndarray
    tb: float
    pb: np.ndarray
    players: object

    def reach_cost(self, t: np.ndarray, h: np.ndarray, end: int) -> np.ndarray:
        """A ball is given back by a player who can reach it."""
        slot = next((k for k, s in enumerate(self.players.side) if int(s) == end), None)
        if slot is None:
            return np.zeros(len(t))
        f = int(np.clip(round(float(np.median(t)) * self.fps), 0, self.players.pos.shape[1] - 1))
        pos = self.players.near(slot, f)
        if pos is None:
            return np.zeros(len(t))
        return 2.0 * np.maximum(0.0, np.linalg.norm(h[:, :2] - pos, axis=1) - 1.5)


def judge(cands, start: int, t0: float, p0, tb: float, pb, until: float, players, eye, fps: float) -> Ending | None:
    """How the point ended after a ball that left `p0` at `t0` and bounced (or so it was read) at `pb` at `tb`.
    `cands`: the candidates of the frames from `start` on; `until`: the seconds from which the pictures are another
    point's."""
    f0, f1 = int(np.ceil(t0 * fps)) + 1, int(min(tb + LOOK_S, until) * fps)
    f1 = min(f1, start + len(cands))
    if f1 - f0 < 4:
        return None
    ctx = _Context(
        Sight(cands[f0 - start : f1 - start], f0, eye, fps),
        fps,
        t0,
        np.asarray(p0, float),
        tb,
        np.asarray(pb, float),
        players,
    )
    rng = np.random.default_rng(0)
    best: dict[int, tuple[float, dict]] = {}
    for way in PRIOR:
        best[way] = _search(_Try(way, ctx), rng)
    worth = {w: v - PRIOR[w] for w, (v, _) in best.items()}
    e = np.exp(SOFT * (np.array([worth[w] for w in PRIOR]) - max(worth.values())))
    part = dict(zip(PRIOR, e / e.sum()))
    lost = part[KEPT] + part[BACK_NET] + part[BACK_OUT]
    lost = float(np.clip(lost, 0.02, 0.98))
    ends = []
    for ways in ((KEPT, BACK_NET, BACK_OUT), (BACK_IN, NET, OUT)):
        way = max(ways, key=worth.get)
        told = best[way][1]
        ends.append(Ending(way, lost, told.get("hit"), told.get("land"), worth))
    got, other = ends if lost > 0.5 else ends[::-1]
    got.other = other
    return got


def _search(way: _Try, rng) -> tuple[float, dict]:
    lo, hi = way.dims.T
    x = way.draw(rng, 3 * DRAWS)
    kept, value = np.zeros((0, len(lo))), np.zeros(0)
    for k in range(ROUNDS):
        loose = 1.0 + 2.5 * (1.0 - k / (ROUNDS - 1)) ** 1.5
        if len(kept):  # judged again, more strictly
            p, cost, _ = way.path(kept)
            value = way.c.sight.worth(p, loose) - cost
        p, cost, _ = way.path(x)
        x, value = np.r_[kept, x], np.r_[value, way.c.sight.worth(p, loose) - cost]
        order = np.argsort(-value)[:KEEP]
        kept, value = x[order], value[order]
        if k + 1 < ROUNDS:
            width = (hi - lo) * 0.12 * 0.55**k
            x = kept[rng.integers(0, len(kept), DRAWS)] + rng.normal(size=(DRAWS, len(lo))) * width
            x = np.clip(x, lo, hi)
    _, _, told = way.path(kept[:1])
    return float(value[0]), {k: (float(t[0]), p[0]) for k, (t, p) in told.items()}
