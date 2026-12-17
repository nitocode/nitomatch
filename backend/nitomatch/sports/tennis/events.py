"""Rallies and points from the ball's track and the players.

Rule based and explainable on purpose:
  * a turn of the ball's picture path (its direction or its speed changes at once) is a hit when the ball is within
    racket reach of a player, else a bounce (or a hit we cannot tell). Hits of a rally alternate ends: the chosen
    hits are the best chain (dynamic programming over the candidates) where consecutive hits change ends, at
    least 0.3 s and at most 3 s apart;
  * a rally = consecutive hits; it starts with a serve when its first hit is made from behind a baseline;
  * every flight is fitted in 3D (flight.py): where it bounces, its speed, its height over the net;
  * the rally's last shot decides it: it bounces in the right area and is not sent back (the hitter wins), or it
    is out, or in the net (the hitter loses). A serve alone that misses is a fault: the server serves again; two in
    a row are a double fault;
  * what each point tells the score decoder (scoring.decode): which end won it, which end served, from which half
    (deuce or advantage court). The decoder knows the change of ends, so it tells who stood where.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import ball as ballmod
from .court import ALLEY, LENGTH, NET_Y, SINGLES_WIDTH, WIDTH, Court, in_doubles, in_singles, service_box
from .flight import Flight, FlightFitter

MIN_GAP_S = 0.3  # between two hits of a rally (a volley exchange at the net)
MAX_GAP_S = 3.0  # a high lob takes ~2.5 s from racket to racket
SECOND_SERVE_S = 30.0  # a fault and the second serve
LINE_MARGIN = 0.03  # a ball touching the line is in (ball radius)
LAST_S = 1.6  # seconds of the last shot's flight explained by the physics


@dataclass
class Turn:
    f: int
    score: float  # how sharp the turn is (0 none, 1 clear)
    xy: np.ndarray  # picture point
    flip: bool  # the picture's vertical motion reverses


@dataclass
class Hit:
    f: int  # sample
    slot: int  # player slot (Players order)
    end: int  # 0: end A, 1: end B
    pos: np.ndarray  # hitter's feet, court metres
    img: np.ndarray  # ball in the picture
    score: float
    serve: bool = False
    flight: Flight | None = None
    kind: str = ""  # shots.py
    detail: dict = field(default_factory=dict)
    side: int = -1  # who hit it (0: A, 1: B), once the score tells who stood at each end

    def to_json(self, sps: float) -> dict:
        return {
            "t": round(self.f / sps, 2),
            "slot": self.slot,
            "end": self.end,
            "pos": [round(float(v), 2) for v in self.pos],
            "serve": self.serve,
            "kind": self.kind,
            **({"flight": self.flight.to_json(sps)} if self.flight is not None else {}),
            **self.detail,
        }


@dataclass
class Rally:
    hits: list[Hit]
    f_end: int  # last sample the ball is followed
    server_end: int | None = None  # the end the serve came from (None: no serve seen)
    deuce: bool | None = None  # served from the deuce court
    outcome: str = "unknown"  # in | out | net | unknown (the last shot)
    end_won: int | None = None  # the end that won the rally
    sure: float = 0.5
    fault: bool = False  # a serve alone that missed: the point goes on with a second serve

    @property
    def f0(self) -> int:
        return self.hits[0].f


@dataclass
class Point:
    rallies: list[Rally]  # 1, or 2 after a first-serve fault
    double_fault: bool = False

    @property
    def last(self) -> Rally:
        return self.rallies[-1]

    @property
    def f0(self) -> int:
        return self.rallies[0].f0

    @property
    def f1(self) -> int:
        return self.rallies[-1].f_end


# ------------------------------------------------------------------ the ball's turns
def _median3(xy: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Each seen point replaced by the median of itself and its seen neighbours: a lone wrong point (a blob next
    to the ball for one frame) would make two sharp turns."""
    out = xy.copy()
    idx = np.flatnonzero(seen)
    for j in range(1, len(idx) - 1):
        a, i, b = idx[j - 1], idx[j], idx[j + 1]
        if i - a <= 2 and b - i <= 2:
            out[i] = np.median(xy[[a, i, b]], axis=0)
    return out


def turns(xy: np.ndarray, seen: np.ndarray, sps: float) -> list[Turn]:
    """Samples where the ball's picture motion changes at once: the velocity over the k samples before against the
    k samples after (seen samples only), kept where it is the sharpest of its neighbourhood."""
    n = len(xy)
    k = max(2, int(round(0.1 * sps)))
    xy = _median3(xy, seen)
    sc = np.zeros(n)
    flip = np.zeros(n, bool)
    idx = np.flatnonzero(seen)
    pos = {int(i): j for j, i in enumerate(idx)}
    for i in idx:
        j = pos[int(i)]
        if j < k or j + k >= len(idx):
            continue
        a, b = idx[j - k], idx[j + k]
        if i - a > 3 * k or b - i > 3 * k:
            continue
        vb = (xy[i] - xy[a]) / (i - a)
        va = (xy[b] - xy[i]) / (b - i)
        nb, na = np.hypot(*vb), np.hypot(*va)
        if max(nb, na) < 1.0:  # hardly moving (a ball held, lying)
            continue
        cos = float(vb @ va) / max(nb * na, 1e-9)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        ratio = abs(np.log(max(na, 0.3) / max(nb, 0.3)))
        sc[i] = min(1.5, ang / 60.0 + ratio / np.log(2.5))
        flip[i] = vb[1] * va[1] < 0 and min(abs(vb[1]), abs(va[1])) > 0.5
    out = []
    w = max(2, int(round(0.12 * sps)))
    for i in np.flatnonzero(sc > 0.35):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        if sc[i] >= sc[lo:hi].max():
            out.append(Turn(int(i), float(sc[i]), xy[i].copy(), bool(flip[i])))
    return out


def reach_box(bbox: np.ndarray) -> np.ndarray:
    """Where a player's racket can meet the ball, in the picture, from the body box alone (no camera): widened by
    an arm and a racket on each side, raised for a serve or a smash."""
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    return np.array([x0 - 0.75 * h, y0 - 0.55 * h, x1 + 0.75 * h, y1 + 0.1 * h])


REACH_M = 1.8  # an arm and a racket, sideways
REACH_DEPTH_M = 1.0
REACH_TOP_M = 3.1  # a serve's contact


def reach_box3d(cam, pos: np.ndarray) -> np.ndarray:
    """The same from the camera: the picture box of the space a player standing at `pos` (court metres) can reach
    (REACH_M sideways, REACH_DEPTH_M forwards and backwards, up to REACH_TOP_M). Near the camera the body box
    alone would cover half the picture, the far court included."""
    x, y = float(pos[0]), float(pos[1])
    pts = np.array([[x + dx, y + dy, z] for dx in (-REACH_M, REACH_M) for dy in (-REACH_DEPTH_M, REACH_DEPTH_M)
                    for z in (0.05, REACH_TOP_M)])  # fmt: skip
    uv = cam.project(pts)
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])


def _inside(p: np.ndarray, box: np.ndarray) -> bool:
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def hit_candidates(tns: list[Turn], players, court: Court, cam=None) -> list[Hit]:
    out = []
    k = players.pos.shape[0]
    for t in tns:
        best = None
        for s in range(k):
            bb = players.bbox[s, t.f]
            pos = players.pos[s, t.f]
            if not np.isfinite(pos[0]):
                continue
            if cam is not None:
                box = reach_box3d(cam, pos)
            elif np.isfinite(bb[0]):
                box = reach_box(bb)
            else:
                continue
            if not _inside(t.xy, box):
                continue
            # closer to the body = likelier
            if np.isfinite(bb[0]):
                cx = (bb[0] + bb[2]) / 2
                h = bb[3] - bb[1]
                near = 1.0 - min(1.0, abs(t.xy[0] - cx) / (1.25 * h))
            else:
                near = 0.5
            sc = t.score * (0.6 + 0.4 * near) + (0.35 if t.flip else 0.0)
            if best is None or sc > best[0]:
                best = (sc, s)
        if best is None:
            continue
        s = best[1]
        out.append(Hit(f=t.f, slot=s, end=int(players.side[s]), pos=players.pos[s, t.f].copy(), img=t.xy,
                       score=best[0]))  # fmt: skip
    return out


# ------------------------------------------------------------------ which ball is ours
def _in_volume(cam, uv: np.ndarray, margin_x: float = 3.0) -> np.ndarray:
    """(n,) whether each pixel's viewing ray passes through the space our ball can be in: over our court and its
    run-off (margin_x sideways, 4 m in front of the near baseline to 6 m behind the far one), below 8 m."""
    Kinv = np.linalg.inv(cam.K)
    rays = (np.c_[uv, np.ones(len(uv))] @ Kinv.T) @ np.linalg.inv(cam.R).T
    c = cam.center
    ok = np.zeros(len(uv), bool)
    for i, d in enumerate(rays):
        lo, hi = 0.0, 1e4
        for axis, (a, b) in enumerate(((-margin_x, WIDTH + margin_x), (-4.0, LENGTH + 6.0), (0.0, 8.0))):
            if abs(d[axis]) < 1e-9:
                if not a <= c[axis] <= b:
                    lo, hi = 1, 0
                continue
            s1, s2 = (a - c[axis]) / d[axis], (b - c[axis]) / d[axis]
            lo, hi = max(lo, min(s1, s2)), min(hi, max(s1, s2))
        ok[i] = lo < hi
    return ok


def follow_ball(
    cands: list[np.ndarray], players, cam, sps: float, diag: float, court: Court | None = None
) -> ballmod.Track:
    """Our ball: several tracks through the candidates (the next court's ball flies too), cut into pieces; a piece
    scores for each sample it is seen and much more for each turn it makes within a player's reach, loses for
    samples that cannot be over our court; the best pieces that do not overlap make the track."""
    cands = ballmod.drop_static(cands, sps)
    reach = ballmod.row_reach(court, int(cam.height), sps) if court is not None else None
    trs = ballmod.several(cands, sps, diag, reach_rows=reach)
    ps = []
    max_gap = max(1, int(round(0.25 * sps)))
    for k, tr in enumerate(trs):
        inside = np.zeros(len(tr.seen), bool)
        idx = np.flatnonzero(tr.seen)
        if len(idx):
            inside[idx] = _in_volume(cam, tr.xy[idx])
        tns = turns(tr.xy, tr.seen, sps)
        hc = hit_candidates(tns, players, None, cam)
        hit_f = np.array([h.f for h in hc], int)
        for p in ballmod.pieces(tr, k, max_gap):
            sl = slice(p.f0, p.f1 + 1)
            n_seen = int(tr.seen[sl].sum())
            n_out = int((tr.seen[sl] & ~inside[sl]).sum())
            n_hits = int(((hit_f >= p.f0) & (hit_f <= p.f1)).sum())
            span = tr.xy[sl][tr.seen[sl]]
            moved = float(np.ptp(span[:, 0]) + np.ptp(span[:, 1])) if len(span) else 0.0
            p.score = 0.15 * n_seen - 0.6 * n_out + 3.0 * n_hits - (2.0 if moved < 0.02 * diag else 0.0)
            ps.append(p)
    return ballmod.assemble(trs, ballmod.choose_pieces(ps), len(cands))


def choose_hits(cands: list[Hit], sps: float, cost: float = 0.55) -> list[Hit]:
    """The best chain of hits: each kept hit gains its score minus `cost`; within MAX_GAP_S consecutive hits must
    change ends and be MIN_GAP_S apart."""
    cands = sorted(cands, key=lambda h: h.f)
    n = len(cands)
    best = np.zeros(n)
    back = np.full(n, -1)
    # best total of the chains that end before a given sample ("closed": anything earlier than MAX_GAP_S)
    prefix_best = np.zeros(n + 1)
    prefix_arg = np.full(n + 1, -1)
    gmin, gmax = MIN_GAP_S * sps, MAX_GAP_S * sps
    for j, h in enumerate(cands):
        gain = h.score - cost
        # start after any chain that ended long enough ago
        lo = 0
        while lo < j and h.f - cands[lo].f > gmax:
            lo += 1
        # chains whose last hit is before lo are "closed"
        bj, bk = prefix_best[lo], prefix_arg[lo]
        for i in range(lo, j):
            g = cands[i]
            dt = h.f - g.f
            if dt < gmin or g.end == h.end:
                continue
            if best[i] > bj:
                bj, bk = best[i], i
        best[j] = bj + gain
        back[j] = bk
        prefix_best[j + 1] = max(prefix_best[j], best[j])
        prefix_arg[j + 1] = prefix_arg[j] if prefix_best[j] >= best[j] else j
    # the overall best end: the best chain value at the end; walk back
    if not n:
        return []
    j = int(prefix_arg[n])
    chosen = []
    while j >= 0:
        chosen.append(cands[j])
        j = int(back[j])
    chosen.reverse()
    # a closed chain may have been reached through prefix links that skip same-end conflicts: keep the order
    return chosen


# ------------------------------------------------------------------ rallies
def _is_serve(h: Hit) -> bool:
    x, y = h.pos
    behind = y < 1.2 if h.end == 0 else y > LENGTH - 1.2
    deep = y > -2.5 if h.end == 0 else y < LENGTH + 2.5
    return bool(behind and deep and ALLEY - 1.0 <= x <= WIDTH - ALLEY + 1.0)


def _deuce(h: Hit) -> bool:
    """Served from the deuce (right-hand) court: x runs to the right of a player at end A facing the net."""
    return bool(h.pos[0] > WIDTH / 2) if h.end == 0 else bool(h.pos[0] < WIDTH / 2)


def rallies_from(hits: list[Hit], seen: np.ndarray, sps: float) -> list[Rally]:
    out: list[list[Hit]] = []
    for h in hits:
        if out and h.f - out[-1][-1].f <= MAX_GAP_S * sps and h.end != out[-1][-1].end:
            out[-1].append(h)
        else:
            out.append([h])
    rallies = []
    n = len(seen)
    for i, hs in enumerate(out):
        # the ball is followed after the last hit until it is lost for good (0.5 s), at most MAX_GAP_S
        f = hs[-1].f
        stop = min(n - 1, f + int(MAX_GAP_S * sps))
        if i + 1 < len(out):
            stop = min(stop, out[i + 1][0].f - 1)
        last = f
        gap = int(0.5 * sps)
        for g in range(f + 1, stop + 1):
            if seen[g]:
                last = g
            elif g - last > gap:
                break
        r = Rally(hits=hs, f_end=last)
        first = hs[0]
        if _is_serve(first):
            first.serve = True
            r.server_end = first.end
            r.deuce = _deuce(first)
        rallies.append(r)
    return rallies


def _obs(track_xy, seen, f0, f1):
    fs = np.arange(f0 + 1, f1 + 1)
    fs = fs[seen[fs]] if len(fs) else fs
    return fs, track_xy[fs]


def fit_flights(rallies: list[Rally], players, fitter: FlightFitter, xy: np.ndarray, seen: np.ndarray) -> None:
    for r in rallies:
        for a, h in enumerate(r.hits):
            nxt = r.hits[a + 1] if a + 1 < len(r.hits) else None
            z0 = 2.6 if h.serve else 1.0
            start = (h.pos, z0, 1.2, 0.5 if h.serve else 0.7)
            if nxt is not None:
                f1 = nxt.f
                end = (nxt.pos, 1.0, 1.5, 0.8)
                target = nxt.pos
            else:
                # the last shot: until the ball is lost, at most LAST_S (then it hits the fence, rolls, is caught)
                f1 = min(r.f_end, h.f + int(LAST_S * fitter.fps))
                end = None
                target = np.array([WIDTH / 2, LENGTH - 3.0 if h.end == 0 else 3.0])
            fs, uv = _obs(xy, seen, h.f, f1)
            if f1 - h.f < 3 or len(fs) < 3:
                continue
            h.flight = fitter.fit(h.f, f1, fs, uv, start, end, target)


def judge(r: Rally, court: Court) -> None:
    """In, out or net, for the rally's last shot; who won it."""
    h = r.hits[-1]
    fl = h.flight
    opp = 1 - h.end
    if fl is None or not fl.ok:
        r.outcome, r.end_won, r.sure = "unknown", None, 0.5
        return
    nc = fl.net_clearance
    if nc is None or nc < -0.05:
        r.outcome = "net"
    elif fl.bounce is None:
        r.outcome = "unknown"
    else:
        x, y = fl.bounce
        if h.serve and len(r.hits) == 1 and r.deuce is not None:
            x0, x1, y0, y1 = service_box(h.end, r.deuce)
            good = x0 - LINE_MARGIN <= x <= x1 + LINE_MARGIN and y0 - LINE_MARGIN <= y <= y1 + LINE_MARGIN
        else:
            on_side = y > NET_Y if h.end == 0 else y < NET_Y
            good = on_side and in_singles(x, y, LINE_MARGIN)
        r.outcome = "in" if good else "out"
    if r.outcome == "unknown":
        r.end_won, r.sure = None, 0.5
        return
    r.end_won = h.end if r.outcome == "in" else opp
    sure = 0.8 if fl.bounce_seen or r.outcome == "net" else 0.68
    if r.outcome == "in":
        sure -= 0.08  # the opponent may have touched it without our seeing it
    r.sure = sure
    r.fault = bool(len(r.hits) == 1 and r.hits[0].serve and r.outcome in ("out", "net"))


def points_from(rallies: list[Rally], sps: float) -> list[Point]:
    pts: list[Point] = []
    i = 0
    while i < len(rallies):
        r = rallies[i]
        if r.fault and i + 1 < len(rallies):
            nx = rallies[i + 1]
            if nx.server_end == r.server_end and nx.deuce == r.deuce and nx.f0 - r.f_end <= SECOND_SERVE_S * sps:
                p = Point([r, nx], double_fault=nx.fault)
                pts.append(p)
                i += 2
                continue
        pts.append(Point([r]))
        i += 1
    return pts


def point_clue(p: Point) -> dict:
    """What the point tells the score decoder (scoring.Clue's fields)."""
    r = p.last
    first = p.rallies[0]
    clue: dict = {}
    if first.server_end is not None:
        clue["server_end"] = first.server_end
        clue["deuce"] = first.deuce
    if p.double_fault and first.server_end is not None:
        clue["p_end0"] = 0.2 if first.server_end == 0 else 0.8
    elif r.fault and len(p.rallies) == 1:
        # a fault and no second serve seen: probably a point we only half saw
        clue["p_end0"] = 0.5
    elif r.end_won is not None:
        clue["p_end0"] = r.sure if r.end_won == 0 else 1 - r.sure
    return clue


def read(players, court: Court, fitter: FlightFitter, xy: np.ndarray, seen: np.ndarray, sps: float):
    """Everything above: (turns, hits, rallies, points)."""
    tns = turns(xy, seen, sps)
    cands = hit_candidates(tns, players, court, fitter.cam)
    hits = choose_hits(cands, sps)
    rallies = rallies_from(hits, seen, sps)
    fit_flights(rallies, players, fitter, xy, seen)
    for r in rallies:
        judge(r, court)
    points = points_from(rallies, sps)
    return tns, hits, rallies, points


__all__ = [
    "Hit",
    "Point",
    "Rally",
    "Turn",
    "choose_hits",
    "hit_candidates",
    "in_doubles",
    "point_clue",
    "points_from",
    "rallies_from",
    "read",
    "SINGLES_WIDTH",
]
