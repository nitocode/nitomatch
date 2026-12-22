"""Rallies and points from the chains of hits and bounces (reading.py).

* a rally starts with a serve when its first shot is met overhead from behind a baseline; a rally whose ball was
  lost for a moment is put together again;
* every flight is fitted in 3D (flight.py), from the racket to the bounce seen: its speed, its height over the net;
* the rally's last shot decides it: it bounces in the right area and is not sent back (the hitter wins), or it
  is out, or in the net (the hitter loses). A serve alone that misses is a fault: the server serves again; two in
  a row are a double fault;
* what each point tells the score decoder (scoring.decode): which end won it, which end served, from which half
  (deuce or advantage court). The decoder knows the change of ends, so it tells who stood where.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import erf

import numpy as np

from .court import ALLEY, LENGTH, NET_Y, WIDTH, Court, in_doubles, in_singles, service_box
from .flight import Flight, FlightFitter
from .reading import BOUNCE, HIT, Chain, read_ball
from .shots import Gesture, gesture

SECOND_SERVE_S = 30.0  # a fault and the second serve
LINE_MARGIN = 0.03  # a ball touching the line is in (ball radius)
LAST_S = 1.6  # seconds of the last shot's flight explained by the physics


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
    p: np.ndarray | None = None  # the ball at the contact, court metres
    bounced: bool | None = None  # the ball bounced before this hit (None: the rally's first)
    landed: tuple[float, float, float] | None = None  # the bounce seen after it: sample, x, y (metres)
    gesture: Gesture | None = None  # shots.py
    rackets: list = field(default_factory=list)  # racket.py: the racket in the hitter's hands around the contact

    @property
    def landing(self) -> tuple[float, float] | None:
        """Where it bounced: the flight's (the ground point and the physics together), else the point seen."""
        if self.landed is None:
            return None
        if self.flight is not None and self.flight.ok and self.flight.bounce is not None:
            return self.flight.bounce
        return self.landed[1], self.landed[2]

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
    net: bool = False  # the last shot was stopped by the net
    twice: bool = False  # the last shot bounced twice
    trust: float = 0.0  # how well the chain explains the ball (reading.py)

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


# ------------------------------------------------------------------ from the chains read to rallies
def _is_serve(h: Hit, looks: float) -> bool:
    """The first shot of a rally, met overhead from behind the baseline, on the server's half of it."""
    x, y = h.pos
    behind = y < 1.2 if h.end == 0 else y > LENGTH - 1.2
    deep = y > -3.0 if h.end == 0 else y < LENGTH + 3.0
    return bool(looks > 0.15 and behind and deep and ALLEY - 1.0 <= x <= WIDTH - ALLEY + 1.0)


def _deuce(h: Hit) -> bool:
    """Served from the deuce (right-hand) court: x runs to the right of a player at end A facing the net."""
    return bool(h.pos[0] > WIDTH / 2) if h.end == 0 else bool(h.pos[0] < WIDTH / 2)


def rally_of(chain: Chain, n: int) -> Rally:
    """A chain of events as a rally: every hit with the bounce of its flight."""
    hits: list[Hit] = []
    net = second = False
    for e in chain.events:
        if e.kind == HIT:
            before = hits[-1] if hits else None
            hits.append(
                Hit(
                    f=int(np.clip(round(e.f), 0, n - 1)),
                    slot=e.slot,
                    end=e.end,
                    pos=e.feet.copy(),
                    img=e.xy.copy(),
                    score=e.score,
                    p=e.p.copy(),
                    bounced=None if before is None else before.landed is not None,
                )
            )
            if len(hits) == 1:
                hits[0].serve = _is_serve(hits[0], e.serve)
        elif e.kind == BOUNCE:
            if hits[-1].landed is None:
                hits[-1].landed = (float(e.f), float(e.p[0]), float(e.p[1]))
            else:
                second = True
        else:
            net = True
    r = Rally(hits=hits, f_end=min(n - 1, int(np.ceil(chain.events[-1].f))), net=net, twice=second, trust=chain.score)
    _serve_of(r)
    return r


def _serve_of(r: Rally) -> None:
    first = r.hits[0]
    r.server_end = first.end if first.serve else None
    r.deuce = _deuce(first) if first.serve else None


JOIN_S = 3.2  # two parts of a rally, the ball lost between them
LONG_JOIN_S = 4.0  # the same, the second part long and sure: alone, it would be a point without a serve


def rallies_from(chains: list[Chain], court: Court, n: int, sps: float) -> list[Rally]:
    """The rallies of the video. A chain that does not start with a serve goes on with the rally before it when that
    one was not over (the ball was lost for a moment); else it is kept only when it is long enough to be a rally
    whose serve was not seen: between the points, balls are hit back to the server."""
    out: list[Rally] = []
    for c in chains:
        r = rally_of(c, n)
        before = out[-1] if out else None
        if not r.hits[0].serve:
            # a long exchange just after a rally that looked over: it was not, a new point starts with a serve
            goes_on = len(r.hits) >= 3 and r.trust >= 4.0
            near = (LONG_JOIN_S if goes_on else JOIN_S) * sps
            if before is not None and r.f0 - before.f_end <= near and (goes_on or not _over(before)):
                before.hits += r.hits
                before.f_end, before.net, before.twice = r.f_end, r.net, r.twice
                before.trust += r.trust
                continue
            if not goes_on:
                continue
        elif len(r.hits) == 1 and r.hits[0].landed is None and not r.net and r.trust < 0.8:
            continue
        out.append(r)
    return out


def _over(r: Rally) -> bool:
    """The rally ended for sure at its last event."""
    if r.net or r.twice:
        return True
    good = _landed_in(r, len(r.hits) - 1, margin=0.8)
    return good is False


def _landed_in(r: Rally, i: int, margin: float = LINE_MARGIN) -> bool | None:
    """Whether shot `i` bounced in (None: no bounce seen). `margin`: metres around the lines still taken as in."""
    h = r.hits[i]
    at = h.landing
    if at is None:
        return None
    x, y = at
    if i == 0 and h.serve and r.deuce is not None:
        x0, x1, y0, y1 = service_box(h.end, r.deuce)
        return bool(x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin)
    on_side = y > NET_Y if h.end == 0 else y < NET_Y
    return bool(on_side and in_singles(x, y, margin))


def stop_at_faults(r: Rally) -> None:
    """A serve or a shot that landed well out ends the rally, whatever is hit after it: a returned fault is common."""
    for i in range(len(r.hits) - 1):
        good = _landed_in(r, i, margin=0.7 if i == 0 else 1.2)
        if good is False:
            r.hits = r.hits[: i + 1]
            r.f_end = int(np.ceil(r.hits[-1].landed[0]))
            r.net = r.twice = False
            return


def _obs(track_xy, seen, f0, f1):
    fs = np.arange(f0 + 1, f1 + 1)
    fs = fs[seen[fs]] if len(fs) else fs
    return fs, track_xy[fs]


def ground_sigma(court: Court, cam, x: float, y: float) -> tuple[float, float]:
    """How far from its real place a bounce read at (x, y) may be, across the court and along it (metres): two pixels,
    seen flatter the lower and the farther the camera."""
    across = 2.0 / max(court.scale_at((x, y)), 1.0)
    along = across * abs(y - float(cam.center[1])) / max(abs(float(cam.center[2])), 0.5)
    return float(np.clip(across, 0.08, 0.5)), float(np.clip(along, 0.15, 1.5))


def _p_in(r: Rally, i: int, court: Court, cam) -> float:
    """How likely shot `i`, whose bounce was seen, was in."""
    h = r.hits[i]
    x, y = h.landing
    if i == 0 and h.serve and r.deuce is not None:
        x0, x1, y0, y1 = service_box(h.end, r.deuce)
    else:
        x0, x1 = ALLEY, WIDTH - ALLEY
        y0, y1 = (NET_Y, LENGTH) if h.end == 0 else (0.0, NET_Y)
    sx, sy = ground_sigma(court, cam, x, y)

    def inside(v, lo, hi, sig):  # a ball on the line is in: half a ball more
        return 0.5 * (erf((v - lo + 0.03) / (sig * 1.414)) + erf((hi + 0.03 - v) / (sig * 1.414)))

    return float(np.clip(inside(x, x0, x1, sx) * inside(y, y0, y1, sy), 0.0, 1.0))


def fit_flights(rallies: list[Rally], fitter: FlightFitter, court: Court, xy: np.ndarray, seen: np.ndarray) -> None:
    """The 3D flight of every shot, from the racket to its bounce when it was seen (the ball on the ground is a sure
    point), else to the next racket, else as far as the ball is followed."""
    n = len(seen)
    for r in rallies:
        for a, h in enumerate(r.hits):
            nxt = r.hits[a + 1] if a + 1 < len(r.hits) else None
            start = (h.p[:2], float(h.p[2]), 0.6, 0.35)
            if h.landed is not None:
                fb, gx, gy = h.landed
                f1 = min(n - 1, int(round(fb)))
                sig = ground_sigma(court, fitter.cam, gx, gy)[1]
                end, target = ((np.array([gx, gy]), 0.03, sig, 0.08), np.array([gx, gy]))
            elif nxt is not None:
                f1 = nxt.f
                end, target = (nxt.p[:2], float(nxt.p[2]), 0.8, 0.5), nxt.p[:2]
            else:
                f1 = min(r.f_end if r.f_end > h.f + 3 else h.f + int(LAST_S * fitter.fps), n - 1)
                f1 = min(max(f1, h.f + int(0.5 * fitter.fps)), h.f + int(LAST_S * fitter.fps), n - 1)
                end = None
                target = np.array([WIDTH / 2, LENGTH - 3.0 if h.end == 0 else 3.0])
            fs, uv = _obs(xy, seen, h.f, f1)
            if f1 - h.f >= 3 and len(fs) >= 3:
                h.flight = fitter.fit(h.f, f1, fs, uv, start, end, target)
            fl = h.flight
            if fl is not None and h.landed is not None:
                fl.bounce_seen = True
                if fl.bounce is None or np.hypot(fl.bounce[0] - h.landed[1], fl.bounce[1] - h.landed[2]) > 1.5:
                    fl.bounce, fl.bounce_f = (h.landed[1], h.landed[2]), h.landed[0]


def judge(r: Rally, court: Court, cam) -> None:
    """In, out or net, for the rally's last shot; who won it, and how sure that is."""
    i = len(r.hits) - 1
    h = r.hits[i]
    fl = h.flight
    opp = 1 - h.end
    good = _landed_in(r, i)
    if r.net:
        r.outcome, r.sure = "net", 0.85
    elif good is not None:
        p = _p_in(r, i, court, cam)
        r.outcome = "in" if p >= 0.5 else "out"
        # in, the hitter wins unless the shot was sent back unseen: after a second bounce it was not
        won = p * (0.95 if r.twice else 0.78) + 0.05
        r.sure = max(0.5, won if p >= 0.5 else 1.0 - won)
    elif fl is not None and fl.ok and fl.bounce is not None:
        nc = fl.net_clearance
        if nc is None or nc < -0.05:
            r.outcome, r.sure = "net", 0.7
        else:
            x, y = fl.bounce
            on_side = y > NET_Y if h.end == 0 else y < NET_Y
            r.outcome = "in" if on_side and in_singles(x, y, 0.3) else "out"
            r.sure = 0.6
    elif len(r.hits) > 1:
        # the ball is lost after the last shot read: more points end on a miss than on a winner, and a ball that
        # comes back into play is seen again
        r.outcome, r.end_won, r.sure = "unknown", opp, 0.62
        return
    else:
        r.outcome, r.end_won, r.sure = "unknown", None, 0.5
        return
    r.end_won = h.end if r.outcome == "in" else opp
    r.fault = bool(len(r.hits) == 1 and h.serve and r.outcome in ("out", "net"))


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


def read(players, court: Court, fitter: FlightFitter, cands: list[np.ndarray], sps: float, rise=None, rackets=None):
    """Everything above, from the ball's candidates and the video's sound (sound.onsets): (the ball's track, rallies,
    points). `rackets(hits)`: looks for the rackets on the video (racket.look)."""
    chains, track, _brks = read_ball(cands, players, court, fitter.cam, sps, rise)
    n = len(cands)
    rallies = rallies_from(chains, court, n, sps)
    for r in rallies:
        stop_at_faults(r)
    fit_flights(rallies, fitter, court, track.xy, track.seen)
    if rackets is not None:
        rackets([h for r in rallies for h in r.hits])
    for r in rallies:
        judge(r, court, fitter.cam)
        for h in r.hits:
            at = track.xy[h.f] if track.seen[h.f] else h.img
            h.gesture = gesture(players, h.slot, h.f, at, h.end, sps)
            if h.gesture is not None:
                h.gesture.rackets = h.rackets
    return track, rallies, points_from(rallies, sps)


__all__ = ["Hit", "Point", "Rally", "in_doubles", "judge", "point_clue", "points_from", "rallies_from", "read"]
