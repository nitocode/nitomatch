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

from .court import PADEL, ALLEY, LENGTH, NET_Y, WIDTH, Court, in_doubles, in_singles, service_box
from .flight import Flight, FlightFitter
from .reading import BOUNCE, HIT, REACH_X, REACH_Z, Chain, _at_depth, read_ball
from .shots import Gesture, gesture
from .stopped import LATEST_S
from .touch import LATEST_S as NEXT_TOUCH_S
from .touch import Signs, Touch

SECOND_SERVE_S = 30.0  # a fault and the second serve
BEFORE_SERVE_S = 1.2  # the server's arms move before the serve: no shot of the rally before
BEFORE_CUT_S = 1.5  # nobody cuts a film right on the last shot
# how likely the last player seen to touch the ball won the point
MISSED = 0.2  # the ball is not seen again
TO_NET_S = 0.2  # a ball takes longer than this to the net
STOPPED = 0.07  # the ball stays at the foot of the net
FAR_OUT = 0.4  # a bounce read behind the far baseline: a ball still in the air there looks just the same
NET_READ = 0.45
RAN, RAN_SAYS = (0.3, 1.0, 1.6, 2.2), (-0.5, 0.0, 1.2, 1.8)  # how fast the other player ran after it, in log-odds
AT_NET_M, AT_NET_SAYS = 6.5, 1.0  # a shot hit this close to the net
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
    high_arc: bool = False
    touch: bool = False  # not on the ball's path: told by the swing, the sound and the ball near the player (touch.py)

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
    stopped: bool = False  # the ball was seen to stay at the foot of the net after the last shot (stopped.py)
    trust: float = 0.0  # how well the chain explains the ball (reading.py)
    board_end: int | None = None
    board_cut: bool = False
    visual_cut: int | None = None
    incomplete: bool = False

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
    if PADEL:
        return bool(looks > 0.15 and -0.5 <= x <= WIDTH + 0.5)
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
                    detail={"wall": e.wall} if e.wall else {},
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


READY_S = 3.5 if PADEL else 2.5  # a server needs longer than this after the last shot of a rally
JOIN_S = 3.2  # two parts of a rally, the ball lost between them
LONG_JOIN_S = 4.0  # the same, the second part long and sure: alone, it would be a point without a serve


def split_at_cuts(chains: list[Chain], cuts) -> list[Chain]:
    """No rally goes on from one side of a cut of the film to the other."""
    out = []
    for c in chains:
        part: list = []
        for e in c.events:
            if part and any(part[-1].f < f <= e.f for f in cuts):
                out.append(part)
                part = []
            if part or e.kind == HIT:  # a chain starts with a shot
                part.append(e)
        if part:
            out.append(part)
        if out and out[-1] is part and len(part) == len(c.events):
            out[-1] = c
    share = {id(e): c.score / len(c.events) for c in chains for e in c.events}
    return [c if isinstance(c, Chain) else Chain(c, [], sum(share[id(e)] for e in c)) for c in out]


def rallies_from(chains: list[Chain], court: Court, n: int, sps: float, cuts=(), signs=None) -> list[Rally]:
    """The rallies of the video. A chain that does not start with a serve goes on with the rally before it when that
    one was not over (the ball was lost for a moment); else it is kept only when it is long enough to be a rally
    whose serve was not seen: between the points, balls are hit back to the server."""
    out: list[Rally] = []
    for c in chains:
        r = rally_of(c, n)
        if PADEL and signs is not None:
            from .contacts import active, opener

            if not active(r, signs.swings):
                continue
            if not r.hits[0].serve:
                serve = opener(r, signs)
                if serve is not None:
                    start = Rally([], serve.f)
                    _add(start, [serve], signs)
                    start.hits[0].serve = True
                    r.hits[:0] = start.hits
                _serve_of(r)
        before = out[-1] if out else None
        if before is not None and len(before.hits) > 1 and before.hits[-1].end != r.hits[0].end:
            gap = (r.f0 - before.hits[-1].f) / sps
            if gap < READY_S and not any(before.hits[-1].f < f <= r.f0 for f in cuts):
                r.hits[0].serve = False  # nobody serves so soon after a shot: a ball met high
                _serve_of(r)
        if not r.hits[0].serve:
            # a long exchange just after a rally that looked over: it was not, a new point starts with a serve
            goes_on = len(r.hits) >= 3 and r.trust >= 4.0
            near = (LONG_JOIN_S if goes_on else JOIN_S) * sps
            together = before is not None and not any(before.hits[-1].f < f <= r.f0 for f in cuts)
            if together and r.f0 - before.f_end <= near and (goes_on or not _over(before)):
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
            # At the glass a projected contact can fall outside the floor.
            # Several alternating returns outweigh this one doubtful bounce.
            if (
                PADEL
                and i + 2 < len(r.hits)
                and all(a.end != b.end for a, b in zip(r.hits[i : i + 2], r.hits[i + 1 : i + 3]))
            ):
                continue
            r.hits = r.hits[: i + 1]
            r.f_end = int(np.ceil(r.hits[-1].landed[0]))
            r.net = r.twice = False
            return


def play_on(rallies: list[Rally], signs: Signs) -> None:
    """The shots after the last one the ball's path shows (touch.py), added to their rally."""
    sps = signs.sps
    for k, r in enumerate(rallies):
        h = r.hits[-1]
        until = rallies[k + 1].f0 - int(BEFORE_SERVE_S * sps) if k + 1 < len(rallies) else len(signs.cands) - 1
        until = min([until, *(int(f - BEFORE_CUT_S * sps) for f in signs.cuts if f > h.f)])
        got = signs.follow(h.f, h.end, until)
        if PADEL and not got:
            from .contacts import continuation

            got = continuation(r, signs, until)
        if not got:
            continue
        if h.landed is not None and _landed_in(r, len(r.hits) - 1) is False:
            h.landed = None  # what looked like a bounce out was the opponent's racket
        _add(r, got, signs)


def _add(r: Rally, touches: list[Touch], signs: Signs) -> None:
    for t in touches:
        pos = signs.players.pos[t.slot, t.f].astype(float)
        p = np.r_[pos[:2], 1.0]
        if t.ball is not None:
            q = _at_depth(signs.cam, t.ball, float(pos[1]) + (0.4 if t.end == 0 else -0.4))
            if q is not None and abs(q[0] - pos[0]) < REACH_X and 0.0 < q[2] < REACH_Z:
                p = q
        img = np.asarray(t.ball, float) if t.ball is not None else signs.cam.project(p[None])[0]
        r.hits.append(Hit(t.f, t.slot, t.end, pos[:2].copy(), img, t.score, p=p, touch=True))
    r.net = r.twice = False
    r.f_end = touches[-1].f


def _missed_after(r: Rally, until: int, signs: Signs) -> Touch | None:
    """The shot into the net nobody read: the ball comes to stay at the net's foot, too late after the last shot to be
    that one, or on the other player's side."""
    h, sps = r.hits[-1], signs.sps
    if _landed_in(r, len(r.hits) - 1) is False:
        return None  # out already: a ball sent back out of politeness
    at = signs.net.after(h.f, 1 - h.end, NEXT_TOUCH_S + LATEST_S)
    if at is None or at >= until or any(h.f < f <= at for f in signs.cuts):
        return None
    return signs.last_before(h.f, 1 - h.end, at - int(TO_NET_S * sps))


def stop_at_net(rallies: list[Rally], signs: Signs) -> None:
    """A ball that stays at the foot of the net ends its rally there: what looks like a shot afterwards is not one."""
    if signs.net is None:
        return
    for k, r in enumerate(rallies):
        until = rallies[k + 1].f0 if k + 1 < len(rallies) else len(signs.cands)
        if not _stopped(r, signs):
            t = _missed_after(r, until, signs)
            if t is not None:
                _add(r, [t], signs)
                _stopped(r, signs)


def _stopped(r: Rally, signs: Signs) -> bool:
    for i, h in enumerate(r.hits):
        at = signs.net.after(h.f, h.end)
        if at is None or (i + 1 < len(r.hits) and r.hits[i + 1].f <= at) or any(h.f < f <= at for f in signs.cuts):
            continue
        r.hits, r.f_end = r.hits[: i + 1], at
        r.net, r.twice, r.stopped = True, False, True
        h.landed = None  # it never landed on the other side
        return True
    return False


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


def _meets_net(xy: np.ndarray, seen: np.ndarray, f0: int, at: int, sps: float) -> int:
    """When a ball seen at the foot of the net at sample `at` met the net: it slows down at once."""
    fs = np.arange(f0 + 1, min(len(seen), at + int(0.4 * sps)))
    fs = fs[seen[fs]]
    if len(fs) < 5:
        return at
    v = np.hypot(*np.diff(xy[fs], axis=0).T) / np.diff(fs)
    for i in range(3, len(v)):
        if fs[i] >= at and v[i] < 0.7 * float(np.median(v[i - 3 : i])):
            return int(fs[i])
    return at


def fit_flights(rallies: list[Rally], fitter: FlightFitter, court: Court, xy: np.ndarray, seen: np.ndarray) -> None:
    """The 3D flight of every shot, from the racket to its bounce when it was seen (the ball on the ground is a sure
    point), else to the next racket, else as far as the ball is followed."""
    n = len(seen)
    for r in rallies:
        for a, h in enumerate(r.hits):
            nxt = r.hits[a + 1] if a + 1 < len(r.hits) else None
            if PADEL and nxt is not None and (nxt.end == h.end or nxt.f - h.f > 3.5 * fitter.fps):
                nxt = None
            start = (h.p[:2], float(h.p[2]), 0.6, 0.35)
            stopped = r.stopped and nxt is None
            if stopped:
                f1 = _meets_net(xy, seen, h.f, r.f_end, fitter.fps)
                q = _at_depth(fitter.cam, xy[f1], NET_Y) if seen[f1] else None
                x = float(np.clip(q[0], 0.0, WIDTH)) if q is not None else (h.p[0] + WIDTH / 2) / 2
                target = np.array([x, NET_Y])
                end = (target, 0.55, 0.4, 0.25)
            elif h.landed is not None:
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
                if PADEL and h.flight and h.flight.speed_kmh > (130 if h.serve else 190):
                    # A lost contact across the glass can produce an implausibly fast fit.
                    h.flight = None
            fl = h.flight
            if fl is not None and stopped:  # it goes no farther than the net
                fl.path = fl.path[: f1 - h.f + 1]
                fl.bounce, fl.bounce_f, fl.bounce_seen, fl.speed_bounce = None, -1.0, False, 0.0
                fl.net_z = fl.net_x = None
                fl.apex = float(fl.path[:, 2].max())
            elif fl is not None and h.landed is not None:
                fl.bounce_seen = True
                if fl.bounce is None or np.hypot(fl.bounce[0] - h.landed[1], fl.bounce[1] - h.landed[2]) > 1.5:
                    fl.bounce, fl.bounce_f = (h.landed[1], h.landed[2]), h.landed[0]


def _odds(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def judge(r: Rally, court: Court, cam, signs: Signs | None = None) -> None:
    """In, out or net, for the rally's last shot; who won it, and how sure that is. The ball's path is weighed with
    what the players do (`signs`): nobody runs after a ball that is out, and a shot from the net is often the last."""
    i = len(r.hits) - 1
    h = r.hits[i]
    fl = h.flight
    good = _landed_in(r, i)
    # how likely the hitter won, from the ball alone
    if r.stopped:
        r.outcome, won = "net", STOPPED
    elif r.net and not h.touch:
        # a low ball at the far side of the net looks the same from behind the court
        r.outcome, won = "net", NET_READ
    elif good is not None:
        p = _p_in(r, i, court, cam)
        r.outcome = "in" if p >= 0.5 else "out"
        # in, the hitter wins unless the shot was sent back unseen: after a second bounce it was not
        won = p * (0.95 if r.twice else 0.78) + 0.05
        if r.outcome == "out" and h.end == 0 and ALLEY - 0.6 <= h.landing[0] <= WIDTH - ALLEY + 0.6:
            won = max(won, FAR_OUT)  # long, not wide: a camera behind the court tells left from right far better
    elif not h.touch and fl is not None and fl.ok and fl.bounce is not None:
        nc = fl.net_clearance
        if nc is None or nc < -0.05:
            r.outcome, won = "net", NET_READ
        else:
            x, y = fl.bounce
            on_side = y > NET_Y if h.end == 0 else y < NET_Y
            r.outcome = "in" if on_side and in_singles(x, y, 0.3) else "out"
            won = 0.6 if r.outcome == "in" else 0.4
    elif i > 0:
        # the ball is lost after the last shot: a ball that comes back into play is seen again, so it was missed
        r.outcome, won = "unknown", MISSED
    else:
        r.outcome, r.end_won, r.sure = "unknown", None, 0.5
        return
    r.fault = bool(i == 0 and h.serve and r.outcome in ("out", "net"))
    odds = _odds(float(np.clip(won, 0.05, 0.95)))
    if signs is not None and i > 0 and not r.stopped:
        ran = signs.ran(h.f, h.end)
        if ran is not None:
            odds += float(np.interp(ran, RAN, RAN_SAYS))
        if abs(float(h.pos[1]) - NET_Y) < AT_NET_M:
            odds += AT_NET_SAYS
        if odds > 0:
            r.outcome = "in"
        elif r.outcome == "in":
            r.outcome = "unknown"
    r.end_won = h.end if odds > 0 else 1 - h.end
    r.sure = float(np.clip(1.0 / (1.0 + np.exp(-abs(odds))), 0.5, 0.95))


def _served_again(r: Rally, nx: Rally, sps: float, cuts=()) -> bool:
    """`nx` starts with the second serve of the point `r` started: the same server, from the same side, soon after."""
    if PADEL and (r.board_cut or nx.board_cut or r.visual_cut or nx.visual_cut):
        return False
    if nx.server_end is None or (nx.server_end, nx.deuce) != (r.server_end, r.deuce):
        return False
    if nx.f0 - r.hits[0].f > SECOND_SERVE_S * sps:
        return False
    # a first serve sent back out of politeness looks like a return; the side served from does not change by itself
    sent_back = len(r.hits) == 2 and r.hits[1].touch and not any(r.f0 < f <= nx.f0 for f in cuts)
    if (
        PADEL
        and len(r.hits) <= 2
        and r.hits[0].slot == nx.hits[0].slot
        and nx.f0 - r.f0 <= 10 * sps
        and np.linalg.norm(r.hits[0].pos - nx.hits[0].pos) < 1.0
        and (
            not any(r.f0 < f <= nx.f0 for f in cuts)
            # A tracking reset can look like a camera cut. Require two
            # bounces and a server still standing in the same position.
            or (len(r.hits) == 1 and r.twice)
        )
    ):
        # Keep the visible return as evidence, but count one service fault.
        r.fault, r.outcome, r.sure = True, "out", 0.6
        r.end_won = 1 - r.server_end
        return True
    if sent_back and not r.fault and (not PADEL or np.linalg.norm(r.hits[0].pos - nx.hits[0].pos) < 1.0):
        r.hits, r.outcome, r.fault, r.sure = r.hits[:1], "out", True, 0.6
        r.end_won = 1 - r.hits[0].end
    return r.fault


def points_from(rallies: list[Rally], sps: float, cuts=()) -> list[Point]:
    pts: list[Point] = []
    i = 0
    while i < len(rallies):
        r = rallies[i]
        if i + 1 < len(rallies):
            nx = rallies[i + 1]
            if _served_again(r, nx, sps, cuts):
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
        # a fault and no second serve seen: the first one was not shown, or not read (a serve that was in after all,
        # and not returned, looks the same)
        clue["p_end0"] = 0.3 if first.server_end == 0 else 0.7
    elif r.end_won is not None:
        clue["p_end0"] = r.sure if r.end_won == 0 else 1 - r.sure
    return clue


def read(
    players,
    court: Court,
    fitter: FlightFitter,
    cands: list[np.ndarray],
    sps: float,
    rise=None,
    rackets=None,
    changes=(),
    colors=None,
    deltas=(),
):
    """Everything above, from the ball's candidates and the video's sound (sound.onsets): (the ball's track, rallies,
    points). `rackets(hits)`: looks for the rackets on the video (racket.look)."""
    chains, track, signs = read_ball(cands, players, court, fitter.cam, sps, rise)
    n = len(cands)
    rallies = rallies_from(split_at_cuts(chains, signs.cuts), court, n, sps, signs.cuts, signs)
    for r in rallies:
        if PADEL:
            from .contacts import deduplicate

            deduplicate(r, signs.swings, sps)
        stop_at_faults(r)
    play_on(rallies, signs)
    stop_at_net(rallies, signs)
    if PADEL and not changes:
        from .rallies import extend, edge_return, cropped_serves

        rallies = cropped_serves(extend(rallies, signs, cands), signs)
        for r in rallies:
            edge_return(r, signs, cands)
    if PADEL:
        from .broadcast import edited, visual_windows

        visual = visual_windows(deltas, sps) if not changes else []
        if not changes and not visual:
            from .rallies import gaps

            gaps(rallies, chains, signs)
        if changes or visual:
            rallies = edited(rallies, signs, changes, visual)
    if PADEL:
        from .glass import mirrored

        for r in rallies:
            for prev, h in zip(r.hits, r.hits[1:]):
                mirrored(h, prev, cands, fitter.cam, sps)
    if PADEL and colors:
        from .glass import recover

        recover(rallies, signs, colors)
    fit_flights(rallies, fitter, court, track.xy, track.seen)
    if rackets is not None:
        rackets([h for r in rallies for h in r.hits])
    for r in rallies:
        judge(r, court, fitter.cam, signs)
        if PADEL and not changes:
            from .rallies import terminal, net_return

            net_return(r, signs)
            terminal(r, fitter.cam, court, cands, sps)
            if r.outcome == "unknown" and not r.twice and not r.stopped and len(r.hits) >= 3:
                from .contacts import hand_height

                last = r.hits[-1]
                if (
                    last.touch
                    and last.f - r.hits[-2].f > 1.5 * sps
                    and (hand_height(players, last.slot, last.f, sps) or 0) > 0.2
                    and last.p is not None
                    and last.p[2] == 1
                ):
                    r.end_won, r.sure = last.end, 0.62
            from .contacts import high_arc

            for h, nxt in zip(r.hits, r.hits[1:]):
                h.high_arc = high_arc(h, nxt, signs)
            if r.incomplete:
                r.end_won, r.sure, r.outcome, r.fault = None, 0.5, "unknown", False
            elif r.visual_cut:
                from .highlights import verdict

                verdict(r, signs)
        for h in r.hits:
            at = track.xy[h.f] if track.seen[h.f] else h.img
            h.gesture = gesture(players, h.slot, h.f, at, h.end, sps)
            if h.gesture is not None:
                h.gesture.rackets = h.rackets
    if PADEL:
        from .broadcast import confirm, continuous
        from .contacts import credible, finish, reconnect

        for r in rallies:
            confirm(r)
        rallies = reconnect(rallies, players, signs.swings, signs.cuts, sps)
        rallies = [
            r for r in rallies if r.board_cut or r.visual_cut or r.incomplete or credible(r, players, signs.swings, sps)
        ]
        for i, r in enumerate(rallies):
            if r.visual_cut:
                continue
            finish(r, signs, rallies[i + 1].f0 - 1 if i + 1 < len(rallies) else n - 1)
        continuous(rallies, changes, sps)
        if (changes or (not len(signs.cuts) and abs(signs.cam.center[1]) >= 6)) and not any(
            r.board_cut or r.visual_cut for r in rallies
        ):
            from .rallies import follow_tail

            follow_tail(rallies, signs, cands, changes)
    return track, rallies, points_from(rallies, sps, signs.cuts)


__all__ = ["Hit", "Point", "Rally", "in_doubles", "judge", "point_clue", "points_from", "rallies_from", "read"]
