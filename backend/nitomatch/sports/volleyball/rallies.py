"""The rallies: who touched the ball, how it flew, when each rally starts and ends, who won it and why.

From the ball's path on the picture (ball.py) and the people on the floor (players.py):

    contacts   each break of the ball's path, and each place where the path starts or ends, is offered to the
               players who have a hand near the ball on the picture at that moment. One camera does not tell
               how far the ball is: a player *may* have touched it, no more
    flights    the ball is then *where the player who touched it stands*, at the height its line of sight has
               above them, and from there it flies free: with gravity and the drag of the air, one flight
               only goes through the pixels where the ball is seen next (ball.fit). That flight tells which
               of the players near the ball on the picture really is where the ball arrives (the next touch),
               or that it reached the floor first (a bounce), and where
    rallies    touches that follow each other with a flight between them make a chain; a chain that starts
               with a serve (a ball hit from behind an end line that flies to the net), or that is under way
               when the video starts or jumps (a video cut point by point), is a rally
    touches    named by the order of play: serve, reception, set, attack, block, dig, free ball
    outcome    the last flight, followed to the floor: in a court (the point of the other team), out
               (against the team that touched it last), or in the net. `confident` is False when the end was
               not seen and the winner is only the likeliest one: the owner corrects those in the interface

The analysis never invents what a referee decides (a net touch, a rotation fault, a double contact): such a
point is told by the owner."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import ball as balls
from .ball import Flight, Path
from .calibration import Calibration
from .players import POINT_OK, WRISTS, People, Roster

HAND_REACH = 0.42  # the ball may be in someone's hands when it is within this many body heights of them
HAND_ROWS = 2  # frames read around the break where the people are looked for
OPTIONS = 3  # people kept as who may have touched
TOUCH_MAX_M = 3.9  # nobody touches a ball higher than this
OFF_PERSON_M = 1.6  # a line of sight passing further than this from the person standing there is not theirs
SAME_TOUCH_S = 0.5  # the ball hidden by the hands for this long at most
MIN_FLIGHT_S = 0.12  # two breaks nearer than this are one touch
FIT_M = 0.22  # a flight is read when the ball is seen this near it, at the scale of the court
REACH_M = 1.8  # a free flight arrives this near (on the plan) a player for them to have touched the ball
FLOOR_M = 0.4  # a flight that is lower than this has reached the floor
NEXT_TOUCH_S = 3.2  # a ball in play is touched again within this
FREE_S = 2.2  # a ball nobody touches again is followed this long
REST_S = 2.6  # ...and its landing looked for this far ahead
HARD_MS = 9.0  # a break this strong with nobody near stops a free flight: the floor, the net, a wall
FLOOR_S, FLOOR_OFF_M = 0.3, 2.5  # a break this near (time, place) where a flight reaches the floor is its bounce
SERVE_LINE_M = 1.2  # a serve is hit from behind the end line, or less than this inside (a jump serve lands in)
SERVE_BACK_M = 9.0  # ...and no further behind it than this
SERVE_FLIGHT_M = 5.0  # ...and flies at least this far towards the net
QUIET_S = 1.6  # nothing was played this long before a serve
NEXT_SERVE_S = 45.0  # the serve that follows a rally comes within this
SERVING_LOOK_S = (1.2, 2.0, 3.0)  # a serve nobody is seen hitting: the people on each half are counted this long
# before the first touch (the server stands behind the end line: the serving team has one player fewer inside)
SERVING_SIDE_M = 0.3  # ...a player this far outside a sideline still counted on the court
OVER_NET_M = 0.3  # a rally's ball goes this far above the tape on the picture, between the posts, at least once:
# a ball of dead time (passed back after the point, bounced by the server, rolled) stays low (2026-12-23, 4 indoor
# 20-minute windows: 57 of 88 rallies read in dead time never went up there, 13 of 99 rallies of a point)
ALONG_NET = 2.0  # a camera looks along the net when the tape is narrower on the picture than this many net heights:
# there the ball goes from one side of the net's line to the other instead
SIDE_HELD = 3  # frames the ball stays on a side of the net's line for that side to count
UNDERWAY_S = 3.0  # a video that starts or jumps on a rally: its first touch comes within this
ORPHAN_S = 1.5  # ...or a ball already in the air within this
PLAY_MIN_S = 2.0  # the ball seen in play this long is a rally, even when no touch of it is read
SAME_TOUCH_S = 0.35  # two touches of one team closer than this are one touch
TEAM_TOUCHES = 3
MIN_RALLY_S = 1.0  # a rally lasts at least this, unless it is a serve nobody touches
GAP_S = 2.5  # the ball in play is never unseen or still for longer than this
PLAY_MS = 6.0  # a ball in play moves this fast on the picture, at the scale of the court: slower, it is carried,
# rolled or lobbed back to the server after the point (at 3.5 m/s, 19 of 57 rallies of a 20-minute indoor match ran
# 4 to 25 s past their point, until the players stood still for the next serve)
JUMP_MS = 45.0  # ...and no faster than this (no ball flies faster than ball.BALL_MS): faster, what is found jumped
# from one ball or spot to another, which is no play
TOUCH_JUMP_MS = 90.0  # a break of the path this strong is such a jump, not a touch
WAIT_S, WAIT_MS, WAIT_PLAYERS = (
    0.8,
    0.7,
    4,
)  # the wait before a serve: this long, the players (at least this many) slower than this on average
SERVE_AFTER_S = 6.0  # the serve comes within this after the wait
STRONG_MS = 8.0  # a break of the path this strong, on a player, is a touch even when no flight ties it to another
LINE_M = 0.12  # a ball this far outside a line is still in (the line is in, and the plan is not exact)
SURE_M = 0.6  # a landing this far from every line leaves no doubt
BLOCK_S = 0.5  # a block follows the attack within this
BLOCK_NET_M = 1.3  # ...by a player this near the net
ATTACK_Z = 0.25  # an attack is hit no lower than this under the top of the net...
ATTACK_MS = 11.0  # ...or leaves this fast

A, B = 0, 1


@dataclass
class Contact:
    t: float
    row: int
    xy: np.ndarray  # reference picture
    view: int
    what: str  # touch, floor, air (a break nobody explains), start, end (of a piece of path)
    change: float = 0.0  # of the ball's speed, m/s at the scale of the court
    person: int = -1  # index of the detection (People) that touched
    player: int = -1  # index in the roster
    team: int = -1
    place: np.ndarray | None = None  # metres
    stood: np.ndarray | None = None  # where the person who touched stands
    jump: float = 0.0
    kind: str = ""  # serve, reception, set, attack, block, dig, free_ball, other
    options: list = field(default_factory=list)  # who may have touched: (detection, place), the nearest first
    edge: str = ""  # "start" / "end" of a piece of path
    seen: bool = True  # False: nobody is seen touching (the video starts on a ball already in the air)


@dataclass
class Rally:
    start: float
    end: float
    view: int
    contacts: list[Contact] = field(default_factory=list)
    flights: list[Flight | None] = field(default_factory=list)  # flights[i]: how the ball leaves contacts[i]
    served: bool = False  # it starts with a serve...
    serve_seen: bool = False  # ...whose touch is its first contact (else the server is out of the picture)
    until: float = np.inf  # the end of its piece of video
    serving: int = -1
    winner: int = -1
    reason: str = "unknown"
    by: int = -1  # the player who made the point or the error
    landing: np.ndarray | None = None
    landing_in: bool | None = None
    confident: bool = False
    crossings: int = 0


def metre_px(calibration: Calibration, view: int) -> float:
    """Pixels per metre in the middle of the court, on the view's reference picture."""
    court = calibration.court
    middle = np.array([court.width / 2, court.net_y, 0.0])
    model = calibration.models[int(view)]
    here = model.to_image([middle])
    return float(max(np.linalg.norm(model.to_image([middle + step]) - here) for step in np.eye(3)))


def hands(points: np.ndarray, head: np.ndarray, feet: np.ndarray) -> np.ndarray:
    """The places a ball is played from on one posture (reference picture): the hands (a little beyond each
    wrist, along the forearm), the forearms' middle, the head; without a posture, the top of the box."""
    out = []
    for wrist, elbow in zip(WRISTS, (7, 8)):
        if points[wrist, 2] > POINT_OK:
            w = points[wrist, :2]
            if points[elbow, 2] > POINT_OK:
                e = points[elbow, :2]
                out += [w + 0.35 * (w - e), (w + e) / 2]
            else:
                out.append(w)
    out.append(head)
    if len(out) == 1:
        out.append(head + 0.25 * (feet - head))
    return np.array(out)


def may_touch(people: People, calibration: Calibration) -> np.ndarray:
    """The detections that may play the ball: the players, and whoever stands behind an end line, between
    the sidelines (a server the tracking has not yet seen on the court)."""
    court = calibration.court
    x, y = people.path[:, 0], people.path[:, 1]
    with np.errstate(invalid="ignore"):
        behind = ((y < 0.5) & (y > -SERVE_BACK_M)) | ((y > court.length - 0.5) & (y < court.length + SERVE_BACK_M))
        serving = behind & (x > -1.0) & (x < court.width + 1.0) & (people.track >= 0)
    return (people.player >= 0) | serving


def _give(contact: Contact, people: People, option: tuple) -> None:
    who, place = option
    contact.person, contact.place, contact.stood = who, place, people.path[who].copy()
    contact.player, contact.team = int(people.player[who]), int(people.team[who])
    contact.jump = float(people.jump[who])


def contacts(found: dict, calibration: Calibration, people: People, track: Path) -> list[Contact]:
    """Every break of the ball's path, and the ends of its pieces, with who may have the ball in hand there
    (the nearest first). A piece that ends on a player and the next one that starts on the same player a
    moment later are one touch: the hands hid the ball."""
    fps = found["meta"]["fps"] / found["meta"]["stride"]
    rows = len(found["frame"])
    order = np.argsort(people.row, kind="stable")
    bounds = np.searchsorted(people.row[order], np.arange(rows + 1))
    allowed = may_touch(people, calibration)
    court = calibration.court
    out: list[Contact] = []
    for view in np.unique(track.view[track.view >= 0]):
        view = int(view)
        if not calibration.has(view):
            continue
        metre = metre_px(calibration, view)
        model = calibration.models[view]
        own = Path(
            np.where((track.view == view)[:, None], track.xy, np.nan),
            track.conf,
            track.view,
            np.where(track.view == view, track.chain, -1),
        )
        for kink in balls.kinks(own, fps, metre):
            contact = Contact(kink.t, kink.row, kink.xy, view, kink.edge or "air", kink.change / metre, edge=kink.edge)
            near: dict[int, tuple[float, int]] = {}  # track -> how near, detection
            for r in range(max(0, kink.row - HAND_ROWS), min(rows, kink.row + HAND_ROWS + 1)):
                late = 0.04 * abs(r - kink.row)
                for k in order[bounds[r] : bounds[r + 1]]:
                    if people.view[k] != view or not allowed[k] or not np.isfinite(people.path[k]).all():
                        continue
                    reach = hands(people.points[k], people.head[k], people.feet[k])
                    far = float(np.min(np.linalg.norm(reach - kink.xy, axis=1)) / people.height[k]) + late
                    if far <= HAND_REACH and far < near.get(int(people.track[k]), (np.inf, -1))[0]:
                        near[int(people.track[k])] = (far, int(k))
            for _, who in sorted(near.values())[:OPTIONS]:
                place, off = balls.ray_point(model, kink.xy, people.path[who])
                # a server tosses the ball well above their reach; anybody else plays it within reach
                behind = not (0.0 <= people.path[who][1] <= court.length)
                if off <= OFF_PERSON_M and -0.3 <= place[2] <= TOUCH_MAX_M + (1.5 if behind else 0.0):
                    place[2] = max(place[2], 0.15)
                    contact.options.append((who, place))
            if contact.options:
                contact.what = "touch"
                _give(contact, people, contact.options[0])
            out.append(contact)
    out.sort(key=lambda c: c.t)
    merged: list[Contact] = []
    for contact in out:
        before = merged[-1] if merged else None
        same = (
            before is not None
            and before.what == "touch"
            and contact.what == "touch"
            and before.edge == "end"
            and contact.edge == "start"
            and contact.t - before.t <= SAME_TOUCH_S
            and people.track[before.person] == people.track[contact.person]
        )
        if same:
            contact.t = (before.t + contact.t) / 2
            merged[-1] = contact
        else:
            merged.append(contact)
    return merged


def _observed(track: Path, fps: float, view: int, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
    a, b = int(np.ceil(t0 * fps - 1e-6)), int(np.floor(t1 * fps + 1e-6))
    rows = np.arange(max(0, a), min(len(track.xy), b + 1))
    rows = rows[(track.view[rows] == view) & np.isfinite(track.xy[rows, 0])]
    return rows / fps, track.xy[rows]


def _sane(flight: Flight | None, calibration: Calibration, fit_px: float | None = None) -> bool:
    if flight is None or not np.isfinite(flight.p0).all() or not np.isfinite(flight.v0).all():
        return False
    if flight.speed > balls.BALL_MS * 1.15 or (fit_px is not None and flight.rms_px > fit_px):
        return False
    court = calibration.court
    ends = np.array([flight.p0, flight.p1])
    if not np.isfinite(ends).all() or (ends[:, 2] < -1.0).any() or (ends[:, 2] > 14).any():
        return False
    return bool((np.abs(ends[:, 0] - court.width / 2) < 25).all() and (np.abs(ends[:, 1] - court.net_y) < 35).all())


def segments(found: dict) -> np.ndarray:
    """The times (seconds) where the video starts again: 0, and after each jump of an edited video (the
    picture changes there far more than between any two frames that follow each other)."""
    fps = found["meta"]["fps"] / found["meta"]["stride"]
    change = found["m_change"].astype(float)
    if not len(change):
        return np.zeros(1)
    cuts = np.flatnonzero(change > max(0.05, 6 * float(np.median(change))))
    cuts = cuts[cuts > 0]
    return np.r_[0.0, cuts / fps]


class Play:
    """The touches in order, with the flights that tie them (see the module's docstring)."""

    def __init__(self, found: dict, calibration: Calibration, people: People, track: Path):
        self.calibration, self.people, self.track = calibration, people, track
        self.fps = found["meta"]["fps"] / found["meta"]["stride"]
        self.starts = segments(found)
        self.contacts = contacts(found, calibration, people, track)
        self.fit_px = {int(v): max(5.0, FIT_M * metre_px(calibration, v)) for v in calibration.models}
        self.flights: dict[int, Flight] = {}
        self._orphans()
        self.chains = self._chains()

    def segment(self, t: float) -> tuple[float, float]:
        """The piece of video (start, end) a time belongs to."""
        k = max(0, int(np.searchsorted(self.starts, t + 1e-6)) - 1)
        end = self.starts[k + 1] - 1 / self.fps if k + 1 < len(self.starts) else np.inf
        return float(self.starts[k]), float(end)

    def _fit(self, here: Contact, until: float, end=None, near=None) -> Flight | None:
        times, pixels = _observed(self.track, self.fps, here.view, here.t, until)
        model = self.calibration.models[here.view]
        with np.errstate(all="ignore"):
            flight = balls.fit(model, times, pixels, here.t, until, None if near is not None else here.place, end, near)
        return flight if _sane(flight, self.calibration, self.fit_px[here.view]) else None

    def _orphans(self) -> None:
        """A video that starts (or jumps) on a ball already in the air: the first piece of path of each piece
        of video, when it is a flight, is given a touch nobody is seen making, where the flight starts."""
        court = self.calibration.court
        middle = np.array([court.width / 2, court.net_y, 2.5])
        for start in self.starts:
            first = next((c for c in self.contacts if c.t >= start - 1e-6), None)
            if first is None or first.t - start > ORPHAN_S or first.edge != "start" or first.what != "start":
                continue
            _, end = self.segment(first.t)
            later = [
                c.t
                for c in self.contacts
                if first.t + 0.2 < c.t <= min(end, first.t + FREE_S)
                and (c.what == "touch" or c.edge == "end" or c.change >= HARD_MS)
            ]
            until = min(later) if later else min(end, first.t + FREE_S)
            flight = self._fit(first, until, near=middle)
            if flight is None or flight.seen < 8 or flight.speed < 7.0 or flight.p0[2] < 0.8 or abs(flight.v0[1]) < 3.0:
                continue
            first.what, first.seen = "touch", False
            first.place, first.stood = flight.p0.copy(), flight.p0[:2].copy()
            first.team = A if flight.v0[1] > 0 else B

    def _next(self, i: int) -> tuple[str, int, Flight | None] | None:
        """What happens to the ball after touch i: ("touch", j, flight) it is touched again by contact j,
        ("floor", j, flight) it reaches the floor (j: the break of the path there, -1 when none is seen),
        ("free", -1, flight) it flies and is lost, None: nothing can be told."""
        here, cs = self.contacts[i], self.contacts
        _, end = self.segment(here.t)
        limit = min(here.t + NEXT_TOUCH_S, end)
        stop = min(here.t + FREE_S, end)
        court = self.calibration.court
        for j in range(i + 1, len(cs)):
            later = cs[j]
            if later.t > limit or later.view != here.view:
                break
            if later.t - here.t < MIN_FLIGHT_S:
                continue
            if later.what != "touch":
                if (later.edge == "end" or later.change >= HARD_MS) and later.t < stop:
                    stop = later.t
                continue
            free = self._fit(here, later.t) if later.t <= stop + 1e-6 else None
            if free is not None and free.seen >= 4:
                arrive = free.p1
                down = free.to_floor(later.t - here.t + 0.06)
                if down is not None or arrive[2] <= FLOOR_M:
                    later.what = "floor"
                    later.place = down[1] if down is not None else arrive
                    return "floor", j, free
                best = min(later.options, key=lambda option: np.linalg.norm(arrive[:2] - self.people.path[option[0]]))
                if np.linalg.norm(arrive[:2] - self.people.path[best[0]]) <= REACH_M and arrive[2] <= TOUCH_MAX_M + 0.6:
                    _give(later, self.people, best)
                    joined = self._fit(here, later.t, end=later.place)
                    return "touch", j, joined or free
                continue  # the ball goes past these people
            # the flight cannot be read alone (the ball is hardly seen): the two places decide
            joined = self._fit(here, later.t, end=later.place)
            if joined is None:
                times, _ = _observed(self.track, self.fps, here.view, here.t + 0.07, later.t - 0.07)
                if len(times) <= 2 and later.t - here.t <= 2.0:
                    joined = balls.between(here.place, later.place, here.t, later.t)
                    if joined.speed > 30.0 or joined.at([(here.t + later.t) / 2])[0][2] > 11.0:
                        joined = None
            if joined is not None and (later.t - here.t <= 2.0 or joined.seen >= 4):
                return "touch", j, joined
            if here.t + 0.3 < later.t < stop and later.edge:
                stop = later.t  # the path breaks there, whatever it is
        free = self._fit(here, stop)
        if free is None or free.seen < 4:
            return None
        down = free.to_floor(REST_S + stop - here.t)
        if down is not None:
            model = self.calibration.models[here.view]
            for j in range(i + 1, len(cs)):
                later = cs[j]
                if later.t > down[0] + FLOOR_S or later.view != here.view:
                    break
                if abs(later.t - down[0]) > FLOOR_S or (later.what == "touch" and later.t < stop - 1e-6):
                    continue
                landing = balls.ray_floor(model, later.xy)
                if landing is not None and np.linalg.norm(landing[:2] - down[1][:2]) <= FLOOR_OFF_M:
                    later.what, later.place = "floor", landing
                    return "floor", j, free
            if down[0] <= stop + 0.12 and abs(down[1][0] - court.width / 2) < 30:
                return "floor", -1, free
        return "free", -1, free

    def _chains(self) -> list[list[int]]:
        """The touches that follow each other with a flight between them, as lists of contacts' indices (the
        last one may be the floor)."""
        chains, used = [], set()
        for first in range(len(self.contacts)):
            if first in used or self.contacts[first].what != "touch":
                continue
            chain, i = [first], first
            used.add(first)
            while True:
                found = self._next(i)
                if found is None:
                    break
                what, j, flight = found
                if flight is not None:
                    self.flights[i] = flight
                if j >= 0:
                    chain.append(j)
                    used.add(j)
                if what != "touch":
                    break
                i = j
            chains.append(chain)
        return chains


def _side(y: float, court) -> int:
    return A if y < court.net_y else B


def _team(contact: Contact, court) -> int:
    return contact.team if contact.team >= 0 else _side(contact.place[1], court)


def _in(place: np.ndarray, court) -> bool:
    return bool(-LINE_M <= place[0] <= court.width + LINE_M and -LINE_M <= place[1] <= court.length + LINE_M)


def _from_line(place: np.ndarray, court) -> float:
    """How far a place of the floor is from the nearest line around the courts."""
    return float(min(abs(place[0]), abs(place[0] - court.width), abs(place[1]), abs(place[1] - court.length)))


def _is_serve(contact: Contact, flight: Flight | None, court) -> bool:
    """A ball hit from behind an end line (or just inside it) that flies towards the net."""
    if contact.what != "touch" or contact.stood is None or flight is None:
        return False
    y = contact.stood[1]
    behind_a, behind_b = y < SERVE_LINE_M, y > court.length - SERVE_LINE_M
    if not (behind_a or behind_b):
        return False
    way = 1 if behind_a else -1
    travelled = (flight.p1[1] - flight.p0[1]) * way
    floor = flight.to_floor(3.0)
    reach = (floor[1][1] - flight.p0[1]) * way if floor else travelled
    return bool(max(travelled, reach) >= SERVE_FLIGHT_M and flight.speed >= 6.0)


def _serving_from_players(play: Play, t: float, otherwise: int) -> int:
    """The team that serves a ball whose touch is not seen: at each of SERVING_LOOK_S before the first touch, the
    half of the court with fewer people inside it is the serving one (its server stands behind the end line), and
    the team of that half is the one most of them belong to. The halves that most times say so serve; when they do
    not agree, or nobody is seen, `otherwise`."""
    people, court = play.people, play.calibration.court
    votes = []
    for back in SERVING_LOOK_S:
        here = np.flatnonzero((people.row == int(round((t - back) * play.fps))) & np.isfinite(people.floor).all(axis=1))
        x, y = people.floor[here, 0], people.floor[here, 1]
        inside = (x >= -SERVING_SIDE_M) & (x <= court.width + SERVING_SIDE_M) & (y >= 0.0) & (y <= court.length)
        count, team = [], []
        for side in (A, B):
            on = inside & ((y < court.net_y) if side == A else (y >= court.net_y))
            known = people.team[here[on]] if people.team is not None else np.zeros(0, int)
            known = known[known >= 0]
            count.append(int(on.sum()))
            team.append(int(np.bincount(known).argmax()) if len(known) else side)
        if count[A] != count[B]:
            votes.append(team[A] if count[A] < count[B] else team[B])
    if votes.count(A) == votes.count(B):
        return otherwise
    return A if votes.count(A) > votes.count(B) else B


def in_play(play: Play) -> np.ndarray:
    """For each frame read, whether the ball is seen moving as a ball in play does (not held, not rolling)."""
    track, fps = play.track, play.fps
    out = np.zeros(len(track.xy), bool)
    step = max(1, int(round(0.07 * fps)))
    for view in play.fit_px:
        metre = play.fit_px[view] / FIT_M
        rows = np.flatnonzero((track.view == view) & np.isfinite(track.xy[:, 0]))
        if len(rows) <= 2 * step:
            continue
        a, b = rows[: -2 * step], rows[2 * step :]
        near = (b - a <= 4 * step) & (track.chain[a] == track.chain[b])
        speed = np.linalg.norm(track.xy[b] - track.xy[a], axis=1) / np.maximum(1, b - a) * fps / metre
        out[rows[step:-step][near & (speed >= PLAY_MS) & (speed <= JUMP_MS)]] = True
    return out


def waits(play: Play, moving: np.ndarray) -> list[tuple[int, int]]:
    """The waits before a serve, as [first row, last row): the players all but still and no ball in the air
    for WAIT_S. During a rally somebody always moves."""
    people, fps = play.people, play.fps
    rows = len(moving)
    step = max(1, int(round(0.2 * fps)))
    total, count = np.zeros(rows), np.zeros(rows)
    for number in np.unique(people.track[people.player >= 0]):
        own = np.flatnonzero((people.track == number) & (people.player >= 0) & np.isfinite(people.path).all(axis=1))
        own = own[np.argsort(people.row[own])]
        if len(own) <= step:
            continue
        at, where = people.row[own], people.path[own]
        near = at[step:] - at[:-step] <= 2 * step
        speed = np.linalg.norm(where[step:] - where[:-step], axis=1) / np.maximum(1, at[step:] - at[:-step]) * fps
        middle = ((at[step:] + at[:-step]) // 2)[near]
        np.add.at(total, middle, np.minimum(speed[near], 6.0))
        np.add.at(count, middle, 1)
    calm = (count >= WAIT_PLAYERS) & (total / np.maximum(1, count) < WAIT_MS)
    reach = max(1, int(round(0.25 * fps)))
    busy = np.convolve(moving.astype(float), np.ones(2 * reach + 1), "same") > 0
    still = calm & ~busy
    # a frame or two where a player is lost does not end a wait
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(np.int8), 0]))
    runs = [[int(s), int(e)] for s, e in zip(edges[::2], edges[1::2])]
    joined: list[list[int]] = []
    for run in runs:
        if joined and run[0] - joined[-1][1] <= reach and not busy[joined[-1][1] : run[0]].any():
            joined[-1][1] = run[1]
        else:
            joined.append(run)
    return [(s, e) for s, e in joined if (e - s) / fps >= WAIT_S]


def _played(contact: Contact, linked: bool) -> bool:
    """Whether a contact counts as play: a touch tied to another by a flight, or a clear break of the path on a
    player (not a jump from one ball to another), or the floor a flight reaches."""
    if contact.what == "touch":
        return contact.change <= TOUCH_JUMP_MS and (linked or contact.change >= STRONG_MS)
    return contact.what == "floor" and linked


def assemble(play: Play) -> list[Rally]:
    """The rallies: the stretches where the ball is in play, cut at each wait and at each serve."""
    court = play.calibration.court
    cs, fps = play.contacts, play.fps
    linked = set()
    for chain in play.chains:
        touches = [k for k in chain if cs[k].what == "touch"]
        flight = play.flights.get(chain[0])
        flies = flight is not None and (
            flight.speed >= 8.0 or float(flight.at(np.linspace(flight.t0, flight.t1, 8))[:, 2].max()) >= 1.6
        )
        if len(touches) >= 2 or flies:
            linked.update(chain)
    played = [k for k, c in enumerate(cs) if _played(c, k in linked)]
    moving = in_play(play)
    for k in played:
        moving[min(len(moving) - 1, cs[k].row)] = True
    rows = np.flatnonzero(moving)
    out: list[Rally] = []
    if not len(rows):
        return out
    waiting = waits(play, moving)
    wait_end = np.array([e for _, e in waiting], int)
    gap = int(round(GAP_S * fps))
    cut = np.diff(rows) > gap
    for i, (x, y) in enumerate(zip(rows, rows[1:])):
        if play.segment(x / fps)[0] != play.segment(y / fps)[0] or ((wait_end > x) & (wait_end <= y)).any():
            cut[i] = True
    last_touch = -1e9
    for piece in np.split(rows, np.flatnonzero(cut) + 1):
        t0, t1 = piece[0] / fps, piece[-1] / fps
        start, until = play.segment(t0)
        chunk = [k for k in played if t0 - 1e-6 <= cs[k].t <= t1 + 1e-6]
        touches = [k for k in chunk if cs[k].what == "touch"]
        waited = bool(
            ((wait_end <= piece[0]) & (wait_end >= piece[0] - SERVE_AFTER_S * fps) & (wait_end / fps >= start)).any()
        )
        first = cs[touches[0]] if touches else None
        flying = bool(touches) and play.flights.get(touches[0]) is not None
        seen = False
        if first is not None and first.t - last_touch >= QUIET_S:
            behind = first.stood[1] < SERVE_LINE_M or first.stood[1] > court.length - SERVE_LINE_M
            seen = _is_serve(first, play.flights.get(touches[0]), court) or (waited and behind)
        served = seen or waited
        underway = t0 - start <= UNDERWAY_S and not served
        span = cs[touches[-1]].t - first.t if touches else 0.0
        teams = {_team(cs[k], court) for k in touches}
        enough = len(touches) >= 2 and (span >= MIN_RALLY_S or len(touches) >= 3)
        alone = flying and (seen or not first.seen)  # a serve, or a ball already in the air, nobody touches again
        long = len(piece) / fps >= PLAY_MIN_S  # the ball is in play, whoever touches it
        if touches:
            last_touch = max(cs[k].t for k in touches)
        if not (
            ((served or underway) and (enough or alone or long))
            or (len(touches) >= 4 and len(teams) == 2 and span >= MIN_RALLY_S)
        ):
            continue
        # the floor ends the rally: what follows is the ball that bounces away
        floor = next((i for i, k in enumerate(chunk) if cs[k].what == "floor"), None)
        if floor is not None:
            chunk = chunk[: floor + 1]
        if seen:
            begin = first.t
        elif served or first is None:
            begin = t0
        else:
            begin = max(start, t0 - 0.5) if underway else first.t
        view = first.view if first is not None else int(play.track.view[piece[0]])
        rally = Rally(float(begin), cs[chunk[-1]].t if chunk else t1, view, served=served, serve_seen=seen)
        if served and first is not None:
            rally.serving = (
                _team(first, court) if seen else _serving_from_players(play, first.t, 1 - _team(first, court))
            )
        rally.contacts = [cs[k] for k in chunk]
        rally.flights = [play.flights.get(k) for k in chunk]
        rally.until = until
        out.append(rally)
    return out


def thin(rally: Rally, court) -> None:
    """A team plays the ball three times at most (a block before them not counted) and nobody twice in a
    third of a second: of the touches read against that, the clearest ones stay."""
    groups: list[list[int]] = []
    for index, contact in enumerate(rally.contacts):
        if contact.what != "touch":
            continue
        if groups and _team(rally.contacts[groups[-1][-1]], court) == _team(contact, court):
            groups[-1].append(index)
        else:
            groups.append([index])
    drop: set[int] = set()
    for group in groups:
        kept = [group[0]]
        for index in group[1:]:
            if rally.contacts[index].t - rally.contacts[kept[-1]].t >= SAME_TOUCH_S:
                kept.append(index)
            elif rally.contacts[index].change > rally.contacts[kept[-1]].change:
                drop.add(kept[-1])
                kept[-1] = index
            else:
                drop.add(index)
        if len(kept) > TEAM_TOUCHES + 1:
            clearest = sorted(kept, key=lambda index: -rally.contacts[index].change)[: TEAM_TOUCHES + 1]
            drop.update(set(kept) - set(clearest))
    if drop:
        keep = [index for index in range(len(rally.contacts)) if index not in drop]
        rally.contacts = [rally.contacts[index] for index in keep]
        rally.flights = [rally.flights[index] for index in keep]


def name_touches(rally: Rally, court) -> None:
    """Gives each touch of a rally its kind, from the order of play."""
    touches = [(i, c) for i, c in enumerate(rally.contacts) if c.what == "touch"]
    side, count, arrival = None, 0, "serve"
    previous: Contact | None = None
    for position, (index, contact) in enumerate(touches):
        team = _team(contact, court)
        flight = rally.flights[index]
        following = touches[position + 1][1] if position + 1 < len(touches) else None
        crosses = following is not None and _team(following, court) != team
        if following is None and flight is not None:
            ahead = flight.to_floor(REST_S + flight.t1 - flight.t0)
            crosses = (ahead is not None and _side(ahead[1][1], court) != team) or flight.crossing(
                court.net_y
            ) is not None
        fast = flight is not None and flight.speed >= ATTACK_MS
        high = contact.place[2] >= court.net_height - ATTACK_Z or contact.jump > 0.2
        if position == 0 and not (rally.served and not rally.serve_seen):
            side, count = team, 1
            if rally.served:
                contact.kind = "serve"
            elif not contact.seen:
                # the video starts on this ball: a serve when it comes from behind an end line
                behind = contact.place[1] < 0.5 or contact.place[1] > court.length - 0.5
                contact.kind = "serve" if behind else "attack" if crosses and (fast or high) else "other"
            else:
                contact.kind = "attack" if crosses and (fast or high) else "free_ball" if crosses else "dig"
            arrival = contact.kind if contact.kind in ("serve", "attack") else "free_ball"
            previous = contact
            continue
        if team != side:
            side, count = team, 1
            near_net = abs(contact.stood[1] - court.net_y) < BLOCK_NET_M
            quick = previous is not None and contact.t - previous.t < BLOCK_S
            tall = contact.place[2] > court.net_height - 0.35
            if arrival == "attack" and near_net and quick and tall:
                contact.kind, count = "block", 0
            else:
                contact.kind = "reception" if arrival == "serve" else "dig"
        else:
            count += 1
            contact.kind = "set" if count == 2 else "other"
        if crosses and contact.kind != "block":
            if count >= 2:
                # sent over after a pass: an attack, unless it is seen to be slow and played from the floor
                contact.kind = "attack" if (fast or high or flight is None) else "free_ball"
            elif fast and high:
                contact.kind = "attack"  # played over on the first touch, on purpose
        if crosses or contact.kind == "block":
            arrival = "attack" if contact.kind in ("attack", "block") else "free_ball"
        previous = contact
    rally.crossings = sum(1 for a, b in zip(touches, touches[1:]) if _team(a[1], court) != _team(b[1], court))


def decide(rally: Rally, court) -> None:
    """Who won the rally, and why."""
    touches = [(i, c) for i, c in enumerate(rally.contacts) if c.what == "touch"]
    if not touches:
        return  # the ball was in play but no touch of it is read: the owner tells who won
    index, last = touches[-1]
    team = _team(last, court)
    other = 1 - team
    final = rally.contacts[-1]
    flight = rally.flights[index]
    before = next((c for _, c in reversed(touches[:-1]) if _team(c, court) != team), None)
    scored = {"attack": "kill", "serve": "ace", "block": "block"}

    def credit(to_last: bool) -> None:
        """The point goes to the team of the last touch (to_last) or against it."""
        if to_last:
            rally.winner, rally.by, rally.reason = team, last.player, scored.get(last.kind, "ball_down")
        elif last.kind in ("serve", "attack"):
            rally.winner, rally.by = other, last.player
            rally.reason = "serve_error" if last.kind == "serve" else "attack_error"
        elif before is not None and before.kind in scored and last.kind in ("reception", "dig", "block"):
            # they could not keep up what the other team sent
            rally.winner, rally.by = other, before.player
            rally.reason = "blocked_out" if last.kind == "block" else scored[before.kind]
        else:
            rally.winner, rally.reason = other, "ball_down"

    landing, seen = None, False
    if final.what == "floor" and final.place is not None:
        landing, seen, rally.end = final.place, True, final.t
    elif flight is not None:
        ahead = flight.to_floor(REST_S + flight.t1 - flight.t0)
        if ahead is not None:
            landing, seen = ahead[1], ahead[0] - flight.t1 <= 0.35
            rally.end = max(rally.end, min(ahead[0], flight.t1 + REST_S))
    if flight is not None and landing is not None and _side(landing[1], court) != _side(flight.p0[1], court):
        # under the top of the net, between the posts: the ball stays on the side it was hit from
        over = flight.crossing(court.net_y)
        if over is None:
            long = Flight(flight.t0, flight.t0 + REST_S, flight.p0, flight.v0, flight.rms_px, flight.seen)
            over = long.crossing(court.net_y)
        if over is not None and over[1][2] < court.net_height - 0.1 and -0.5 < over[1][0] < court.width + 0.5:
            rally.landing, rally.landing_in = np.array([over[1][0], court.net_y, 0.0]), True
            rally.confident = bool(seen and over[1][2] < court.net_height - 0.45)
            credit(False)
            if rally.reason == "ball_down":
                rally.reason = "net"
            return
    if landing is None:
        # the end was not seen: what was sent over scored, what was not went down
        rally.confident = False
        if last.kind in ("attack", "serve", "block", "free_ball"):
            credit(True)
        else:
            credit(False)
            rally.landing, rally.landing_in = np.r_[last.stood, 0.0], True
        return
    rally.landing, rally.landing_in = landing, _in(landing, court)
    rally.confident = bool(seen and _from_line(landing, court) >= SURE_M)
    if rally.landing_in:
        credit(_side(landing[1], court) != team)
    else:
        credit(False)
        if rally.reason == "ball_down":
            rally.reason = "out"


def explain(rally: Rally, court) -> None:
    """Why a point was won, when who won it is known from elsewhere (the next serve): from its last touches."""
    touches = [c for c in rally.contacts if c.what == "touch"]
    if rally.winner < 0 or not touches:
        return
    last = touches[-1]
    team = _team(last, court)
    scored = {"attack": "kill", "serve": "ace", "block": "block"}
    before = next((c for c in reversed(touches[:-1]) if _team(c, court) != team), None)
    if team == rally.winner:
        rally.reason, rally.by = scored.get(last.kind, "ball_down"), last.player
    elif last.kind in ("serve", "attack"):
        rally.reason, rally.by = ("serve_error" if last.kind == "serve" else "attack_error"), last.player
    elif before is not None and before.kind in scored and last.kind in ("reception", "dig", "block"):
        rally.reason, rally.by = ("blocked_out" if last.kind == "block" else scored[before.kind]), before.player
    else:
        rally.reason, rally.by = "ball_down", -1


def over_net(play: Play, rally: Rally) -> bool:
    """Whether the ball of a rally is seen going over the net: above the tape on the picture between the posts, or,
    from a camera that looks along the net, from one side of its line to the other. True when the view is not
    calibrated (nothing to tell)."""
    view, court, track, fps = int(rally.view), play.calibration.court, play.track, play.fps
    if not play.calibration.has(view):
        return True
    xs = np.linspace(0.0, court.width, 41)
    tape = play.calibration.image(view, np.c_[xs, np.full_like(xs, court.net_y), np.full_like(xs, court.net_height)])
    foot = play.calibration.image(view, np.c_[xs, np.full_like(xs, court.net_y), np.zeros_like(xs)])
    net_px = float(np.nanmedian(np.abs(foot[:, 1] - tape[:, 1])))
    if not np.isfinite(tape).all() or not net_px > 0:
        return True
    rows = np.arange(int(round(rally.start * fps)), min(len(track.xy), int(round(rally.end * fps)) + 1))
    rows = rows[(track.view[rows] == view) & np.isfinite(track.xy[rows, 0])]
    bx, by = track.xy[rows, 0], track.xy[rows, 1]
    span = float(np.ptp(tape[:, 0]))
    if span < ALONG_NET * net_px:
        line = np.polyfit(np.r_[tape[:, 1], foot[:, 1]], np.r_[tape[:, 0], foot[:, 0]], 1)
        side = np.sign(bx - np.polyval(line, by))
        held, last = 0, 0.0
        for k in range(len(side)):
            held = held + 1 if k and side[k] == side[k - 1] else 1
            if held == SIDE_HELD and side[k] != 0:
                if last and side[k] != last:
                    return True
                last = side[k]
        return False
    order = np.argsort(tape[:, 0])
    between = (bx >= tape[:, 0].min()) & (bx <= tape[:, 0].max())
    above_m = (np.interp(bx, tape[order, 0], tape[order, 1]) - by) / (net_px / court.net_height)
    return bool((between & (above_m > OVER_NET_M)).any())


def read(found: dict, calibration: Calibration, people: People, roster: Roster, track: Path) -> list[Rally]:
    """The rallies of a video, in order."""
    court = calibration.court
    play = Play(found, calibration, people, track)
    out = [rally for rally in assemble(play) if over_net(play, rally)]
    for rally in out:
        thin(rally, court)
        name_touches(rally, court)
        decide(rally, court)
    for rally in out:
        rally.end = float(min(rally.end, rally.until))
    for rally, following in zip(out, out[1:]):
        # the team that serves next won the point: surer than any landing
        same = play.segment(rally.start)[0] == play.segment(following.start)[0]
        if same and following.served and following.serving >= 0 and following.start - rally.end <= NEXT_SERVE_S:
            if rally.winner != following.serving:
                rally.winner, rally.reason, rally.by = following.serving, "unknown", -1
                rally.landing, rally.landing_in = None, None  # read wrong, since it gave the other team
                explain(rally, court)
            rally.confident = True
    return out
