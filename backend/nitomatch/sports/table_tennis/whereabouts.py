"""Where the ball was, frame by frame, once the rallies are read: what the drawn video shows.

The track that the reading starts from (ball.link) is a draft: it takes the best candidate within reach of a fast ball,
and may so go from our ball to the next table's, behind the player who has just hit ours. The reading then finds
which flights obey the laws of the game and of physics, and leaves such a leap unexplained. Here the draft is
corrected by what was read:

  * along a flight that was well seen, the ball is the candidate next to it, the draft's own if it is (a fast ball is a
    streak with a candidate at each end, and the draft keeps to one). Where there is none, it was hidden: its
    place is worked out from the flight, and marked as such (`guessed`), never as seen;
  * elsewhere the draft is cut where no ball could go (`leaps`), and of two pieces that cannot be one ball (`meet`) only
    the better one is kept, unless the other falls as a ball does (`falling`): it is then one too. Nothing is made up
    there: the ball is not shown;
  * except before a serve. The server's head, arm or body often hides the end of the toss, and what happens then is
    known: the ball falls until it is struck. Its fall is prolonged that far (`toss`), and marked as worked out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .reading import SERVE, Event, Eye

SURE = 0.5  # how well a flight must fit the ball seen for its path to be believed
NEAR_M = 0.25  # metres around that path where a candidate is the ball
OFF_M = 0.25  # metres a move may be off what the moves around it say
STILL_M = 0.1  # metres: what goes no further in `SMALL` pictures or more is not a ball in flight
SMALL = 4  # samples: a shorter piece beside a leap is a thing taken for the ball
AT_HAND = 2  # samples: beside a stroke, that may be on the hand or the racket
LOST_S = 0.2  # without the ball: time for one stroke or one bounce, not for both
G = 9.81
FALL_S = 0.3  # a fall is told from a hand's move from this long on
FALL = (0.6, 2.0)  # of the gravity at the table: the ball may be nearer to the camera, or further
FALL_M = 0.03  # metres off the parabola
TOSS_S = 0.7  # how long before the stroke a toss is looked for
TOSS_SEEN = 5  # samples of it, at least
TOSS_AT_HAND = 8  # samples before the stroke that may be on the hand, the racket or a shadow
TOSS_LOST_S = 0.3  # the longest fall worked out: beyond, what was seen says too little
TOSS_END_M = 0.2  # metres between the end of the fall and the place of the stroke
LINE_M = 0.08  # metres off the line of the ball that comes out of the stroke
TOSS_ASIDE = 2.5  # m/s across the picture: more is a throw, not a toss


@dataclass
class Whereabouts:
    xy: np.ndarray  # (n, 2) reference pixels, NaN where nothing is known
    seen: np.ndarray  # (n,) the ball was seen there
    guessed: np.ndarray  # (n,) nobody saw it: worked out from its flight


def whereabouts(stretches, rallies, ball: list[np.ndarray], eye: Eye, fps: float, metre: float) -> Whereabouts:
    """`stretches`: the draft (events.Stretch), `rallies`: what was read from it, `ball`: the candidates of every
    frame, `metre`: its pixels at the table."""
    n = len(ball)
    out = Whereabouts(np.full((n, 2), np.nan), np.zeros(n, bool), np.zeros(n, bool))
    for s in stretches:
        f = s.f0 + np.flatnonzero(s.track.seen)
        out.xy[f], out.seen[f] = s.track.xy[f - s.f0], True
    told = np.zeros(n, bool)
    for r in rallies:
        for a, b in zip(r.events[:-1], r.events[1:]):
            if a.fit >= SURE and not a.hidden and not b.hidden:
                _follow(a, b, ball, eye, fps, metre, out, told)
    for s in stretches:
        _one_ball(out, told, s.f0, s.f1, fps, metre)
    for r in rallies:
        if r.events:
            _toss(r.events[0], eye, fps, out)
    return out


def flight(a: Event, b: Event, f: np.ndarray, fps: float) -> np.ndarray:
    """The places (table metres) of the ball at the frames `f`, between two events."""
    T = (b.f - a.f) / fps
    u = ((f - a.f) / max(b.f - a.f, 1e-6))[:, None]
    p = a.p + (b.p - a.p) * u
    p[:, 2] -= 0.5 * a.fall * T * T * (u * (1 - u))[:, 0]
    return p


def _follow(a: Event, b: Event, ball, eye: Eye, fps: float, metre: float, out: Whereabouts, told: np.ndarray) -> None:
    """The ball along one flight: the draft or another candidate next to it, else the flight itself."""
    fs = np.arange(max(0, int(np.ceil(a.f))), min(len(ball) - 1, int(np.floor(b.f))) + 1)
    places = flight(a, b, fs, fps)
    path, near = eye.project(places), NEAR_M * np.array([eye.scale(p) for p in places])
    aside = out.seen[fs] & (np.linalg.norm(out.xy[fs] - path, axis=1) >= near)
    if _another_way(out.xy[fs], aside, metre):
        return
    for f, q, reach, far in zip(fs, path, near, aside):
        told[f] = True
        if out.seen[f] and not far:
            continue
        c = ball[f]
        off = np.hypot(*(c[:, :2] - q).T) if len(c) else np.array([np.inf])
        i = int(np.argmin(off))
        out.seen[f] = off[i] < reach
        out.guessed[f] = not out.seen[f]
        out.xy[f] = c[i, :2] if out.seen[f] else q


def _another_way(xy: np.ndarray, aside: np.ndarray, metre: float) -> bool:
    """Whether the draft follows a ball beside the flight read, for `SMALL` pictures in a row or more: the ball was seen
    all along, and the flight was read wrong. Something still, or a shorter piece, is no reason to leave the flight."""
    edge = np.flatnonzero(np.diff(np.r_[0, aside.astype(int), 0]))
    for i, j in zip(edge[::2], edge[1::2]):
        p = xy[i:j]
        moves = np.linalg.norm(p - p[0], axis=1).max() > STILL_M * metre
        if j - i >= SMALL and moves and not leaps(np.arange(j - i), p, metre).any():
            return True
    return False


def leaps(f: np.ndarray, xy: np.ndarray, metre: float) -> np.ndarray:
    """Which moves between the samples `xy` (at the frames `f`) no ball makes: (len(f) - 1,) booleans. A bounce or a
    stroke may come in the middle of a move: the ball then goes some of the way at the velocity it had before, and the
    rest at the one it has after, so it ends on the line between the two places these lead to. A move that crosses a
    metre at once, between two slow ones, goes from one thing to another."""
    if len(f) < 3:
        return np.zeros(max(0, len(f) - 1), bool)
    dt = np.diff(f)[:, None].astype(float)
    v = np.diff(xy, axis=0) / dt
    before, after = np.vstack([v[1], v[:-1]]), np.vstack([v[1:], v[-2]])
    turn = after - before
    share = np.clip(((v - before) * turn).sum(1) / np.maximum((turn**2).sum(1), 1e-9), 0, 1)
    off = np.linalg.norm((v - before - share[:, None] * turn) * dt, axis=1)
    return off > OFF_M * metre


def _one_ball(out: Whereabouts, told: np.ndarray, f0: int, f1: int, fps: float, metre: float) -> None:
    """Takes away from the frames f0..f1 the pieces of path that cannot be the same ball as the others: those kept are
    the most frames together, and never against a flight that was read or a ball that falls (`told`)."""
    fs = f0 + np.flatnonzero(out.seen[f0:f1] | out.guessed[f0:f1])
    if not len(fs):
        return
    cut = leaps(fs, out.xy[fs], metre) & ~(told[fs[:-1]] & told[fs[1:]])
    cut |= np.diff(fs) > LOST_S * fps
    pieces = [p for p in np.split(fs, np.flatnonzero(cut) + 1) if len(p) >= SMALL or told[p].any()]
    sure = told.copy()
    for p in pieces:
        if not told[p].any():
            sure[falling(p, out.xy[p], fps, metre)] = True
    worth = np.array([len(p) + len(fs) * sure[p].sum() for p in pieces], float)
    best, back = worth.copy(), np.full(len(pieces), -1)
    off = np.zeros(
        (len(pieces), 2), int
    )  # samples taken off the end of the piece before, and off the start of this one
    for j, b in enumerate(pieces):
        for i in range(j - 1, -1, -1):
            a = pieces[i]
            apart = b[0] - a[-1] > LOST_S * fps or (told[a].any() and told[b].any())  # both read: both ours
            if best[i] + worth[j] > best[j]:
                ends = (0, 0) if apart else join(a, out.xy[a], b, out.xy[b], fps, metre)
                if ends is None and sure[a].any() and sure[b].any():
                    ends = (0, 0)  # what links them was not seen, but each is a ball
                if ends is not None:
                    best[j], back[j], off[j] = best[i] + worth[j], i, ends
            if apart and best[i] >= best[:i].max(initial=0.0):
                break  # none before it is worth more
    keep = np.zeros(len(out.seen), bool)
    j, end = (int(np.argmax(best)) if pieces else -1), 0
    while j >= 0:
        p = pieces[j]
        keep[p[off[j, 1] : len(p) - end]] = True
        j, end = int(back[j]), int(off[j, 0])
    gone = fs[~keep[fs]]
    out.xy[gone], out.seen[gone], out.guessed[gone] = np.nan, False, False


def _toss(e: Event, eye: Eye, fps: float, out: Whereabouts) -> None:
    """The ball of a toss up to the stroke `e`, where it was hidden or something else was taken for it."""
    if e.kind != SERVE or e.hidden or e.fit < SURE:
        return
    metre = eye.scale(e.p)
    got = toss(e.f, eye.project(e.p) / metre, out.seen, out.xy / metre, fps)
    if got is None:
        return
    f, path = got[0], got[1] * metre
    wrong = ~out.seen[f] | (np.linalg.norm(out.xy[f] - path, axis=1) > NEAR_M * metre)
    new = f[wrong & ~out.guessed[f]]
    out.xy[new], out.seen[new], out.guessed[new] = path[wrong & ~out.guessed[f]], False, True


def toss(end: float, place: np.ndarray, seen: np.ndarray, xy: np.ndarray, fps: float):
    """The fall of the ball to the stroke read at the frame `end` and at `place`: (frames, places), None if what was
    seen does not fall there. In metres of the picture at the stroke.

    The stroke may have been hidden too, and then be read late, at the first sight of the ball that leaves it: the fall
    is in that case prolonged to where it meets the line of the ball that comes out."""
    last = int(np.ceil(end))
    fs = np.arange(max(0, last - int(TOSS_S * fps)), last)
    fs = fs[seen[fs]]
    for h in _runs(fs, end, fps):
        t = (h - end) / fps
        k = _parabola(t, xy[h], np.ones(len(h)))
        off = np.linalg.norm(xy[h] - np.vander(t, 3) @ k, axis=1)
        aside, down = 2 * k[0] / G
        if (
            np.sqrt((off**2).mean()) > FALL_M
            or not FALL[0] < down < FALL[1]
            or abs(aside) > FALL[0]
            or abs(k[1, 0]) > TOSS_ASIDE
            or np.ptp(xy[h], axis=0).max() < STILL_M
        ):
            continue
        if np.linalg.norm(place - k[2]) > TOSS_END_M:
            return _met(h, k, end, seen, xy, fps)
        k = _parabola(np.r_[t, 0.0], np.vstack([xy[h], place]), np.r_[np.ones(len(h)), 2.0])
        f = np.arange(h[0], last)
        return f, np.vander((f - end) / fps, 3) @ k
    return None


def _runs(fs: np.ndarray, end: float, fps: float):
    """The runs of the frames `fs` a toss may have been seen in, those that go nearest to the stroke first."""
    for off in range(min(TOSS_AT_HAND, len(fs) - TOSS_SEEN) + 1):
        g = fs[: len(fs) - off]
        if end - g[-1] > TOSS_LOST_S * fps:
            return
        for n in range(len(g), TOSS_SEEN - 1, -1):
            if n >= 0.6 * (g[-1] - g[-n] + 1):
                yield g[-n:]


def _parabola(t: np.ndarray, p: np.ndarray, weight: np.ndarray) -> np.ndarray:
    w = weight[:, None]
    return np.linalg.lstsq(np.vander(t, 3) * w, p * w, rcond=None)[0]


def _met(h: np.ndarray, k: np.ndarray, end: float, seen: np.ndarray, xy: np.ndarray, fps: float):
    """The fall `k`, seen at the frames `h`, up to the ball that comes out of a stroke nobody saw."""
    after = np.arange(max(h[-1] + 1, int(np.ceil(end)) - 1), min(len(seen), int(np.ceil(end)) + 5))
    after = after[seen[after]][:SMALL]
    if len(after) < 3:
        return None
    t = (after - end) / fps
    line = np.polyfit(t, xy[after], 1)
    if np.linalg.norm(np.vander(t, 2) @ line - xy[after], axis=1).max() > LINE_M:
        return None
    ts = np.arange(h[-1] + 0.25, after[0] + 0.01, 0.25)
    gap = np.linalg.norm(np.vander((ts - end) / fps, 3) @ k - np.vander((ts - end) / fps, 2) @ line, axis=1)
    if gap.min() > TOSS_END_M:
        return None
    f = np.arange(h[0], after[0])
    t = (f - end) / fps
    return f, np.where((f <= ts[gap.argmin()])[:, None], np.vander(t, 3) @ k, np.vander(t, 2) @ line)


def falling(f: np.ndarray, xy: np.ndarray, fps: float, metre: float) -> np.ndarray:
    """The longest run of the frames `f` along which the places `xy` fall as a ball in the air does, empty if none does
    for long enough. Such a run is a ball by itself, whatever is known of what comes before and after: a serve's toss,
    whose ball is then hidden for both the stroke and the bounce. A hand or a racket does not fall that way."""
    least = int(np.ceil(FALL_S * fps))
    for n in range(len(f), least - 1, -1):
        for i in range(len(f) - n + 1):
            t, p = (f[i : i + n] - f[i]) / fps, xy[i : i + n] / metre
            path = np.vander(t, 3)
            k = np.linalg.lstsq(path, p, rcond=None)[0]
            aside, down = 2 * k[0] / G
            off = np.sqrt(((p - path @ k) ** 2).sum(1).mean())
            if FALL[0] < down < FALL[1] and abs(aside) < FALL[0] and off < FALL_M and np.ptp(p, axis=0).max() > STILL_M:
                return f[i : i + n]
    return f[:0]


def join(fa: np.ndarray, a: np.ndarray, fb: np.ndarray, b: np.ndarray, fps: float, metre: float):
    """How many samples to take off the end of the piece `a` and off the start of `b` for them to be one ball, None if
    they are not. At a stroke the hand and the racket are beside the ball: the samples next to it may be on them."""
    for n in range(2 * AT_HAND + 1):
        for i in range(max(0, n - AT_HAND), min(n, AT_HAND) + 1):
            ka, kb = len(a) - i, n - i
            if ka < 2 or len(b) - kb < 2 or fb[kb] - fa[ka - 1] > LOST_S * fps:
                continue
            if meet(fa[:ka], a[:ka], fb[kb:], b[kb:], fps, metre):
                return i, n - i
    return None


def meet(fa: np.ndarray, a: np.ndarray, fb: np.ndarray, b: np.ndarray, fps: float, metre: float) -> bool:
    """Whether the end of the piece `a` (places at the frames `fa`) and the start of `b` lead to one another, with one
    turn at most in between."""
    if min(len(a), len(b)) < 2:
        return False
    ts = np.linspace(fa[-1], fb[0], 13)
    free = OFF_M + 0.5 * G * ((fb[0] - fa[-1]) / fps) ** 2  # the lines are straight, a flight is not
    for i in (2, 4):  # a stroke may come just before the end of a piece: its last move then says more than those before
        for j in (2, 4):
            va = (a[-1] - a[-i:][0]) / (fa[-1] - fa[-i:][0])
            vb = (b[:j][-1] - b[0]) / (fb[:j][-1] - fb[0])
            gap = a[-1] + va * (ts - fa[-1])[:, None] - b[0] - vb * (ts - fb[0])[:, None]
            if np.linalg.norm(gap, axis=1).min() < free * metre:
                return True
    return False
