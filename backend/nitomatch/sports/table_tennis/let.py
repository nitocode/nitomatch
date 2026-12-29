"""Whether a serve was played again: a let is not a point (ITTF Laws 2.9).

Most lets are called for a serve that touches the net on its way. Nothing in the picture says "let", but three things
seldom happen in a point:

- the ball's path breaks just over the net, between the two bounces of the serve;
- a good return comes to the server, who leaves it: they heard the net, or the umpire's call;
- nobody returns the serve and the receiver stands straight: they were not ready, or the ball was only
  sent over to them.

Each is a doubt, not a decision: it makes the rally less likely to be a point, and the search of the score (scoring.py)
weighs it with the order of the serves and the umpire's board. A serve that brushes the net without a sign from the
ball nor from the players is not seen here.
"""

from __future__ import annotations

import numpy as np

from . import arcs as arcmod
from .ball import Track
from .going import Going
from .reading import BOUNCE, HIT, SERVE, SERVED, Event, Eye
from .table import NET_H, NET_Y, WIDTH

STROKES = 3  # a longer rally was played
DOUBT = 20.0  # how many times more often each sign comes with a let than with a point

# the net: the serve's path as two curves that meet there, against one
LOOKS = 7  # the ball seen that many times between the two bounces, or nothing is said
GAIN, REST = 4.0, 0.3  # what the break must explain, in variances of the ball's place, and the share it may leave
JUMPS = (0.3, 3.0)  # m/s: the change of speed a touch may give; more is a track that lost the ball
AROUND_S = 0.06  # when the ball reaches the net is known this well

# the players, against what they do in the long rallies (going.py)
LEFT = 0.52  # of the usual movement, on average: the server did not play the ball that came back
LEFT_S = (-0.1, 0.5)  # around the bounce of the return
UPRIGHT = 1.12  # of the usual stature: the receiver was not waiting for a serve
SERVED_S = (-0.2, 0.4)  # around the serve's second bounce


def doubt(events: list[Event], tr: Track, f0: int, going: Going, eye: Eye, fps: float) -> float:
    """How many times likelier than usual it is that this rally is a let: 1 when nothing says so. `tr`: the ball's
    track, its sample i being frame f0 + i."""
    strokes = sum(e.kind in (SERVE, HIT) for e in events)
    if events[0].kind not in (SERVE, SERVED) or strokes > STROKES:
        return 1.0
    server = events[0].end
    over = next((e for e in events if e.kind == BOUNCE and e.end != server), None)
    if over is None:  # a serve that failed is a point
        return 1.0
    signs = 0
    first = next((e for e in events if e.kind == SERVED), None)
    if first is not None and not first.hidden and not over.hidden:
        signs += touched(first, over, tr, f0, eye, fps)
    back = next((e for e in events if e.kind == BOUNCE and e.end == server), None)
    if back is not None:
        moved = going.during(server, back.f + LEFT_S[0] * fps, back.f + LEFT_S[1] * fps)[0]
        signs += moved < LEFT
    if not any(e.kind == HIT for e in events):
        stature = going.during(1 - server, over.f + SERVED_S[0] * fps, over.f + SERVED_S[1] * fps)[1]
        signs += stature > UPRIGHT
    return DOUBT**signs


def touched(a: Event, b: Event, tr: Track, f0: int, eye: Eye, fps: float) -> bool:
    """Whether the ball touched the net between the two bounces of a serve."""
    f = np.arange(int(np.ceil(a.f + 0.3)), int(b.f - 0.3) + 1) - f0
    f = f[(f >= 0) & (f < len(tr.seen))]
    f = f[tr.seen[f]]
    if len(f) < LOOKS or abs(b.p[1] - a.p[1]) < 1e-6:
        return False
    at = a.f + (NET_Y - a.p[1]) / (b.p[1] - a.p[1]) * (b.f - a.f) - f0
    t = (f - at) / fps
    sd = arcmod.noise(tr, f)
    seen = tr.xy[f] / sd[:, None]
    curve = np.stack([np.ones_like(t), t, t * t], axis=1)

    def fit(x: np.ndarray) -> tuple[float, np.ndarray]:
        x = x / sd[:, None]
        c = np.linalg.lstsq(x, seen, rcond=None)[0]
        return float(((seen - x @ c) ** 2).sum()), c[-1]

    one, _ = fit(curve)
    two, jump = min(
        (fit(np.c_[curve, np.maximum(t - off, 0.0)]) for off in np.arange(-AROUND_S, AROUND_S + 0.001, 0.01)),
        key=lambda x: x[0],
    )
    speed = float(np.hypot(*jump)) / eye.scale(np.array([WIDTH / 2, NET_Y, NET_H]))
    return one - two > GAIN and two < REST * one and JUMPS[0] <= speed <= JUMPS[1]
