"""What each hit is, read from the hitter's pose and the ball's flight (rule based, explainable):

  * serve: the first hit of a rally, from behind a baseline (events.py); return: the hit after it;
  * forehand / backhand: the side of the body the ball is met on (the racket's when it is seen, racket.py, and the
    wrist that holds it), against the hitter's racket hand. The racket hand is the one the racket is seen in over all
    of a player's shots (racket_hands), unless the owner gave it;
  * volley: met before it bounced, near the net; smash: the same, met overhead and not a serve;
  * groundstroke: the side cannot be told (the ball in front of the body, the pose not seen);
  * lob: the flight climbs above 4.5 m; drop shot: slow and bouncing within 4 m of the net.

Also, for every shot with a flight: its direction (cross-court, middle, down the line, from where it was hit to
where it bounced), its depth (zone of the bounce: short, middle, deep, from the net) and its speed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .court import PADEL, LENGTH, NET_Y, SERVICE_FROM_NET, WIDTH

L_SHO, R_SHO, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 9, 10, 11, 12
KINDS = ("serve", "return", "forehand", "backhand", "groundstroke", "volley", "smash", "lob", "drop")
OVERHEAD_Z = 2.3
LOB_APEX = 4.5
DROP_NET_M = 4.0
DROP_KMH = 60.0


# A gesture is read in the player's own frame, whatever way they face: `out` is how far to their right a point is
# from the middle of the body, in body heights. The player at end A turns their back to the camera (their right is the
# picture's right), the one at end B faces it.
BACK_S, AFTER_S = 0.35, 0.12  # seconds of the gesture looked at before and after the contact
TOGETHER = 0.13  # wrists closer than this (body heights) hold the racket together
MIN_KPT = 0.3
SIDE_LEAST = 0.66  # met_on below this: the side is not told, rather than told wrong now and then


@dataclass
class Gesture:
    """The hitter around the contact."""

    ball: float | None  # how far to the player's right the ball is met (body heights)
    left: np.ndarray  # (m, 2) the left wrist: to the player's right, up (from the hips), in body heights
    right: np.ndarray
    dt: np.ndarray  # (m,) seconds from the contact
    gap: np.ndarray  # (m,) distance between the wrists
    rackets: list = field(default_factory=list)  # racket.Seen: the racket in the hitter's hands


def gesture(players, slot: int, f: int, ball_xy, end: int, sps: float) -> Gesture | None:
    kp, bb = players.kpts[slot], players.bbox[slot]
    n = len(kp)
    lo, hi = max(0, f - int(round(BACK_S * sps))), min(n - 1, f + int(round(AFTER_S * sps)))
    near = [i for i in range(max(0, f - 3), min(n, f + 4)) if np.isfinite(bb[i, 0]) and np.isfinite(kp[i]).all()]
    if not near:
        return None
    tall = float(np.nanmedian([bb[i, 3] - bb[i, 1] for i in range(max(0, f - 12), min(n, f + 13))]))
    if not np.isfinite(tall) or tall < 12:
        return None
    sign = 1.0 if end == 0 else -1.0

    def middle(k):
        pts = [k[j, :2] for j in (L_SHO, R_SHO, L_HIP, R_HIP) if k[j, 2] > MIN_KPT]
        return np.mean(pts, axis=0) if len(pts) >= 2 else None

    at = min(near, key=lambda i: abs(i - f))
    m = middle(kp[at].astype(np.float64))
    ball = None
    if m is not None and np.isfinite(ball_xy[0]):
        ball = sign * (float(ball_xy[0]) - float(m[0])) / tall
    left, right, dt, gap = [], [], [], []
    for i in range(lo, hi + 1):
        k = kp[i].astype(np.float64)
        if not np.isfinite(k).all():
            continue
        c = middle(k)
        if c is None or k[L_WR, 2] < MIN_KPT or k[R_WR, 2] < MIN_KPT:
            continue
        q = [np.array([sign * (k[w, 0] - c[0]), c[1] - k[w, 1]]) / tall for w in (L_WR, R_WR)]
        left.append(q[0])
        right.append(q[1])
        dt.append((i - f) / sps)
        gap.append(float(np.linalg.norm(k[L_WR, :2] - k[R_WR, :2])) / tall)
    if not left and ball is None:
        return None
    return Gesture(ball, np.array(left).reshape(-1, 2), np.array(right).reshape(-1, 2), np.array(dt), np.array(gap))


def _around(g: Gesture, a: float, b: float) -> np.ndarray:
    return (g.dt >= a) & (g.dt <= b) if len(g.dt) else np.zeros(0, bool)


def _weights(dt: np.ndarray) -> np.ndarray:
    """How much each moment says of the contact: the contact itself, and what comes just before more than after."""
    return np.where((dt >= -0.17) & (dt <= 0.07), np.exp(-0.5 * ((dt + 0.02) / 0.06) ** 2), 0.0)


def met_on(g: Gesture, hand: str = "right") -> float:
    """The side of the body the ball is met on: above 0 the player's right, below 0 the left; its size says how sure
    it is (1: clear). The racket's side when it is seen; the racket hand's wrist; then, much less, the ball (off the
    strings it is on the other side a few hundredths of a second later) and where the hands were taken back to."""
    s = 0.0
    if g.rackets:
        w = _weights(np.array([r.dt for r in g.rackets])) * np.array([r.conf for r in g.rackets])
        if w.sum() > 0.02:
            out = float((w * [r.out for r in g.rackets]).sum() / w.sum())
            s += 1.6 * min(1.0, float(w.sum()) / 0.4) * float(np.clip(out / 0.2, -1.0, 1.0))
    if len(g.dt):
        w = _weights(g.dt)
        if w.sum() > 0.05:
            wrist = (g.right if hand == "right" else g.left)[:, 0]
            s += float(np.clip((w * wrist).sum() / w.sum() / 0.2, -1.0, 1.0))
    if g.ball is not None:
        s += 0.35 * float(np.clip(g.ball / 0.25, -1.0, 1.0))
    back = _around(g, -0.33, -0.12)
    if back.any():
        s += 0.35 * float(np.clip(0.5 * (g.left[back, 0] + g.right[back, 0]).mean() / 0.16, -1.0, 1.0))
    return s


def two_handed(g: Gesture) -> bool:
    now = _around(g, -0.15, 0.07)
    return bool(now.any() and np.median(g.gap[now]) < TOGETHER)


def _overhead(g: Gesture | None) -> bool:
    if g is None:
        return False
    if PADEL:
        # The hand can already be descending at the estimated contact frame.
        window = _around(g, -0.18, 0.12)
        return bool(window.any() and max(g.left[window, 1].max(), g.right[window, 1].max()) > 0.32)
    now = _around(g, -0.07, 0.07)
    return bool(now.any() and max(g.left[now, 1].max(), g.right[now, 1].max()) > 0.42)


def hand_vote(g: Gesture, overhead: bool) -> float:
    """What one shot says of the racket hand: above 0 right, below 0 left, 0 nothing. Holding the racket between the
    points says nothing (many right-handed players keep it in the left hand); the contact does:
      * the racket is seen in one hand, the other one away from it: the surest;
      * a serve or a smash is met with the racket arm up, the other one down by then;
      * a shot met with both hands on the racket is a backhand: it is met on the side opposite the racket hand."""
    v = 0.0
    for r in g.rackets:
        if abs(r.hold) > 0.08:
            v += r.conf * float(np.clip(r.hold / 0.3, -1.0, 1.0))
    if abs(v) > 0.2:
        return float(np.clip(v, -2.0, 2.0))
    now = _around(g, -0.07, 0.07)
    if not now.any():
        return 0.0
    if not overhead:
        # the wrists' side does not depend on the hand when they are together
        side = met_on(g)
        return -0.8 * float(np.clip(side, -1.0, 1.0)) if two_handed(g) and abs(side) > 0.6 else 0.0
    return 0.7 * float(np.clip((g.right[now, 1].mean() - g.left[now, 1].mean()) / 0.25, -1.0, 1.0))


def direction(hit_xy: np.ndarray, bounce: tuple[float, float], end: int) -> str:
    """Cross-court, middle or down the line: where the ball went across the court against where it was hit."""
    hx = float(hit_xy[0]) - WIDTH / 2
    bx = float(bounce[0]) - WIDTH / 2
    if abs(bx) < 1.2:
        return "middle"
    if abs(hx) < 1.0:
        return "middle" if abs(bx) < 2.0 else "angle"
    return "cross" if np.sign(hx) != np.sign(bx) else "line"


def depth(bounce: tuple[float, float], end: int) -> str:
    """Zone of the bounce in the opponent's half: short (inside the service boxes), middle, deep (the last 2.5 m)."""
    y = float(bounce[1])
    from_net = y - NET_Y if end == 0 else NET_Y - y
    if from_net < SERVICE_FROM_NET:
        return "short"
    if from_net > LENGTH / 2 - 2.5:
        return "deep"
    return "middle"


def classify(rally, players, hands: dict[int, str], sps: float, hand_of=None) -> None:
    """Names every hit of a rally (sets hit.kind and hit.detail). `hands`: racket hand per player slot; `hand_of(hit)`:
    that of who played it, when a slot may follow one partner, then the other."""
    for i, h in enumerate(rally.hits):
        fl = h.flight
        g = h.gesture
        detail: dict = {}
        hand = hand_of(h) if hand_of else hands.get(h.slot, "right")
        side = met_on(g, hand) if g is not None else 0.0
        stroke = None
        if abs(side) >= SIDE_LEAST:
            stroke = "forehand" if ("right" if side > 0 else "left") == hand else "backhand"
            detail["stroke_sure"] = round(min(1.0, abs(side) / 1.2), 2)
            if stroke == "backhand" and two_handed(g):
                detail["two_handed"] = True
        bounced_before = h.bounced if h.bounced is not None else True
        contact_z = float(h.p[2]) if h.p is not None else None
        near_net = abs(float(h.pos[1]) - NET_Y) < SERVICE_FROM_NET + 1.5
        if h.serve:
            kind = "serve"
        elif (
            i == 1 and rally.hits[0].serve and (not PADEL or (h.end != rally.hits[0].end and h.f - rally.f0 < 3 * sps))
        ):
            kind = "return"
        elif not bounced_before and contact_z is not None and contact_z > OVERHEAD_Z - 0.3 and _overhead(g):
            kind = "smash"
        elif not bounced_before and near_net:
            kind = "volley"
        else:
            kind = stroke or "groundstroke"
        if PADEL and kind not in ("serve", "return"):
            from .contacts import technique

            kind = technique(h, rally.hits[i - 1] if i else None, players, sps) or kind
        if fl is not None and fl.ok and kind not in ("serve", "smash") and not (PADEL and kind == "return"):
            if fl.apex > LOB_APEX:
                kind = "lob"
            elif fl.bounce is not None and fl.speed_kmh < DROP_KMH:
                from_net = abs(fl.bounce[1] - NET_Y)
                if from_net < DROP_NET_M and abs(h.pos[1] - NET_Y) > SERVICE_FROM_NET:
                    kind = "drop"
        if PADEL and h.high_arc and kind not in ("serve", "return", "smash"):
            kind = "lob"
        if stroke and kind in ("return", "volley", "lob", "drop"):
            detail["stroke"] = stroke
        if fl is not None and fl.ok:
            detail["speed_kmh"] = round(fl.speed_kmh, 1)
            if fl.bounce is not None:
                detail["direction"] = direction(h.pos, fl.bounce, h.end)
                detail["depth"] = depth(fl.bounce, h.end)
            detail["contact_z"] = round(contact_z if contact_z is not None else float(fl.p0[2]), 2)
            if fl.net_clearance is not None:
                detail["net_clearance"] = round(fl.net_clearance, 2)
        if PADEL:
            if h.detail.get("wall"):
                detail["wall"] = h.detail["wall"]
                if "wall_t" in h.detail:
                    detail["wall_t"] = h.detail["wall_t"]
                detail["variant"] = "bajada" if contact_z and contact_z >= 1.55 else "glass"
                if detail["wall"] in ("side_back", "back_side"):
                    detail["variant"] = "double_glass"
                    if "wall_times" in h.detail:
                        detail["wall_times"] = h.detail["wall_times"]
            elif (
                kind == "smash"
                and fl
                and fl.ok
                and 35 <= fl.speed_kmh <= 90
                and abs(float(h.pos[1]) - NET_Y) < SERVICE_FROM_NET
            ):
                detail["variant"] = "bandeja"
        h.kind = kind
        h.detail = {**{k: v for k, v in h.detail.items() if k == "second"}, **detail}


def racket_hands(hits) -> dict[int, tuple[str, float]]:
    """Each side's racket hand from all their shots (hit.side: who hit it): {side: (hand, how sure, 0..1)}. Missing
    when the shots say nothing or do not agree."""
    votes: dict[int, list[float]] = {}
    for h in hits:
        if h.side < 0 or h.gesture is None:
            continue
        v = hand_vote(h.gesture, h.serve or h.kind == "smash")
        if v:
            votes.setdefault(h.side, []).append(v)
    out = {}
    for side, vs in votes.items():
        tot, size = sum(vs), sum(abs(v) for v in vs)
        if size >= 1.0 and abs(tot) >= 0.25 * size:
            out[side] = ("right" if tot > 0 else "left", round(min(1.0, abs(tot) / size * min(1.0, size / 4.0)), 2))
    return out
