"""What each hit is, read from the hitter's pose and the ball's flight (rule based, explainable):

  * serve: the first hit of a rally, from behind a baseline (events.py); return: the hit after it;
  * forehand / backhand: the side of the body the ball is met on, against the hitter's racket hand. The player at
    end A has their back to the camera (their right is the picture's right), the one at end B faces it. A ball
    met with both wrists together on the non-racket side is a two-handed backhand;
  * volley: met before it bounced (the previous flight had not reached the ground yet), usually near the net;
    smash: met overhead (contact above 2.3 m, wrist above the head) and not a serve;
  * lob: the flight climbs above 4.5 m; drop shot: slow and bouncing within 4 m of the net.

Also, for every shot with a flight: its direction (cross-court, middle, down the line, from where it was hit to
where it bounced), its depth (zone of the bounce: short, middle, deep, from the net) and its speed.
"""

from __future__ import annotations

import numpy as np

from .court import LENGTH, NET_Y, SERVICE_FROM_NET, WIDTH

NOSE, L_SHO, R_SHO, L_WR, R_WR, L_HIP, R_HIP = 0, 5, 6, 9, 10, 11, 12
KINDS = ("serve", "return", "forehand", "backhand", "volley", "smash", "lob", "drop")
OVERHEAD_Z = 2.3
LOB_APEX = 4.5
DROP_NET_M = 4.0
DROP_KMH = 60.0


def _side_of_body(kpts: np.ndarray, ball_x: float, end: int) -> str | None:
    """'right' or 'left' of the player's own body, from the picture: the ball against the middle of the hips and
    shoulders (end A: back to the camera, end B: facing it)."""
    if kpts is None or not np.isfinite(kpts).all():
        return None
    pts = [k for k in (L_SHO, R_SHO, L_HIP, R_HIP) if kpts[k, 2] > 0.3]
    if len(pts) < 2:
        return None
    cx = float(np.mean([kpts[k, 0] for k in pts]))
    width = max(abs(kpts[L_SHO, 0] - kpts[R_SHO, 0]), 6.0)
    d = ball_x - cx
    if abs(d) < 0.25 * width:
        return None
    right_in_picture = d > 0
    return ("right" if right_in_picture else "left") if end == 0 else ("left" if right_in_picture else "right")


def _two_handed(kpts: np.ndarray) -> bool:
    if kpts is None or kpts[L_WR, 2] < 0.3 or kpts[R_WR, 2] < 0.3:
        return False
    sh = max(abs(kpts[L_SHO, 0] - kpts[R_SHO, 0]), 6.0)
    return float(np.hypot(*(kpts[L_WR, :2] - kpts[R_WR, :2]))) < 0.45 * sh


def _overhead(kpts: np.ndarray) -> bool:
    if kpts is None or kpts[NOSE, 2] < 0.3:
        return False
    return any(kpts[w, 2] > 0.3 and kpts[w, 1] < kpts[NOSE, 1] for w in (L_WR, R_WR))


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


def classify(rally, players, hands: dict[int, str]) -> None:
    """Names every hit of a rally (sets hit.kind and hit.detail). `hands`: racket hand per player slot."""
    prev = None
    for i, h in enumerate(rally.hits):
        fl = h.flight
        kp = players.kpts[h.slot, h.f] if h.slot < players.kpts.shape[0] else None
        kp = None if kp is None or not np.isfinite(kp[:, :2]).all() else kp
        detail: dict = {}
        hand = hands.get(h.slot, "right")
        side = _side_of_body(kp, float(h.img[0]), h.end) if kp is not None else None
        stroke = None
        if side is not None:
            stroke = "forehand" if side == hand else "backhand"
            if stroke == "backhand" and _two_handed(kp):
                detail["two_handed"] = True
        bounced_before = True
        if prev is not None and prev.flight is not None and prev.flight.ok:
            bf = prev.flight.bounce_f
            bounced_before = bool(bf >= 0 and bf < h.f - 0.5)
        contact_z = float(fl.p0[2]) if fl is not None and fl.ok else None
        if h.serve:
            kind = "serve"
        elif i == 1 and rally.hits[0].serve:
            kind = "return"
        elif (contact_z is not None and contact_z > OVERHEAD_Z) or (
            kp is not None and _overhead(kp) and not bounced_before
        ):
            kind = "smash"
        elif not bounced_before:
            kind = "volley"
        else:
            kind = stroke or "forehand"
        if fl is not None and fl.ok and kind not in ("serve", "smash"):
            if fl.apex > LOB_APEX:
                kind = "lob"
            elif fl.bounce is not None and fl.speed_kmh < DROP_KMH:
                from_net = abs(fl.bounce[1] - NET_Y)
                if from_net < DROP_NET_M and abs(h.pos[1] - NET_Y) > SERVICE_FROM_NET:
                    kind = "drop"
        if stroke and kind in ("return", "volley", "lob", "drop"):
            detail["stroke"] = stroke
        if fl is not None and fl.ok:
            detail["speed_kmh"] = round(fl.speed_kmh, 1)
            if fl.bounce is not None:
                detail["direction"] = direction(h.pos, fl.bounce, h.end)
                detail["depth"] = depth(fl.bounce, h.end)
            if contact_z is not None:
                detail["contact_z"] = round(contact_z, 2)
            if fl.net_clearance is not None:
                detail["net_clearance"] = round(fl.net_clearance, 2)
        h.kind = kind
        h.detail = detail
        prev = h


def racket_hands(rallies, players, side_of=None) -> dict[int, str]:
    """Each player's racket hand, from their serves: the wrist above the head at the serve's contact. `side_of(rally,
    slot)` says who stood in a slot during a rally (the players change ends); by default the slot itself."""
    side_of = side_of or (lambda r, slot: slot)
    votes: dict[int, list[str]] = {}
    for r in rallies:
        for h in r.hits:
            if not h.serve:
                continue
            kp = players.kpts[h.slot, h.f]
            if not np.isfinite(kp[:, :2]).all():
                continue
            up = [(w, kp[w, 1]) for w in (L_WR, R_WR) if kp[w, 2] > 0.3]
            if len(up) < 2:
                continue
            high = min(up, key=lambda t: t[1])[0]
            # the picture's left wrist keypoint is the player's left wrist whatever way they face
            votes.setdefault(side_of(r, h.slot), []).append("left" if high == L_WR else "right")
    out = {}
    for slot, vs in votes.items():
        if len(vs) >= 3 and vs.count("left") > 0.7 * len(vs):
            out[slot] = "left"
        else:
            out[slot] = "right"
    return out
