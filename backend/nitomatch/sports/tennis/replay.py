"""3D replay of a point: the players' bodies and the ball in court metres (z up), picture by picture.

- players: their postures were read in the picture (tracks.npz); nitobad.replay.body_3d puts them in space, as for
  badminton: true as seen from the camera, with a likely depth.
- ball: the fitted flights (gravity, drag, spin) of match.json up to their bounce, where they are reliable. From the
  bounce to the next racket, and where no flight was reliable, an arc that gravity allows between the two places in the
  time measured: likely, not measured. Each picture says which it is. Nothing is drawn where a shot is missing.
- made up: the toss before a serve, the arm of a serve or a smash where the picture was too blurred to read it (the
  contact is known, the arm is stretched to it), and what the ball does after the last bounce.

Everything comes from match.json and tracks.npz: a match analysed before this replay existed has one too, and so does
an imported bundle, without its video.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nitobad.replay import (
    SRC_FIT,
    SRC_INTERP,
    SRC_NONE,
    SRC_ROUGH,
    _fill,
    _flat,
    _r,
    body_3d,
)

from .camera import Camera
from .court import BALL_DIAMETER, LENGTH, NET_CENTRE_H, NET_POST_H, NET_Y, WIDTH, Court

COLORS = ("#4fd8ff", "#b48cff")
G = 9.81
R = BALL_DIAMETER / 2
BEFORE_S, AFTER_S = 1.5, 1.3  # shown before the first contact and after the end of the point
LONGEST_S = 120.0  # of a point, at once
FAR_S = 2.8  # two contacts further apart than this: a shot between them was missed
HIDDEN_S = 1.0  # a player not seen for longer is not drawn
TOSS_S = 0.85  # from the hand to the racket
REACH_S = (0.2, 0.15)  # about an overhead contact, the arm goes up and comes down
ARM = (0.29, 0.26)  # shoulder to elbow, elbow to wrist (m)
RAISED = 0.3  # a wrist that far above the nose is an arm seen raised
SERVE_H = 2.7  # a serve is struck about there when its flight does not say
SHOULDER = {"left": 5, "right": 6}
WRIST = {"left": 9, "right": 10}
ELBOW = {"left": 7, "right": 8}
OTHER = {"left": "right", "right": "left"}


def camera_of(match: dict) -> Camera:
    video = match["video"]
    court = Court(np.asarray(match["court"]["corners"], dtype=np.float64))
    return Camera.from_focal(court, int(video["width"]), int(video["height"]), float(match["camera"]["f"]))


# ------------------------------------------------------------------ the ball
def arc(p, q, t: np.ndarray, T: float) -> np.ndarray:
    """The places at times `t` (0..T) of a ball that gravity alone takes from p to q in T seconds."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    u = (t / T)[:, None]
    out = p * (1 - u) + q * u
    out[:, 2] += 0.5 * G * t * (T - t)
    return out


class Ball:
    """The ball at each picture of the moment, filled shot after shot."""

    def __init__(self, times: np.ndarray):
        self.t = times
        self.at = np.full((len(times), 3), np.nan)
        self.src = np.zeros(len(times), np.int8)

    def put(self, t0: float, t1: float, places, src: int) -> None:
        """`places`: a function of the times since t0."""
        on = np.flatnonzero((self.t >= t0 - 1e-6) & (self.t < t1 - 1e-6))
        if len(on):
            self.at[on] = places(self.t[on] - t0)
            self.at[on, 2] = np.maximum(self.at[on, 2], R)
            self.src[on] = src

    def arc(self, p, t0: float, q, t1: float, src: int = SRC_ROUGH) -> None:
        if t1 - t0 > 1e-3:
            self.put(t0, t1, lambda t: arc(p, q, t, t1 - t0), src)


def _path(hit: dict):
    """The fitted flight of a shot: its times since the contact, its places (its first bounce the last); None when it
    was not reliable."""
    fl = hit.get("flight") or {}
    if not (fl.get("ok") and fl.get("path") and fl.get("path_dt")):
        return None
    p = np.asarray(fl["path"], float)
    t = np.arange(len(p)) * float(fl["path_dt"])
    if fl.get("bounce") and fl.get("bounce_t"):
        tb = float(fl["bounce_t"]) - float(hit["t"])
        before = t < tb - 1e-3
        t, p = np.append(t[before], tb), np.vstack([p[before], [*fl["bounce"], R]])
    return (t, p) if len(p) >= 2 and t[-1] > 0 else None


def _along(t: np.ndarray, p: np.ndarray):
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator(t, p, axis=0, extrapolate=True)


def _rebound(ball: Ball, t: np.ndarray, p: np.ndarray, t0: float, until: float) -> None:
    """After the last bounce: the ball goes on, slower, and bounces again (made up)."""
    dt = max(t[-1] - t[-2], 1e-3)
    v = (p[-1] - p[-2]) / dt
    at, when = p[-1].copy(), t0
    flat, rise = v[:2] * 0.68, min(abs(v[2]) * 0.72, 7.0)
    for _ in range(3):
        T = 2 * rise / G
        if T < 0.1 or when >= until:
            return
        to = np.array([*(at[:2] + flat * T), R])
        a, w = at.copy(), when
        ball.put(w, min(w + T, until), lambda s, a=a, to=to, T=T: arc(a, to, s, T), SRC_INTERP)
        at, when, flat, rise = to, when + T, flat * 0.75, rise * 0.7


def _netted(ball: Ball, t: np.ndarray, p: np.ndarray, t0: float, until: float) -> None:
    """A shot the net stopped: along its flight to the net, then down to its foot."""
    way = np.sign(p[-1, 1] - p[0, 1]) or 1.0
    stop = NET_Y - way * 0.08
    fine = np.linspace(0, t[-1], 200)
    places = _along(t, p)(fine)
    past = np.flatnonzero((places[:, 1] - stop) * way >= 0)
    if not len(past):
        ball.put(t0, t0 + t[-1], _along(t, p), SRC_FIT)
        return
    k = past[0]
    hit = places[k].copy()
    hit[2] = min(max(hit[2], R), NET_CENTRE_H)
    ball.put(t0, t0 + fine[k], _along(t, p), SRC_FIT)
    fall = float(np.sqrt(2 * max(hit[2] - R, 0.02) / G))
    foot = hit + [0, -way * 0.35, 0]
    foot[2] = R
    when = t0 + fine[k]

    def drop(s):
        u = np.minimum(s / fall, 1.0)[:, None]
        out = hit * (1 - u) + foot * u
        out[:, 2] = np.maximum(hit[2] - 0.5 * G * s**2, R)
        return out

    ball.put(when, until, drop, SRC_INTERP)


def _contact(hit: dict, body) -> np.ndarray:
    """Where the ball was struck: the start of its flight, else the racket's head beside the measured hand."""
    path = _path(hit)
    if path is not None:
        return path[1][0]
    hand = body.racket(hit["t"]) if body is not None else None
    if hand is not None and hit.get("serve"):
        hand[2] = max(hand[2], SERVE_H)
    if hand is not None:
        return hand
    return np.array([*hit["pos"], 2.7 if hit.get("serve") else 1.0])


def follow_ball(ball: Ball, rally: dict, bodies: dict, end: float) -> None:
    """The ball over one rally. `bodies`: by slot, what is known of each player; `end`: the moment's last second."""
    hits = rally["hits"]
    if not hits:
        return
    spots = [_contact(h, bodies.get(h["slot"])) for h in hits]
    first = hits[0]
    if first.get("serve"):
        _toss(ball, first, spots[0], bodies.get(first["slot"]))
    for i, h in enumerate(hits):
        t0, path = float(h["t"]), _path(h)
        if i + 1 == len(hits):
            if path is None:
                return
            if rally.get("outcome") == "net":
                _netted(ball, *path, t0, end)
                return
            ball.put(t0, t0 + path[0][-1], _along(*path), SRC_FIT)
            if (h.get("flight") or {}).get("bounce"):
                _rebound(ball, *path, t0 + path[0][-1], end)
            return
        t1, to = float(hits[i + 1]["t"]), spots[i + 1]
        if t1 <= t0:
            continue
        if path is not None:
            t, p = path
            stop = min(t0 + t[-1], t1)
            ball.put(t0, stop, _along(t, p), SRC_FIT)
            if t1 - stop <= FAR_S and stop < t1:
                ball.arc(p[-1], stop, to, t1)
        elif h["end"] == hits[i + 1]["end"] or t1 - t0 > FAR_S:
            continue  # a shot between the two was missed: where the ball went is not known
        elif t1 - t0 < 0.55 or hits[i + 1]["kind"] in ("volley", "smash"):
            ball.arc(spots[i], t0, to, t1)
        else:
            # it bounced on the way, a few steps ahead of the player who took it
            way = to[:2] - spots[i][:2]
            u = float(np.clip(1 - 3.5 / max(np.linalg.norm(way), 1e-6), 0.55, 0.9))
            spot = np.array([*(spots[i][:2] + way * u), R])
            when = t0 + (t1 - t0) * u * 0.94
            ball.arc(spots[i], t0, spot, when)
            ball.arc(spot, when, to, t1)


def _toss(ball: Ball, hit: dict, spot: np.ndarray, body) -> None:
    """Before a serve the ball is in the free hand, then tossed up to where it was struck (made up)."""
    t0 = float(hit["t"])
    if body is None:
        return
    let_go = t0 - TOSS_S
    hand = body.free(let_go)
    if hand is None:
        return
    held = np.flatnonzero((ball.t >= let_go - 1.2) & (ball.t < let_go))
    for k in held:
        at = body.free(ball.t[k])
        if at is not None:
            ball.at[k], ball.src[k] = at, SRC_INTERP
    ball.arc(hand, let_go, spot, t0, SRC_INTERP)


# ------------------------------------------------------------------ the players
def _mix(measured: float, usual: float, u: float) -> float:
    return measured + max(usual - measured, 0) * u


def _toward(old: np.ndarray, way: np.ndarray, u: float) -> np.ndarray:
    """The direction of `old`, turned towards `way` as far as `u` (0..1)."""
    new = old / max(np.linalg.norm(old), 1e-6) * (1 - u) + way * u
    return new / max(np.linalg.norm(new), 1e-6)


class Body:
    """A player over the moment: 17 joints in court metres per picture, None where they were not seen for long."""

    def __init__(self, cam: Camera, z, slot: int, hand: str, picks: np.ndarray, sps: float):
        self.hand, self.sps, self.first = hand, sps, picks[0]
        self.end = int(z["side"][slot])
        n = z["pos"].shape[1]
        pad = int(round(sps))
        lo, hi = max(0, int(picks[0]) - pad), min(n, int(picks[-1]) + pad + 1)
        pos = z["pos"][slot, lo:hi].astype(np.float64)
        known = np.isfinite(pos).all(axis=1)
        self.pos = np.full((hi - lo, 2), np.nan)
        self.joints = np.full((hi - lo, 17, 3), np.nan)
        self.seen = np.zeros(hi - lo, bool)
        self.lo = lo
        if known.sum() >= 2:
            pos = _fill(pos)
            kpts = z["kpts"][slot, lo:hi].astype(np.float64)
            kpts[..., 2] = np.nan_to_num(kpts[..., 2])
            self.joints, self.seen = body_3d(cam, np.nan_to_num(kpts), pos, self.end, sps)
            near = np.flatnonzero(self.seen)
            if len(near):
                every = np.arange(hi - lo)
                k = np.clip(np.searchsorted(near, every), 1, max(len(near) - 1, 1))
                gap = np.minimum(np.abs(every - near[np.minimum(k, len(near) - 1)]), np.abs(every - near[k - 1]))
                self.joints[gap > HIDDEN_S * sps] = np.nan
            self.pos = np.where(np.isfinite(self.joints[:, :1, 0]), pos, np.nan)

    def _at(self, t: float) -> np.ndarray | None:
        k = int(round(t * self.sps)) - self.lo
        j = self.joints[k] if 0 <= k < len(self.joints) else None
        return j if j is not None and np.isfinite(j).all() else None

    def racket(self, t: float) -> np.ndarray | None:
        """The middle of the strings: on from the forearm that holds the racket."""
        j = self._at(t)
        if j is None:
            return None
        w = j[WRIST[self.hand]]
        way = w - j[ELBOW[self.hand]]
        out = w + way / max(np.linalg.norm(way), 1e-6) * 0.5
        out[2] = max(out[2], 0.15)
        return out

    def stretch(self, t: float, ball: np.ndarray) -> None:
        """The arm of an overhead shot up to the ball, as far as it was not seen raised: far from the camera the blur
        of the stroke hides it, and what is filled in from before and after is an arm that never went up."""
        s, e, w = (x[self.hand] for x in (SHOULDER, ELBOW, WRIST))
        at = self._at(t)
        if at is None:
            return
        need = float(np.clip(1 - (at[w, 2] - at[0, 2]) / RAISED, 0, 1))
        lo, hi = (int(round((t + d) * self.sps)) - self.lo for d in (-REACH_S[0], REACH_S[1]))
        for k in range(max(lo, 0), min(hi + 1, len(self.joints))):
            j = self.joints[k]
            if not np.isfinite(j).all():
                continue
            d = (k + self.lo) / self.sps - t
            u = 1 - min(abs(d) / REACH_S[int(d > 0)], 1)
            u = need * u * u * (3 - 2 * u)
            # a limb filled in from other pictures may come out shorter than it is
            upper = _mix(np.linalg.norm(j[e] - j[s]), ARM[0], u)
            fore = _mix(np.linalg.norm(j[w] - j[e]), ARM[1], u)
            way = ball - j[s]
            way = way / max(np.linalg.norm(way), 1e-6)
            # directions are blended, so the arm keeps its length
            first, second = _toward(j[e] - j[s], way, u), _toward(j[w] - j[e], way, u)
            j[e] = j[s] + first * upper
            j[w] = j[e] + second * fore

    def free(self, t: float) -> np.ndarray | None:
        """In the palm of the other hand."""
        j = self._at(t)
        if j is None:
            return None
        hand = OTHER[self.hand]
        way = j[WRIST[hand]] - j[ELBOW[hand]]
        return j[WRIST[hand]] + way / max(np.linalg.norm(way), 1e-6) * 0.1 + [0, 0, 0.05]


# ------------------------------------------------------------------ JSON for the viewer
def _sets(score: dict) -> str:
    """The sets played and the games of this one: "6-4 3-2"."""
    return " ".join(f"{a}-{b}" for a, b in [*score.get("history", []), score["games"]])


def build(folder: Path, match: dict, point: int) -> dict:
    """The scene of a point (its number in match.json), as nitobad.replay.build gives one of badminton's."""
    p = match["points"][point]
    sps = float(match["video"]["samples_per_s"])
    cam = camera_of(match)
    with np.load(folder / "tracks.npz") as z:
        tracks = {k: z[k] for k in ("pos", "kpts", "side")}
    n = tracks["pos"].shape[1]
    t0 = max(0.0, p["t0"] - BEFORE_S)
    t1 = min((n - 1) / sps, p["t1"] + AFTER_S, t0 + LONGEST_S)
    step = max(1, int(round(sps / 30)))
    picks = np.arange(int(t0 * sps), int(t1 * sps) + 1, step)
    at_end = {0: p["server"], 1: 1 - p["server"]}
    if p.get("server_end") == 1:
        at_end = {1: p["server"], 0: 1 - p["server"]}
    slots = p.get("slots") or {}
    side_of = {s: int(side) for side, row in slots.items() for s in row}
    hands = match.get("hands") or {}

    bodies, players, seen = {}, [], 0
    for slot in range(len(tracks["side"])):
        end = int(tracks["side"][slot])
        side = side_of.get(slot, at_end[end])
        hand = (hands.get("AB"[side]) or {}).get("hand", "right")
        body = bodies[slot] = Body(cam, tracks, slot, hand, picks, sps)
        for h in (h for r in p["rallies"] for h in r["hits"]):
            if h["slot"] == slot and (h.get("serve") or h["kind"] == "smash"):
                body.stretch(h["t"], _contact(h, body))
        k = picks - body.lo
        seen += int(body.seen[k].sum())
        players.append(
            {
                "pid": slot,
                "name": match["names"][side],
                "side": side,
                "end": end,
                "color": COLORS[side],
                "hand": hand,
                "pos": [_r(v, 2) for v in body.pos[k]],
                "joints": [_flat(j) if np.isfinite(j).all() else None for j in body.joints[k]],
            }
        )

    ball = Ball(picks / sps)
    hits, bounces = [], []
    for i, r in enumerate(p["rallies"]):
        later = p["rallies"][i + 1 :]
        end = min(t1, later[0]["t0"] - TOSS_S - 1.2) if later else t1
        follow_ball(ball, r, bodies, end)
        for j, h in enumerate(r["hits"]):
            fl = h.get("flight") or {}
            last = j + 1 == len(r["hits"])
            hits.append(
                {
                    "t": h["t"],
                    "pid": h["slot"],
                    "side": h["side"],
                    "shot": h["kind"],
                    "stroke": h.get("stroke"),
                    "both": bool(h.get("two_handed")),
                    "speed_kmh": h.get("speed_kmh"),
                    "inferred": False,
                }
            )
            if fl.get("ok") and fl.get("bounce") and (last or fl["bounce_t"] < r["hits"][j + 1]["t"]):
                bounces.append({"t": fl["bounce_t"], "at": fl["bounce"], "last": last, "in": r["outcome"] == "in"})
    ends = bool(bounces) and bounces[-1]["last"] and p["rallies"][-1]["outcome"] in ("in", "out")
    landing = bounces.pop() if ends else None

    centre = cam.center
    straight = np.linalg.det(cam.R) > 0  # the corners were given the other way round: no camera sees that
    src = ball.src
    return {
        "version": 1,
        "sport": "tennis",
        "fps": round(sps / step, 3),
        "t0": round(float(picks[0] / sps), 3),
        "n": int(len(picks)),
        "mode": match["mode"],
        "teams": match["names"],
        "court": {
            "width": WIDTH,
            "length": LENGTH,
            "net_y": NET_Y,
            "net_post_h": NET_POST_H,
            "net_center_h": NET_CENTRE_H,
        },
        "camera": {
            "position": _r(centre, 2),
            "target": _r(centre + cam.R[2] * 10, 2),
            "up": _r(-cam.R[1], 3),
            "fov": round(float(np.degrees(2 * np.arctan(cam.height / 2 / cam.K[1, 1]))), 2),
            "aspect": round(cam.width / cam.height, 4),
        }
        if straight
        else None,
        "players": players,
        "shuttle": [_r(v, 3) for v in ball.at],
        "shuttle_src": [int(v) for v in src],
        "hits": hits,
        "bounces": [{"t": b["t"], "at": b["at"]} for b in bounces],
        "rallies": [
            {
                "index": point,
                "key": str(p["id"]),
                "start_t": p["t0"],
                "end_t": p["t1"],
                "winner_side": p["winner"],
                "reason": p["how"],
                "landing": landing and landing["at"],
                "landing_in": landing and landing["in"],
                "landing_t": landing and landing["t"],
                "score_before": p["score_before"]["labels"],
                "score_after": p["score_after"]["labels"],
                "sets_before": _sets(p["score_before"]),
                "sets_after": _sets(p["score_after"]),
                "headline": None,
            }
        ],
        "quality": {
            "joints_pct": round(100 * seen / max(1, len(picks) * len(players)), 1),
            "shuttle_fit_pct": round(100 * float(np.mean(src == SRC_FIT)), 1),
            "shuttle_est_pct": round(100 * float(np.mean((src != SRC_NONE) & (src != SRC_FIT))), 1),
        },
    }
