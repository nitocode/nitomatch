"""The ball in the picture: candidates from WASB's heat maps (nitobad/wasb_net.py), then one track through them.

Detection: frames go in by threes, cut to the part of the picture where the ball can be (the court and the air
above it, `Window`) and scaled to the network's 288 x 512; each heat map's blobs above a threshold are candidates
(x, y in video pixels, score = the blob's peak). A video above 40 frames a second is read every other frame for the
detection (the weights were trained at 30): the frames between get the track's interpolation.

Tracking (`link`): one candidate or none per frame, by dynamic programming over the candidates: the cost of a
path rewards the scores of the candidates it keeps and charges for what the ball cannot do (jump across the
picture, turn at random): a ball in flight moves smoothly, its speed changes only at a bounce or a hit, and then
by a lot. Short gaps are filled by interpolation, longer ones stay empty.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IN_W, IN_H = 512, 288
THRESHOLD = 0.5  # WASB's own detection threshold on the heat map (its postprocessor's score_threshold)
LOW = 0.3  # candidates kept for the tracker down to this peak: a faint ball on a smooth path is still the ball


@dataclass
class Window:
    """The part of the picture fed to the network, in video pixels (x0, y0, x1, y1), at the network's aspect."""

    x0: int
    y0: int
    x1: int
    y1: int

    @classmethod
    def full(cls, width: int, height: int) -> Window:
        return cls(0, 0, width, height)

    @classmethod
    def around(cls, box, width: int, height: int, aspect: float = IN_W / IN_H) -> Window:
        """The smallest window of the network's aspect holding `box` (x0, y0, x1, y1), inside the picture."""
        x0, y0, x1, y1 = (float(v) for v in box)
        w, h = x1 - x0, y1 - y0
        if w / max(h, 1) < aspect:
            w = h * aspect
        else:
            h = w / aspect
        w, h = min(w, width), min(h, height)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x0 = int(round(min(max(cx - w / 2, 0), width - w)))
        y0 = int(round(min(max(cy - h / 2, 0), height - h)))
        return cls(x0, y0, int(round(x0 + w)), int(round(y0 + h)))

    def to_json(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


class BallDetector:
    """WASB's tennis network on the graphics card (or the processor)."""

    def __init__(self, weights: Path, device: str | None = None, half: bool | None = None):
        import torch

        from nitobad.device import current

        from nitobad.wasb_net import build

        chosen = current()
        self.device = device or chosen.spec
        self.half = (chosen.half if half is None else half) and self.device.startswith("cuda")
        net = build()
        state = torch.load(weights, map_location="cpu", weights_only=False)
        net.load_state_dict(state.get("model_state_dict", state))
        net.eval().to(self.device)
        self.net = net.half() if self.half else net
        self.torch = torch

    def _prep(self, frame: np.ndarray, win: Window) -> np.ndarray:
        crop = frame[win.y0 : win.y1, win.x0 : win.x1]
        rgb = cv2.cvtColor(cv2.resize(crop, (IN_W, IN_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)

    def heatmaps(self, triplets: list[list[np.ndarray]], win: Window) -> np.ndarray:
        """(n, 3, 288, 512) probabilities for n triplets of frames."""
        torch = self.torch
        # Write one frame at a time: do not keep a second copy of the
        # whole float batch next to the full-resolution photos.
        x = np.empty((len(triplets), 9, IN_H, IN_W), dtype=np.float32)
        for i, frames in enumerate(triplets):
            if len(frames) != 3:
                raise ValueError("WASB needs three frames per sample")
            for j, frame in enumerate(frames):
                x[i, 3 * j : 3 * j + 3] = self._prep(frame, win)
        with torch.no_grad():
            t = torch.from_numpy(x).to(self.device)
            if self.half:
                t = t.half()
            out = self.net(t)[0].float().sigmoid()
        return out.cpu().numpy()


def blobs(hm: np.ndarray, win: Window, low: float = LOW) -> np.ndarray:
    """Candidates of one heat map: (k, 3) x, y (video pixels), peak; best first."""
    m = (hm > low).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    out = []
    sx, sy = (win.x1 - win.x0) / IN_W, (win.y1 - win.y0) / IN_H
    for k in range(1, n):
        x, y, w, h = stats[k, :4]
        sub = hm[y : y + h, x : x + w] * (lab[y : y + h, x : x + w] == k)
        tot = float(sub.sum())
        if tot <= 0:
            continue
        ys, xs = np.mgrid[y : y + h, x : x + w]
        cx, cy = float((xs * sub).sum() / tot), float((ys * sub).sum() / tot)
        out.append((win.x0 + (cx + 0.5) * sx, win.y0 + (cy + 0.5) * sy, float(sub.max())))
    out.sort(key=lambda c: -c[2])
    return np.array(out, np.float32).reshape(-1, 3)


def detect(
    frames,
    n_frames: int,
    fps: float,
    detector: BallDetector,
    win: Window,
    batch: int = 8,
    progress=None,
    checkpoint=None,
) -> list[np.ndarray]:
    """Candidates of every frame of an iterator of frames. Above 40 fps every other frame is read."""
    step = 2 if fps > 40 else 1
    out: list[np.ndarray] = [np.zeros((0, 3), np.float32) for _ in range(n_frames)]
    triplet: list[np.ndarray] = []
    idx: list[int] = []
    pending: list[tuple[list[np.ndarray], list[int]]] = []
    t0 = time.time()

    def flush():
        if not pending:
            return
        hms = detector.heatmaps([p[0] for p in pending], win)
        for (_, ids), hm in zip(pending, hms):
            for k, f in enumerate(ids):
                if f >= 0:
                    out[f] = blobs(hm[k], win)
        pending.clear()

    for f, frame in enumerate(frames):
        if f >= n_frames:
            break
        if f % step:
            continue
        triplet.append(frame)
        idx.append(f)
        if len(triplet) == 3:
            pending.append((triplet, idx))
            triplet, idx = [], []
            if len(pending) == batch:
                if checkpoint:
                    checkpoint()
                flush()
                if progress:
                    progress(f / max(1, n_frames))
    if triplet:  # the last frames: padded with copies of the last one
        while len(triplet) < 3:
            triplet.append(triplet[-1])
            idx.append(-1)
        pending.append((triplet, idx))
    flush()
    print(f"[tennis] ball candidates: {n_frames} frames in {time.time() - t0:.1f}s")
    return out


# ------------------------------------------------------------------ one track through the candidates
@dataclass
class Track:
    """The ball, frame by frame: xy (n, 2) video pixels (NaN where unknown), seen (n,) bool (a candidate was
    kept there; False = interpolated or unknown), score (n,) the candidate's peak (0 where not seen)."""

    xy: np.ndarray
    seen: np.ndarray
    score: np.ndarray

    def to_arrays(self) -> dict:
        return {"ball_xy": self.xy.astype(np.float32), "ball_seen": self.seen, "ball_score": self.score}


def link(
    cands: list[np.ndarray],
    fps: float,
    diag: float,
    max_gap_s: float = 0.25,
    jump_frac: float = 0.06,
    miss_cost: float = 0.9,
    edge_cost: float = 1.5,
    min_piece: int = 3,
    row_reach: np.ndarray | None = None,
) -> Track:
    """The best path through the candidates. `diag`: the picture's diagonal in pixels (motion is judged in parts
    of it). Each frame either keeps one of its candidates or none (`miss_cost`); a path of kept candidates (a
    piece) costs `edge_cost` to start and to end, so that a lone blob is not taken for the ball. Between two kept
    candidates the cost grows with the distance travelled against what a ball can cover in that time and with the
    change of velocity against the step before (a bounce or a hit turns it once; a zig-zag would every frame).

    Exact dynamic programming over (frame: no ball | candidate k), the velocity carried by each state's best
    predecessor (first order: a beam of one for the turn cost).

    `row_reach` (pixels a fast ball covers in one frame, per picture row): near the camera a ball crosses the
    picture several times faster than at the far end; without it the fixed `jump_frac` applies."""
    n = len(cands)
    max_gap = max(1, int(round(max_gap_s * fps)))
    reach = jump_frac * diag * (30.0 / fps)  # pixels a fast ball may cover in one frame
    INF = float("inf")
    none_cost = np.zeros(n + 1)  # none_cost[f + 1]: best cost with no ball at frame f
    none_back = np.full(n + 1, -2, int)  # -1: from "no ball" at f - 1, k >= 0: a piece ended on candidate k at f - 1
    c_cost: list[np.ndarray] = []
    c_back: list[list[tuple[int, int]]] = []  # (g, j): previous kept candidate, or (-1, -1): the piece starts here
    c_vel: list[list[np.ndarray | None]] = []
    for f in range(n):
        c = cands[f]
        k_n = len(c)
        cost = np.full(k_n, INF)
        back = [(-1, -1)] * k_n
        vel: list[np.ndarray | None] = [None] * k_n
        for k in range(k_n):
            p, sc = c[k, :2], float(c[k, 2])
            unary = -2.0 * sc
            best, bb, bv = none_cost[f] + edge_cost, (-1, -1), None
            for g in range(f - 1, max(-1, f - 1 - max_gap), -1):
                cg = cands[g]
                for j in range(len(cg)):
                    if not np.isfinite(c_cost[g][j]):
                        continue
                    dt = f - g
                    d = p - cg[j, :2]
                    dist = float(np.hypot(d[0], d[1]))
                    rch = reach
                    if row_reach is not None:
                        rows = len(row_reach) - 1
                        rch = 0.5 * (
                            row_reach[int(np.clip(p[1], 0, rows))] + row_reach[int(np.clip(cg[j, 1], 0, rows))]
                        )
                    if dist > rch * dt * 1.5 + 4:
                        continue
                    v = d / dt
                    turn = 0.0
                    vj = c_vel[g][j]
                    if vj is not None:
                        turn = 0.6 * min(1.0, float(np.hypot(*(v - vj))) / (0.8 * rch))
                    tot = c_cost[g][j] + miss_cost * (dt - 1) + 0.4 * dist / (rch * dt + 1e-6) + turn
                    if tot < best:
                        best, bb, bv = tot, (g, j), v
            cost[k] = best + unary
            back[k] = bb
            vel[k] = bv
        c_cost.append(cost)
        c_back.append(back)
        c_vel.append(vel)
        # no ball at f: from no ball at f - 1, or a piece ending at f - 1
        best, bb = none_cost[f], -1
        if f > 0:
            for j in range(len(cands[f - 1])):
                if c_cost[f - 1][j] + edge_cost < best:
                    best, bb = c_cost[f - 1][j] + edge_cost, j
        none_cost[f + 1] = best + miss_cost
        none_back[f + 1] = bb
    # the end: no ball after the last frame, or a piece ending on it
    kept = np.full(n, -1)
    state = ("none", n)
    end_best = none_cost[n]
    if n:
        for j in range(len(cands[n - 1])):
            if c_cost[n - 1][j] + edge_cost < end_best:
                end_best, state = c_cost[n - 1][j] + edge_cost, ("cand", n - 1, j)
    while True:
        if state[0] == "none":
            f1 = state[1]  # "no ball" at frame f1 - 1
            if f1 <= 0:
                break
            bb = none_back[f1]
            state = ("none", f1 - 1) if bb < 0 else ("cand", f1 - 2, bb)
        else:
            _, f, k = state
            kept[f] = k
            g, j = c_back[f][k]
            if g < 0:
                state = ("none", f)  # the piece started at f: no ball at f - 1
            else:
                for h in range(g + 1, f):
                    kept[h] = -2  # a gap inside a piece
                state = ("cand", g, j)
    # pieces shorter than min_piece kept candidates are dropped
    xy = np.full((n, 2), np.nan)
    seen = np.zeros(n, bool)
    score = np.zeros(n, np.float32)
    f = 0
    while f < n:
        if kept[f] < 0:
            f += 1
            continue
        g = f
        while g + 1 < n and kept[g + 1] != -1:
            g += 1
        members = [h for h in range(f, g + 1) if kept[h] >= 0]
        if len(members) >= min_piece:
            for h in members:
                xy[h] = cands[h][kept[h], :2]
                score[h] = cands[h][kept[h], 2]
                seen[h] = True
            for a, b in zip(members, members[1:]):
                if b - a > 1:
                    t = (np.arange(a + 1, b) - a) / (b - a)
                    xy[a + 1 : b] = xy[a] + (xy[b] - xy[a]) * t[:, None]
        f = g + 1
    return Track(xy=xy, seen=seen, score=score)


# ------------------------------------------------------------------ several tracks, and the pieces of ours
def drop_static(cands: list[np.ndarray], fps: float, window_s: float = 4.0, share: float = 0.25, radius: float = 4.0):
    """Candidates that stay on one spot (within `radius` px) in more than `share` of the frames of a `window_s`
    window: a ball lying on the court, a ball-shaped sculpture, a light. A ball in play never stays put."""
    win = max(3, int(round(window_s * fps)))
    rows = [np.c_[np.full(len(c), f), c[:, :2]] for f, c in enumerate(cands) if len(c)]
    if not rows:
        return cands
    allp = np.concatenate(rows)
    starts = np.searchsorted(allp[:, 0], np.arange(len(cands)) - win // 2)
    ends = np.searchsorted(allp[:, 0], np.arange(len(cands)) + win // 2, side="right")
    out = []
    for f, c in enumerate(cands):
        if not len(c):
            out.append(c)
            continue
        sel = allp[starts[f] : ends[f]]
        keep = np.ones(len(c), bool)
        for k, row in enumerate(c):
            near = np.hypot(sel[:, 1] - row[0], sel[:, 2] - row[1]) < radius
            if near.sum() >= share * win:
                keep[k] = len(np.unique(sel[near, 0])) < share * win
        out.append(c[keep])
    return out


def drop_haunted(cands: list[np.ndarray], fps: float, radius: float):
    """Candidates around a spot where one is found again and again over 20 s, a few pixels off each time: a leaf, a
    crack or a mark of the court. A rally brings the ball back to a spot, but only passing by."""
    return drop_static(cands, fps, window_s=20.0, share=0.1, radius=radius)


MAX_BALL_MPS = 50.0  # a hard shot's speed through the picture's plane (a serve's 50 m/s slows down quickly)


def row_reach(court, height: int, fps: float) -> np.ndarray:
    """Pixels a fast ball covers in one frame, per picture row: MAX_BALL_MPS at the ground's scale under the row's
    middle (the far court's scale above the horizon), never less than at the far baseline."""
    from .court import LENGTH, WIDTH

    far = court.scale_at((WIDTH / 2, LENGTH))
    xs = court.image_corners[:, 0]
    cx = float((xs.min() + xs.max()) / 2)
    out = np.full(height + 1, far)
    H = court.H_img_to_court
    for y in range(height + 1):
        q = H @ np.array([cx, y, 1.0])
        if q[2] <= 1e-9:
            continue
        pt = q[:2] / q[2]
        if not (-30 < pt[1] < LENGTH + 30):
            continue
        out[y] = max(far, court.scale_at(pt))
    return out * MAX_BALL_MPS / fps


def several(cands: list[np.ndarray], fps: float, diag: float, rounds: int = 3, reach_rows=None) -> list[Track]:
    """The best track, then the best through what it left, and so on: several balls may fly at once (the next
    court's, a ball thrown back to the server)."""
    left = [np.asarray(c) for c in cands]
    out = []
    for _ in range(rounds):
        tr = link(left, fps, diag, row_reach=reach_rows)
        if not tr.seen.any():
            break
        out.append(tr)
        for f in np.flatnonzero(tr.seen):
            c = left[f]
            if len(c):
                left[f] = c[np.hypot(c[:, 0] - tr.xy[f, 0], c[:, 1] - tr.xy[f, 1]) > 2.0]
    return out


@dataclass
class Piece:
    """A stretch of one track without a long gap: samples f0..f1 (included)."""

    track: int
    f0: int
    f1: int
    score: float = 0.0


def _leaps(tr: Track, fs: np.ndarray, floor: float) -> np.ndarray:
    """Between consecutive seen samples `fs`: whether the track leaps to another ball. A hit ball flies off fast and
    stays fast; one that covers a step far longer than those before and after it is not the same ball."""
    if len(fs) < 3:
        return np.zeros(max(0, len(fs) - 1), bool)
    dt = np.diff(fs)
    v = np.linalg.norm(np.diff(tr.xy[fs], axis=0), axis=1) / dt
    out = np.zeros(len(v), bool)
    for i in range(len(v)):
        near = np.r_[v[max(0, i - 2) : i], v[i + 1 : i + 3]]
        out[i] = v[i] * dt[i] > floor and v[i] > 3.0 * near.max()
    return out


def pieces(tr: Track, index: int, max_gap: int, leap: float = 60.0) -> list[Piece]:
    """The stretches of a track without a long gap nor a leap (`leap`: pixels under which a step never is one)."""
    seen = np.flatnonzero(tr.seen)
    out = []
    if not len(seen):
        return out
    leaps = _leaps(tr, seen, leap)
    a = prev = int(seen[0])
    for i, f in enumerate(seen[1:]):
        f = int(f)
        if f - prev > max_gap or leaps[i]:
            out.append(Piece(index, a, prev))
            a = f
        prev = f
    out.append(Piece(index, a, prev))
    return out


def choose_pieces(ps: list[Piece]) -> list[Piece]:
    """The pieces that do not overlap in time with the highest total score (weighted interval scheduling)."""
    ps = sorted([p for p in ps if p.score > 0], key=lambda p: p.f1)
    if not ps:
        return []
    ends = np.array([p.f1 for p in ps])
    best = np.zeros(len(ps) + 1)
    take = np.zeros(len(ps), bool)
    prev = np.searchsorted(ends, [p.f0 for p in ps], side="left")  # pieces ending before p starts: [0, prev)
    for j, p in enumerate(ps):
        with_p = p.score + best[prev[j]]
        if with_p > best[j]:
            best[j + 1] = with_p
            take[j] = True
        else:
            best[j + 1] = best[j]
    out = []
    j = len(ps) - 1
    while j >= 0:
        if take[j] and best[j + 1] == ps[j].score + best[prev[j]]:
            out.append(ps[j])
            j = int(prev[j]) - 1
        else:
            j -= 1
    return out[::-1]


def assemble(tracks: list[Track], chosen: list[Piece], n: int) -> Track:
    xy = np.full((n, 2), np.nan)
    seen = np.zeros(n, bool)
    score = np.zeros(n, np.float32)
    for p in chosen:
        tr = tracks[p.track]
        sl = slice(p.f0, p.f1 + 1)
        xy[sl] = tr.xy[sl]
        seen[sl] = tr.seen[sl]
        score[sl] = tr.score[sl]
    return Track(xy=xy, seen=seen, score=score)
