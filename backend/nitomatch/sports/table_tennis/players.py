"""The players, frame by frame, from the people detected (detect.py).

Each player stays at their end of the table during a point, so a slot is "the player at end 0" or "at end 1"; the
score tells who stands where. The people of an end are joined from picture to picture into stretches, and the player
is the chain of stretches worth the most over the whole video: seen surely, close to the table and behind its end line,
not sitting still (the umpire, the public, the next table's players). Nothing is followed blindly from a first
picture: match videos are cut between the points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nitobad.detect import Detection

from .table import FLOOR_Z, LENGTH, WIDTH

BEHIND_M = 6.0  # metres behind the end line a player may be driven back to
INSIDE_M = 0.9  # ... and in front of it: beside the table, reaching for a short ball
WIDE_M = 4.2  # metres outside the sidelines
RUN_BODIES_S = 4.0  # body heights a player crosses in a second
LOST_S = 0.35
STILL_BODIES, STILL_S = 0.30, 15.0
JUMP_COST = 6.0
PIECE_S = 0.4
WRISTS = (9, 10)
LOOK_EVERY = 5  # samples: how often an outfit is kept


def on_floor(cam, uv) -> np.ndarray:
    """Where pixels lie on the floor, in table metres (x, y); NaN above the horizon."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    c = cam.center
    d = np.c_[(uv - cam.K[[0, 1], [2, 2]]) / cam.K[[0, 1], [0, 1]], np.ones(len(uv))] @ np.linalg.inv(cam.R).T
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (FLOOR_Z - c[2]) / d[:, 2]
        out = c[:2] + s[:, None] * d[:, :2]
    out[~(s > 0)] = np.nan
    return out


def _behind(y: float, end: int) -> float:
    """Metres behind the end line."""
    return -y if end == 0 else y - LENGTH


def place_worth(d: Detection, end: int) -> float:
    """How likely the place is a player's of that end, 0..1 (0: impossible)."""
    x, y = d.court
    if not np.isfinite(x):
        return 0.0
    b, w = _behind(y, end), max(0.0, -x, x - WIDTH)
    if not (-INSIDE_M <= b <= BEHIND_M and w <= WIDE_M):
        return 0.0
    if b < 0.15 and w > 0.9:  # beside the table and away from it: the umpire's place
        return 0.05
    # most of the play is 0.3 to 2.5 m behind the end line; somebody on the next table's side is far across
    deep = 1.0 if b <= 2.6 else max(0.1, 1.0 - (b - 2.6) / 3.0)
    side = 1.0 if w <= 0.8 else max(0.08, 1.0 - (w - 0.8) / 3.0)
    return d.conf * deep * side


@dataclass
class _Stretch:
    members: list[tuple[int, int]]  # (sample, index in the sample's people)
    score: float = 0.0
    owner: int = -1

    @property
    def f0(self) -> int:
        return self.members[0][0]

    @property
    def f1(self) -> int:
        return self.members[-1][0]


def _centre(d: Detection) -> tuple[float, float, float]:
    x0, y0, x1, y1 = d.bbox
    return (x0 + x1) / 2, (y0 + y1) / 2, max(float(y1 - y0), 8.0)


def _steps(a: Detection, b: Detection) -> float:
    ax, ay, ah = _centre(a)
    bx, by, bh = _centre(b)
    return float(np.hypot(ax - bx, ay - by)) / max(ah, bh)


def _stretches(people: list[list[Detection]], end: int, sps: float) -> list[_Stretch]:
    lost = max(1, int(round(LOST_S * sps)))
    live: list[_Stretch] = []
    out: list[_Stretch] = []
    for f, dets in enumerate(people):
        idx = [i for i, d in enumerate(dets) if place_worth(d, end) > 0]
        out += [s for s in live if f - s.f1 > lost]
        live = [s for s in live if f - s.f1 <= lost]
        pairs = []
        for si, s in enumerate(live):
            g, j = s.members[-1]
            for i in idx:
                d = _steps(people[g][j], dets[i])
                if d <= 0.3 + RUN_BODIES_S * (f - g) / sps:
                    pairs.append((d, si, i))
        pairs.sort()
        used_s, used_d = set(), set()
        for _, si, i in pairs:
            if si not in used_s and i not in used_d:
                used_s.add(si)
                used_d.add(i)
                live[si].members.append((f, i))
        live += [_Stretch([(f, i)]) for i in idx if i not in used_d]
    return out + live


def _weigh(s: _Stretch, people, end: int, sps: float) -> np.ndarray:
    dets = [people[f][i] for f, i in s.members]
    c = np.array([_centre(d) for d in dets])
    f = np.array([m[0] for m in s.members])
    worth = np.array([place_worth(d, end) for d in dets])
    if f[-1] - f[0] >= 0.5 * STILL_S * sps:
        win = STILL_S * sps
        # a whole window at both ends of the stretch too: a player hardly moves during the first seconds of a video
        start = np.clip(f - win / 2, f[0], max(f[0], f[-1] - win))
        lo, hi = np.searchsorted(f, start), np.searchsorted(f, start + win, side="right")
        h = float(np.median(c[:, 2]))
        still = [max(np.ptp(c[a:b, 0]), np.ptp(c[a:b, 1])) < STILL_BODIES * h and f[b - 1] - f[a] >= 0.45 * win
                 for a, b in zip(lo, hi)]  # fmt: skip
        worth = np.where(still, 0.05 * worth, worth)
    return worth


def _chain(ps: list[_Stretch], people, sps: float) -> list[_Stretch]:
    """The pieces that make one player: no two at once, the most worth, few leaps. `ps` sorted by their end."""
    m = len(ps)
    if not m:
        return []
    best = np.array([p.score for p in ps])
    back = np.full(m, -1)
    ends = np.array([p.f1 for p in ps])
    top = np.zeros(m, int)
    look = 4.0 * sps
    for j, p in enumerate(ps):
        last = int(np.searchsorted(ends, p.f0, side="left"))
        old = int(np.searchsorted(ends, p.f0 - look, side="left"))
        value, arg = 0.0, -1
        if old > 0 and best[top[old - 1]] - 1.0 > value:
            value, arg = best[top[old - 1]] - 1.0, int(top[old - 1])
        first = people[p.f0][p.members[0][1]]
        for i in range(old, last):
            cost = 0.0
            if ps[i].owner != p.owner:
                g, k = ps[i].members[-1]
                far = _steps(people[g][k], first) - 0.3 - RUN_BODIES_S * (p.f0 - g) / sps
                cost = 1.0 + (min(JUMP_COST, 4.0 * far) if far > 0 else 0.0)
            if best[i] - cost > value:
                value, arg = best[i] - cost, i
        best[j] += value
        back[j] = arg
        top[j] = j if j == 0 or best[j] > best[top[j - 1]] else top[j - 1]
    out, j = [], int(np.argmax(best))
    while j >= 0:
        out.append(ps[j])
        j = int(back[j])
    return out[::-1]


@dataclass
class Players:
    """Per slot (end 0's players first, then end 1's), per video frame: pos (k, n, 2) feet on the floor in table metres,
    bbox (k, n, 4), kpts (k, n, 17, 3) in pixels, all interpolated over short holes (NaN when unknown); seen (k, n):
    really detected there or next to it; side (k,) the slot's end; looks: outfits, every LOOK_EVERY samples."""

    pos: np.ndarray
    bbox: np.ndarray
    kpts: np.ndarray
    seen: np.ndarray
    side: np.ndarray
    looks: np.ndarray | None = None
    look_at: np.ndarray | None = None  # (m,) the frames of the outfits

    def arrays(self) -> dict:
        return {"pos": self.pos.astype(np.float32), "bbox": self.bbox.astype(np.float32),
                "kpts": self.kpts.astype(np.float32), "seen": self.seen, "side": self.side}  # fmt: skip

    def near(self, slot: int, f: int, within: int = 12) -> np.ndarray | None:
        """Where the player is at frame `f`, or was seen within a few frames of it."""
        n = self.pos.shape[1]
        for d in range(within + 1):
            for g in (f - d, f + d):
                if 0 <= g < n and np.isfinite(self.pos[slot, g, 0]):
                    return self.pos[slot, g].astype(float)
        return None

    def slots(self, end: int) -> list[int]:
        return [s for s in range(len(self.side)) if self.side[s] == end]


def _fill(at: np.ndarray, x: np.ndarray, n: int, gap: int) -> np.ndarray:
    """Values known at frames `at`, on every frame 0..n-1: straight lines over holes up to `gap` frames, NaN beyond."""
    out = np.full((n, *x.shape[1:]), np.nan, np.float32)
    if not len(at):
        return out
    out[at] = x
    flat = out.reshape(n, -1)
    src = np.asarray(x, np.float64).reshape(len(at), -1)
    for a, b, p, q in zip(at[:-1], at[1:], src[:-1], src[1:]):
        if 1 < b - a <= gap:
            u = (np.arange(a + 1, b) - a)[:, None] / (b - a)
            flat[a + 1 : b] = p + (q - p) * u
    return out


def _smooth(x: np.ndarray, half: int) -> np.ndarray:
    """Moving mean over the known values (positions on the floor: a pixel of an ankle is centimetres)."""
    if half < 1:
        return x
    ok = np.isfinite(x[:, 0])
    w = np.ones(2 * half + 1)
    out = np.full_like(x, np.nan)
    den = np.convolve(ok.astype(float), w, "same")
    for k in range(x.shape[1]):
        num = np.convolve(np.where(ok, x[:, k], 0.0), w, "same")
        out[ok, k] = (num / np.maximum(den, 1))[ok]
    return out


def follow(people: list[list[Detection]], frames: np.ndarray, n: int, cam, fps: float, per_side: int = 1) -> Players:
    """Every player. `people`: the people of each sample; `frames`: the samples' frames; `n`: frames of the video."""
    sps = fps / max(1.0, float(np.median(np.diff(frames))) if len(frames) > 1 else 1.0)
    for dets in people:
        if dets:
            for d, p in zip(dets, on_floor(cam, [d.foot_img for d in dets])):
                d.court = p
    k = 2 * per_side
    pos, bbox = np.full((k, n, 2), np.nan, np.float32), np.full((k, n, 4), np.nan, np.float32)
    kpts = np.full((k, n, 17, 3), np.nan, np.float32)
    seen = np.zeros((k, n), bool)
    size = next((len(d.app) for dets in people for d in dets if d.app is not None), 0)
    looks = np.full((k, len(people) // LOOK_EVERY + 1, size), np.nan, np.float16)
    gap = max(2, int(0.3 * fps))
    for end in (0, 1):
        sts = _stretches(people, end, sps)
        size_p = max(3, int(round(PIECE_S * sps)))
        ps = []
        for o, s in enumerate(sts):
            w = _weigh(s, people, end, sps)
            ps += [_Stretch(s.members[a : a + size_p], float(w[a : a + size_p].sum()), o)
                   for a in range(0, len(s.members), size_p)]  # fmt: skip
        ps.sort(key=lambda p: (p.f1, p.f0))
        for j in range(per_side):
            chain = _chain(ps, people, sps)
            members = [m for p in chain for m in p.members]
            if not members:
                continue
            used = set(members)
            ps = [p for p in ps if not used.intersection(p.members)]
            slot = end * per_side + j
            at = np.array([frames[f] for f, _ in members])
            dets = [people[f][i] for f, i in members]
            keep = at < n
            at, dets = at[keep], [d for d, ok in zip(dets, keep) if ok]
            pos[slot] = _smooth(_fill(at, np.array([d.court for d in dets]), n, gap), int(0.06 * fps))
            bbox[slot] = _fill(at, np.array([d.bbox for d in dets]), n, gap)
            kpts[slot] = _fill(at, np.array([d.kpts for d in dets]), n, gap)
            seen[slot] = np.isfinite(bbox[slot, :, 0])
            for f, i in members:
                if size and f % LOOK_EVERY == 0 and people[f][i].app is not None:
                    looks[slot, f // LOOK_EVERY] = people[f][i].app
    look_at = np.full(looks.shape[1], n, int)
    kept = np.asarray(frames[::LOOK_EVERY], int)
    look_at[: len(kept)] = kept
    return Players(pos, bbox, kpts, seen, np.array([0] * per_side + [1] * per_side), looks, look_at)
