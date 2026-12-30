"""The ball in the picture: candidates from WASB's network trained on table tennis (nitobad/wasb_net.py, weights of
KieDani/UpliftingTableTennis), then tracks through them.

Detection: the network reads three pictures and says where the ball is in the middle one. It was trained on 1080p
matches reduced by a third, where a ball is about six pixels wide: the video is brought to that size (720 lines,
detect.py) and the network sees the part of it where the ball can be (`Window`). The three pictures are a twenty-fifth of a second apart or so (`spread`): closer, a
ball tossed for a serve barely moves and is missed.

Tracking (`link`): one candidate or none per frame, by dynamic programming: the cost of a path rewards the scores of
the candidates it keeps and charges for what the ball cannot do (jump across the picture, turn at random). A ball in
flight moves smoothly; its speed changes only at a bounce or a stroke. Short gaps are filled, longer ones stay empty.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from nitobad.config import MODELS_DIR

WEIGHTS = MODELS_DIR / "wasb-table-tennis" / "model.pt"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LOW = 0.12  # candidates kept for the tracker down to this peak: a faint ball on a smooth path is still the ball
KEEP = 5  # candidates per frame
SAME = 0.02  # the most half precision may move the heat map: where it works, by less than 0.005


def spread(fps: float) -> int:
    """Frames between the pictures given together."""
    return max(1, int(round(fps / 25.0 - 0.2)))


@dataclass(frozen=True)
class Window:
    """The part of the reference picture given to the network, in work pixels (detect.py); its sides are multiples of
    32. It may go past the picture's edges when the camera turns."""

    x0: int
    y0: int
    w: int
    h: int

    @classmethod
    def around(cls, box, width: int, height: int, spare: int = 0) -> Window:
        """The window holding `box` (x0, y0, x1, y1), inside the picture (`spare`: pixels it may go past it)."""
        x0, y0, x1, y1 = box
        x0, x1 = max(x0, -spare), min(x1, width + spare)
        y0, y1 = max(y0, 0), min(y1, height)
        w = int(min(np.ceil((x1 - x0) / 32), (width + 2 * spare) // 32)) * 32
        h = int(min(np.ceil((y1 - y0) / 32), height // 32)) * 32
        x0 = int(round(np.clip((x0 + x1 - w) / 2, -spare, width + spare - w)))
        y0 = int(round(np.clip((y0 + y1 - h) / 2, 0, height - h)))
        return cls(x0, y0, w, h)

    def cut(self, frame: np.ndarray, to_cur: np.ndarray | None = None) -> np.ndarray:
        """This part of the reference picture, as `frame` shows it (`to_cur`: homography reference -> frame)."""
        H, W = frame.shape[:2]
        if to_cur is None and self.x0 >= 0 and self.x0 + self.w <= W:
            return frame[self.y0 : self.y0 + self.h, self.x0 : self.x0 + self.w]
        shift = np.array([[1, 0, self.x0], [0, 1, self.y0], [0, 0, 1.0]])
        M = shift if to_cur is None else to_cur @ shift
        return cv2.warpPerspective(frame, M, (self.w, self.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def to_json(self) -> list[int]:
        return [self.x0, self.y0, self.w, self.h]


class BallDetector:
    """The network on the graphics card (or the processor)."""

    def __init__(self, weights: Path = WEIGHTS):
        import torch

        from nitobad.device import current
        from nitobad.wasb_net import build

        if not Path(weights).exists():
            raise RuntimeError(
                f"the table tennis ball model is missing ({weights}): run `python scripts/download_models.py` once"
            )
        device = current()
        # Apple's cards halve the time too. `Device.half` leaves them out: it speaks for every network of the app
        self.device, self.half = device.spec, bool(device.half) or device.kind == "mps"
        net = build()
        state = torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"]
        net.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
        _fuse(torch, net.eval())
        net.to(self.device).to(memory_format=torch.channels_last)
        # kept until the first pictures have shown that this Mac finds the same in half precision (`_heat`)
        self.full = copy.deepcopy(net) if self.half and not device.half else None
        self.net = net.half() if self.half else net
        self.torch = torch
        self.mean = self._t(MEAN)
        self.std = self._t(STD)

    def _t(self, v):
        t = self.torch.tensor(v, device=self.device).view(1, 3, 1, 1) * 255
        return t.half() if self.half else t

    def find(self, crops: list[np.ndarray], triples: list[tuple], corners: list[tuple[int, int]]) -> list[np.ndarray]:
        """`crops`: pieces of the reference picture, all of one size (h, w, 3, BGR as read); `triples`: which of them
        go together; `corners`: where each triple's pieces are cut, x and y of their first pixel. Per triple, the
        candidates in its middle picture: (k, 3) x, y (reference pixels), peak; best first."""
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(crops)).to(self.device).permute(0, 3, 1, 2)
            x = ((x.half() if self.half else x.float()) - self.mean) / self.std
            idx = torch.tensor(triples, device=self.device)
            x = torch.cat([x[idx[:, k]] for k in range(3)], 1).to(memory_format=torch.channels_last)
            hm = self._heat(x)
            return [(p + np.array([*at, 0.0])).astype(np.float32) for p, at in zip(_peaks(torch, hm), corners)]

    def _heat(self, x):
        """Where the ball is in the middle picture of each triple: (n, h, w), in full precision."""
        hm = _middle(self.net(x))
        if self.full is not None:
            full, self.full = self.full, None
            sure = _middle(full(x.float()))
            if not bool((hm - sure).abs().max() < SAME):  # not a number: not the same either
                print("[table tennis] half precision goes wrong on this graphics card: full precision instead")
                self.net, self.half, hm = full, False, sure
                self.mean, self.std = self._t(MEAN), self._t(STD)
        return hm


def _middle(out):
    return (out[0] if isinstance(out, dict) else out)[:, 1].float()


def _fuse(torch, module) -> None:
    """Puts each normalisation inside the convolution before it: the same result, a fifth faster."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    last, last_name = None, ""
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.BatchNorm2d) and isinstance(last, torch.nn.Conv2d):
            setattr(module, last_name, fuse_conv_bn_eval(last, child))
            setattr(module, name, torch.nn.Identity())
        else:
            _fuse(torch, child)
        last, last_name = child, name


def _peaks(torch, hm) -> list[np.ndarray]:
    """The local maxima of each heat map, placed to a fraction of a pixel by the values around them."""
    n, h, w = hm.shape
    top = torch.nn.functional.max_pool2d(hm[:, None], 11, 1, 5)[:, 0]
    score = torch.where((hm == top) & (hm > LOW), hm, torch.zeros_like(hm)).view(n, -1)
    val, at = score.topk(KEEP, dim=1)
    y, x = at // w, at % w
    r = 3
    pad = torch.nn.functional.pad(hm, (r, r, r, r)).clamp(min=0)
    off = torch.arange(-r, r + 1, device=hm.device)
    rows = (y[..., None, None] + r + off[:, None]).clamp(max=h + 2 * r - 1)
    cols = (x[..., None, None] + r + off[None, :]).clamp(max=w + 2 * r - 1)
    patch = pad[torch.arange(n, device=hm.device)[:, None, None, None], rows, cols] ** 2
    tot = patch.sum((-1, -2)).clamp(min=1e-9)
    fx = x + (patch * off[None, None, None, :]).sum((-1, -2)) / tot
    fy = y + (patch * off[None, None, :, None]).sum((-1, -2)) / tot
    got = torch.stack([fx, fy, val], -1).cpu().numpy()
    return [g[g[:, 2] > 0] for g in got]


# ------------------------------------------------------------------ tracks through the candidates
ASIDE = 0.6  # what a candidate that cannot be this table's ball costs: more than to see none


@dataclass
class Track:
    """The ball, frame by frame: xy (n, 2) reference pixels (NaN where unknown), seen (n,) a candidate was kept there
    (else interpolated or unknown), score (n,) its peak."""

    xy: np.ndarray
    seen: np.ndarray
    score: np.ndarray


def drop_static(cands: list[np.ndarray], fps: float, window_s=3.0, share=0.4, radius=3.0) -> list[np.ndarray]:
    """Candidates that stay on one spot in more than `share` of the frames of a window: a mark on the floor, a light,
    a ball lying on the ground."""
    win = max(3, int(round(window_s * fps)))
    rows = [np.c_[np.full(len(c), f), c[:, :2]] for f, c in enumerate(cands) if len(c)]
    if not rows:
        return cands
    allp = np.concatenate(rows)
    has = np.array([len(c) > 0 for c in cands]).cumsum()
    starts = np.searchsorted(allp[:, 0], np.arange(len(cands)) - win // 2)
    ends = np.searchsorted(allp[:, 0], np.arange(len(cands)) + win // 2, side="right")
    out = []
    for f, c in enumerate(cands):
        if not len(c):
            out.append(c)
            continue
        sel = allp[starts[f] : ends[f]]
        looked = max(has[min(len(has) - 1, f + win // 2)] - has[max(0, f - win // 2)], 0.3 * win)
        d = np.abs(sel[None, :, 1:] - c[:, None, :2]).max(axis=2) < radius
        out.append(c[d.sum(axis=1) < share * looked])
    return out


def link(
    cands: list[np.ndarray],
    fps: float,
    reach: float,
    ours: list[np.ndarray] | None = None,
    limits: np.ndarray | None = None,
    max_gap_s: float = 0.16,
    miss_cost: float = 0.45,
    edge_cost: float = 1.0,
    min_piece: int = 4,
) -> Track:
    """The best path through the candidates. Each frame keeps one of its candidates or none (`miss_cost`); a piece of
    path costs `edge_cost` to start and to end, so that a lone blob is not taken for the ball. Between two kept
    candidates the cost grows with the distance travelled against `reach`, what a fast ball covers in one frame
    (pixels), and with the change of velocity (a bounce or a stroke turns it once; a zig-zag would every frame).
    `ours` (0..1 for each candidate) tells how likely it is this table's ball, and not the next table's. `limits`
    (places, sides, 2): how far it may go in one frame each way (`Limits`), a ball being quick along the table only."""
    n = len(cands)
    max_gap = max(1, int(round(max_gap_s * fps)))
    none_cost = np.zeros(n + 1)
    none_back = np.full(n + 1, -1, int)
    cost: list[np.ndarray] = []
    back: list[np.ndarray] = []
    vel: list[np.ndarray] = []
    empty = np.zeros((0, 3), np.float32)
    for f in range(n):
        c = cands[f] if len(cands[f]) else empty
        k_n = len(c)
        best = np.full(k_n, none_cost[f] + edge_cost)
        bb = np.full((k_n, 2), -1)
        bv = np.full((k_n, 2), np.nan)
        if k_n:
            for g in range(f - 1, max(-1, f - 1 - max_gap), -1):
                if not len(cost[g]):
                    continue
                dt = f - g
                d = c[:, None, :2].astype(float) - cands[g][None, :, :2]
                dist = np.hypot(d[..., 0], d[..., 1])
                v = d / dt
                turn = np.hypot(*np.moveaxis(v - vel[g][None], -1, 0)) / (0.7 * reach)
                turn = np.where(np.isfinite(turn), 0.5 * np.minimum(1.0, turn), 0.1)
                far = dist / (1.3 * reach) if limits is None else effort(d, limits)
                tot = cost[g][None] + miss_cost * (dt - 1) + 0.45 * far / dt + turn
                tot[(far > dt) & (dist > 1.3 * reach * dt if limits is None else dist > 6.0)] = np.inf
                j = np.argmin(tot, axis=1)
                val = tot[np.arange(k_n), j]
                up = val < best
                best[up], bb[up, 0], bb[up, 1] = val[up], g, j[up]
                bv[up] = v[np.arange(k_n), j][up]
        near = 1.0 if ours is None else ours[f]
        gain = 1.4 * c[:, 2] * near - ASIDE * (1.0 - near) if k_n else 0.0
        cost.append(best - gain)
        back.append(bb)
        vel.append(bv)
        end, eb = none_cost[f], -1
        if f and len(cost[f - 1]):
            j = int(np.argmin(cost[f - 1]))
            if cost[f - 1][j] + edge_cost < end:
                end, eb = cost[f - 1][j] + edge_cost, j
        none_cost[f + 1], none_back[f + 1] = end, eb
    kept = np.full(n, -1)
    f, k = n, -1  # k = -1: no ball at frame f - 1; else the candidate kept at frame f
    if n and len(cost[-1]) and cost[-1].min() + edge_cost < none_cost[n]:
        f, k = n - 1, int(np.argmin(cost[-1]))
    while f > 0 or k >= 0:
        if k < 0:
            j = int(none_back[f])
            f, k = (f - 1, -1) if j < 0 else (f - 2, j)
        else:
            kept[f] = k
            g, j = back[f][k]
            if g < 0:
                k = -1
            else:
                kept[g + 1 : f] = -2
                f, k = int(g), int(j)
    return _track(cands, kept, min_piece)


def effort(d: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """The moves `d` (..., 2) in pixels, 1 being the most a ball may do in one frame where that is the easiest."""
    return np.abs(np.einsum("...i,pki->...pk", d, limits)).max(axis=-1).min(axis=-1)


def _track(cands, kept: np.ndarray, min_piece: int) -> Track:
    n = len(kept)
    xy, seen, score = np.full((n, 2), np.nan), np.zeros(n, bool), np.zeros(n, np.float32)
    f = 0
    while f < n:
        if kept[f] < 0:
            f += 1
            continue
        g = f
        while g + 1 < n and kept[g + 1] != -1:
            g += 1
        members = np.array([h for h in range(f, g + 1) if kept[h] >= 0])
        if len(members) >= min_piece:
            p = np.array([cands[h][kept[h]] for h in members])
            seen[members], score[members] = True, p[:, 2]
            span = np.arange(members[0], members[-1] + 1)
            xy[span] = np.stack([np.interp(span, members, p[:, i]) for i in (0, 1)], axis=1)
        f = g + 1
    return Track(xy, seen, score)
