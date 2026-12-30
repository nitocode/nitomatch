"""The table found in a picture by itself, so that its corners only have to be confirmed.

A network (the HRNet of nitobad/wasb_net.py with one picture in; weights of KieDani/UpliftingTableTennis, taught further
by find_table_train.py) gives a heat map for each of thirteen places of a table: its corners, the ends of its lines and
its net. A phone at the back of a hall shows the table small, so the picture is looked at whole, then through smaller
and smaller windows, and as in a mirror (a table seen in a mirror is a table).

Each heat map taken alone is often wrong. What is searched is a TABLE: a rectangle of 2.74 by 1.525 m with its net, lying
flat, seen by an upright camera at a possible distance (`_poses`), the one whose thirteen places are the hottest
together. Nothing else in a hall is that, so the heat it gathers (`Found.score`) also tells whether to believe it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from nitobad.config import MODELS_DIR

from .snap import on_lines, snap
from .table import CORNERS, LENGTH, NET_H, NET_Y, POST_OUT, WIDTH, in_order

WEIGHTS = MODELS_DIR / "wasb-table-tennis" / "table.pt"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

W, L, OUT = WIDTH, LENGTH, POST_OUT
# the thirteen places, in the order of the network's heat maps (metres, z up from the surface)
PLACES = np.array(
    [
        *[
            (0, 0, 0),
            (W, 0, 0),
            (0, NET_Y, 0),
            (W, NET_Y, 0),
            (0, L, 0),
            (W, L, 0),
        ],  # corners, and sidelines at the net
        *[(-OUT, NET_Y, 0), (W + OUT, NET_Y, 0), (W / 2, NET_Y, 0)],  # the foot of the net
        *[(-OUT, NET_Y, NET_H), (W + OUT, NET_Y, NET_H)],  # its top
        *[(W / 2, 0, 0), (W / 2, L, 0)],  # the ends of the centre line
    ]
)
FLAT = np.flatnonzero(PLACES[:, 2] == 0)
AROUND = [0, 1, 5, 4]  # the corners among them, in CORNERS' order

VIEW = (640, 352)  # what the network was taught on
SHARES = (1.0, 0.6, 0.36)  # of the picture's width: the windows looked through
FAINT = 0.12  # a peak lower than this is not a place
PEAKS = 4  # per heat map
TOP = 9  # pixels: the highest point of a square this wide is a peak
TRIES = 2500  # tables tried per window
REFINED, NEAR_PX = 12, 12  # the best of them, fitted again on every peak this near (pixels of the window)
SMALL = 24  # pixels of a window: a table whose longest side is shorter is not looked at
SAME = 0.05  # of a table's longest side: two finds closer than this are one table
OVER = 0.3  # of a table: hidden more than this by a better find, it is a wrong reading of the same one

SURE = 5.0  # heat gathered, of 13: a table is there (set on the photos and matches of docs/table-tennis.md)
LIKELY = 4.0  # ... enough when its four sides are seen too
CLOSE = 0.75  # of the best table's heat: enough to be weighed against it
PLAIN = 0.65  # of each side of the table: seen this much, nothing important is hidden
EDGE = 0.03  # of a table's longest side: how far from the find its sides are looked for,
EDGE_PX = (6, 16)  # and between how many pixels
CLOSER = 3  # tables looked at again, through windows they fill to these shares
FILLED = (0.45, 0.7)


@dataclass
class Found:
    corners: np.ndarray  # (4, 2) picture pixels, going round the table
    score: float  # heat gathered, 0..13
    edges: float = 0.0  # the corners were put on its four sides: the share seen of the least seen one, 0 if one is not

    @property
    def there(self) -> bool:
        return self.score >= (LIKELY if self.edges else SURE)

    @property
    def size(self) -> float:
        """The longest side, in pixels."""
        return float(np.linalg.norm(np.roll(self.corners, -1, axis=0) - self.corners, axis=1).max())

    def apart(self, other: Found) -> float:
        """The worst corner's distance, as a share of the table's longest side."""
        a, b = in_order(self.corners), in_order(other.corners)
        return min(float(np.linalg.norm(np.roll(a, r, axis=0) - b, axis=1).max()) for r in range(4)) / self.size

    def over(self, other: Found) -> float:
        """How much of the smaller of the two the other covers, 0..1."""
        a, b = (in_order(f.corners).astype(np.float32) for f in (self, other))
        return cv2.intersectConvexConvex(a, b)[0] / max(1.0, min(cv2.contourArea(a), cv2.contourArea(b)))


def _apart_enough() -> np.ndarray:
    """The sets of four places of the surface that hold a homography: no three on a line."""

    def triangle(a, b, c) -> float:
        (ax, ay), (bx, by), (cx, cy) = PLACES[[a, b, c], :2]
        return abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))

    return np.array([q for q in combinations(FLAT, 4) if min(triangle(*c) for c in combinations(q, 3)) > 0.3])


FOURS = _apart_enough()


def _homographies(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """(n, 4, 2) metres, (n, 4, 2) pixels -> (n, 3, 3)."""
    n = len(src)
    a, b = np.zeros((n, 8, 8)), np.zeros((n, 8))
    x, y, u, v = src[..., 0], src[..., 1], dst[..., 0], dst[..., 1]
    a[:, ::2, 0], a[:, ::2, 1], a[:, ::2, 2] = x, y, 1
    a[:, 1::2, 3], a[:, 1::2, 4], a[:, 1::2, 5] = x, y, 1
    a[:, ::2, 6], a[:, ::2, 7], a[:, 1::2, 6], a[:, 1::2, 7] = -u * x, -u * y, -v * x, -v * y
    b[:, ::2], b[:, 1::2] = u, v
    h = np.linalg.solve(a + 1e-9 * np.eye(8), b[..., None])[..., 0]
    return np.concatenate([h, np.ones((n, 1))], axis=1).reshape(n, 3, 3)


FOCALS = np.geomspace(0.45, 5.0, 14)  # in lengths of the picture's long side: a phone's wide angle .. a long lens
SKEW = 0.12  # how far from a rectangle of the right shape a table may look
LEAN = 0.35  # radians: nobody films a match with a camera that leans more
HIGH, FAR = (0.12, 9.0), (1.2, 30.0)  # metres: the camera over the surface, and from the middle of the table


def _poses(h: np.ndarray, middle, long_side: float) -> tuple[np.ndarray, np.ndarray]:
    """The cameras that see the surface through each homography: (n, 3, 4) projections, and which are possible.
    `middle`, `long_side`: of the whole picture, in the window's pixels."""
    g = h.copy()
    g[:, 0] -= middle[0] * h[:, 2]
    g[:, 1] -= middle[1] * h[:, 2]
    f = FOCALS * long_side
    b = g[:, None] * np.stack([1 / f, 1 / f, np.ones_like(f)], axis=1)[None, :, :, None]
    n1, n2 = np.linalg.norm(b[..., 0], axis=-1), np.linalg.norm(b[..., 1], axis=-1)
    skew = np.abs((b[..., 0] * b[..., 1]).sum(-1)) / (n1 * n2) + np.abs(np.log(n1 / n2))
    k, i = skew.argmin(axis=1), np.arange(len(h))
    b, f = b[i, k], f[k]
    b = b / (np.sqrt(n1[i, k] * n2[i, k]) * np.sign(b[:, 2, 2]))[:, None, None]
    x, y, t = b[..., 0], b[..., 1], b[..., 2]
    z = np.cross(x, y)
    eye = -np.stack([(x * t).sum(-1), (y * t).sum(-1), (z * t).sum(-1)], axis=1)
    z = z * np.sign(eye[:, 2:3])  # up: the side of the surface the camera is on
    high, far = np.abs(eye[:, 2]), np.linalg.norm(eye - [W / 2, NET_Y, 0], axis=1)
    mid = t + x * W / 2 + y * NET_Y
    up = z[:, :2] * mid[:, 2:] - mid[:, :2] * z[:, 2:]  # where the vertical goes in the picture, whose y is down
    fine = (skew[i, k] < SKEW) & (np.abs(np.arctan2(up[:, 0], -up[:, 1])) < LEAN) & (mid[:, 2] > 0)
    fine &= (high > HIGH[0]) & (high < HIGH[1]) & (far > FAR[0]) & (far < FAR[1])
    p = np.stack([x, y, z, t], axis=2)
    p[:, 0] = f[:, None] * p[:, 0] + middle[0] * p[:, 2]
    p[:, 1] = f[:, None] * p[:, 1] + middle[1] * p[:, 2]
    return p, fine


def _seen(h: np.ndarray, middle, long_side: float) -> tuple[np.ndarray, np.ndarray]:
    """Where each homography puts the thirteen places (n, 13, 2), for those a camera could give (indices)."""
    flat = np.c_[PLACES[FLAT, :2], np.ones(len(FLAT))]
    ahead = np.flatnonzero((np.einsum("nij,kj->nki", h, flat)[..., 2] > 1e-6).all(axis=1))  # in front of the camera
    if not len(ahead):
        return np.zeros((0, len(PLACES), 2)), ahead
    cams, fine = _poses(h[ahead], middle, long_side)
    h, cams, ahead = h[ahead][fine], cams[fine], ahead[fine]
    # the surface through the homography, exact; the top of the net through the camera
    seen = np.einsum("nij,kj->nki", cams, np.c_[PLACES, np.ones(len(PLACES))])
    seen[:, FLAT] = np.einsum("nij,kj->nki", h, flat)
    seen = seen[..., :2] / seen[..., 2:]
    corners = seen[:, AROUND]
    large = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2).max(axis=1) >= SMALL
    return seen[large], ahead[large]


def _heat_at(heat: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """(n, 13): the heat of each place where it is seen; 0 outside the window."""
    rows, cols = heat.shape[1:]
    px = np.nan_to_num(seen, nan=-9, posinf=-9, neginf=-9).clip(-9, 1e5).round().astype(int)
    inside = (px >= 0).all(axis=2) & (px[..., 0] < cols) & (px[..., 1] < rows)
    got = heat[np.arange(len(PLACES)), px[..., 1].clip(0, rows - 1), px[..., 0].clip(0, cols - 1)]
    return np.where(inside, got, 0).clip(0, 1)


def best_table(
    heat: np.ndarray, peaks: dict[int, np.ndarray], middle, long_side: float, rng: np.random.Generator
) -> tuple[np.ndarray, float] | None:
    """(its corners in the window's pixels, the heat it gathers): the table that explains the heat maps (13, h, w) best.
    `peaks`: the highest points of each map, (k, 3) x, y, heat."""
    peaks = {c: p for c, p in peaks.items() if c in FLAT and len(p)}
    fours = FOURS[np.isin(FOURS, list(peaks)).all(axis=1)]
    if not len(fours):
        return None
    worth = np.array([peaks[c][0, 2] if c in peaks else 0.0 for c in range(len(PLACES))])[fours].prod(axis=1)
    fours = fours[rng.choice(len(fours), TRIES, p=worth / worth.sum())]
    at = np.zeros((TRIES, 4, 2))
    for c, p in peaks.items():
        here = fours == c
        at[here] = p[rng.choice(len(p), int(here.sum()), p=p[:, 2] / p[:, 2].sum()), :2]
    seen, _ = _seen(_homographies(PLACES[fours, :2], at), middle, long_side)
    if not len(seen):
        return None
    total = _heat_at(heat, seen).sum(axis=1)
    k = int(total.argmax())
    best = seen[k], float(total[k])
    # four places give a table; all the peaks it passes near give a better one
    for k in np.argsort(-total)[:REFINED]:
        now = seen[k]
        for _ in range(3):
            near = [(c, p[np.linalg.norm(p[:, :2] - now[c], axis=1).argmin()]) for c, p in peaks.items()]
            near = [(c, p) for c, p in near if np.linalg.norm(p[:2] - now[c]) < NEAR_PX]
            if len(near) < 5:
                break
            h, _ = cv2.findHomography(PLACES[[c for c, _ in near], :2], np.array([p[:2] for _, p in near]), 0)
            again = _seen(h[None], middle, long_side)[0] if h is not None else ()
            if not len(again):
                break
            now, got = again[0], float(_heat_at(heat, again).sum())
            if got > best[1]:
                best = now, got
    return best[0][AROUND], best[1]


def windows(width: int, height: int) -> list[tuple[float, float, float]]:
    """(middle x, middle y, width) of the windows a picture is looked at through; each overlaps its neighbours by half."""
    shape = VIEW[1] / VIEW[0]
    out = []
    for share in SHARES:
        w = max(width, height / shape) * share
        across, down = (
            np.linspace(s / 2, whole - s / 2, int(np.ceil((whole - s) / (s / 2))) + 1)
            if whole > 1.02 * s
            else [whole / 2]
            for whole, s in ((width, w), (height, w * shape))
        )
        out += [(float(x), float(y), w) for y in down for x in across]
    return out


class TableFinder:
    """The network on the graphics card (or the processor)."""

    def __init__(self, weights: Path = WEIGHTS):
        import torch

        from nitobad.device import current
        from nitobad.wasb_net import build

        if not Path(weights).exists():
            raise FileNotFoundError(f"{weights} is missing: run `python scripts/download_models.py` once")
        device = current()
        net = build(frames_in=1, heat_maps=len(PLACES))
        state = torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"]
        net.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
        self.torch, self.device = torch, device.spec
        self.net = net.eval().to(self.device)
        self.mean, self.std = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) * 255 for v in (MEAN, STD))

    def heat(self, view: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """The heat maps (13, h, w), and the highest points of each: (k, 3) x, y, heat."""
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(view).to(self.device).permute(2, 0, 1)[None].float()
            heat = self.net((x - self.mean) / self.std)[0][0].float()
            tops = torch.where(torch.nn.functional.max_pool2d(heat[None], TOP, 1, TOP // 2)[0] == heat, heat, 0.0)
            worth, at = tops.flatten(1).topk(PEAKS)
            heat, worth, at = heat.cpu().numpy(), worth.cpu().numpy(), at.cpu().numpy()
        points = np.stack([at % heat.shape[2], at // heat.shape[2], worth], axis=2)
        return heat, {c: p[p[:, 2] > FAINT] for c, p in enumerate(points)}

    def through(self, img: np.ndarray, x: float, y: float, w: float, rng) -> Found | None:
        """The table seen through one window of the picture."""
        height, width = img.shape[:2]
        s = VIEW[0] / w
        move = np.array([[s, 0, VIEW[0] / 2 - s * x], [0, s, VIEW[1] / 2 - s * y]])
        if s < 0.6:  # fine texture would turn into noise
            img = cv2.GaussianBlur(img, (0, 0), 0.4 / s)
        heat, peaks = self.heat(cv2.warpAffine(img, move, VIEW, flags=cv2.INTER_LINEAR))
        middle = move[:, 2] + s * np.array([width / 2, height / 2])
        got = best_table(heat, peaks, middle, s * max(width, height), rng)
        return got and Found((got[0] - move[:, 2]) / s, got[1])

    def finds(self, img: np.ndarray) -> list[Found]:
        """The tables of a picture, the best first, each once. The mirror is only used when nothing sure is seen
        without it."""
        rng = np.random.default_rng(0)  # the same picture always gives the same table
        height, width = img.shape[:2]
        out: list[Found] = []
        for turned, pic in ((False, img), (True, np.ascontiguousarray(img[:, ::-1]))):
            got = [f for x, y, w in windows(width, height) if (f := self.through(pic, x, y, w, rng))]
            for f in once(got)[:CLOSER]:
                low, high = f.corners.min(axis=0), f.corners.max(axis=0)
                span = max(high[0] - low[0], (high[1] - low[1]) * VIEW[0] / VIEW[1])
                if span < 2 * max(width, height):
                    again = (self.through(pic, *(low + high) / 2, span / share, rng) for share in FILLED)
                    got += [f for f in again if f]
            if turned:
                for f in got:
                    f.corners = (f.corners * [-1, 1] + [width - 1, 0])[::-1]
            out = [self.on_edges(img, f) for f in once([*out, *got])]
            if pick(out):
                break
        return out

    @staticmethod
    def on_edges(img: np.ndarray, f: Found) -> Found:
        """The corners where the table's sides meet, when all four are seen."""
        if f.score < LIKELY:
            return f
        got = on_lines(img, in_order(f.corners), float(np.clip(EDGE * f.size, *EDGE_PX)))
        return f if got is None else Found(got[0], f.score, got[2])


def once(finds: Iterable[Found]) -> list[Found]:
    """Each table once: the finds that agree with a better one steady its corners, and make it no surer."""
    groups: list[list[Found]] = []
    for f in sorted(finds, key=lambda f: -f.score):
        near = next((g for g in groups if f.apart(g[0]) < SAME), None)
        groups.append([f]) if near is None else near.append(f)
    out = []
    for g in groups:
        first = in_order(g[0].corners)
        turned = [
            min((np.roll(in_order(f.corners), r, 0) for r in range(4)), key=lambda c: np.abs(c - first).sum())
            for f in g
        ]
        f = Found(np.average(turned, axis=0, weights=[f.score**2 for f in g]), g[0].score)
        if all(f.over(better) < OVER for better in out):  # two tables do not stand in one place
            out.append(f)
    return out


def pick(finds: list[Found]) -> Found | None:
    """The table played on: in a hall with several, the largest of those that are surely there. One much less sure than
    the best is left aside, and so is one whose edges are not seen when another's are."""
    there = [f for f in finds if f.there]
    there = [f for f in there if f.score >= CLOSE * max(g.score for g in there)]
    return max([f for f in there if f.edges] or there, key=lambda f: f.size, default=None)


_FINDER = None
_ONE = Lock()  # one picture at a time on the graphics card


def proposed(img: np.ndarray, finder: TableFinder) -> dict | None:
    """What `snap` gives for the corners found in a picture, and the `confidence` to show with them: "high" when the
    four sides of the table are plainly seen where the corners say, "medium" when they are partly hidden or too pale to
    be checked; `edges`, the share seen of the least seen side, tells which picture of a video shows the table best.
    None when the confidence is too low for the corners to be shown at all."""
    got = pick(finder.finds(img))
    if got is None:
        return None
    out = snap(img, got.corners)
    if not got.edges:
        out |= {"how": "given", "error_px": None}
    sure = got.score >= SURE and got.edges >= PLAIN
    return out | {"confidence": "high" if sure else "medium", "edges": round(float(got.edges), 3)}


def propose(img: np.ndarray) -> dict | None:
    """The same with the weights installed, for the application."""
    global _FINDER
    with _ONE:
        _FINDER = _FINDER or TableFinder()
        return proposed(img, _FINDER)


assert np.allclose(PLACES[AROUND, :2], CORNERS)
