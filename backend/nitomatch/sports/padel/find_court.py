"""The padel court found in a picture by itself, so that the ends of its service lines only have to be confirmed.

A padel court always looks the same: 10 by 20 metres, two service lines, the line between them, and a net with a white
band. So no network is needed: what is searched is a CAMERA (where it stands, where it looks, its lens), the one from
which these lines and this band fall on the white lines of the picture. A lens that bends the picture is part of what is
searched, as many clubs film with a wide one.

The floor beside a glass shows in it, lines included: a service line alone does not say where it ends. The band of the
net does (it stops at the posts), and the camera ties one to the other.

`propose` gives the best court of one picture and how far to believe it; `table_search.step` (as in table tennis) looks
at several pictures of a video.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .court import NET_CENTRE_H, NET_POST_H, NET_Y, SERVICE_FROM_NET, WIDTH

NEAR, FAR, MID = NET_Y - SERVICE_FROM_NET, NET_Y + SERVICE_FROM_NET, WIDTH / 2
MARKS = np.array([[0, NEAR, 0], [WIDTH, NEAR, 0], [WIDTH, FAR, 0], [0, FAR, 0]], float)  # in the order they are clicked
VIEW = 960  # pixels: the width the picture is looked at
EDGE = 90.0  # of the Sobel filter: where one thing plainly stops and another starts
WHITE = 38.0  # levels above both its sides: a line is plainly white

# the camera: x, y, z (metres), pan, tilt, roll (radians), log of the focal length (in picture widths), bend of the lens
LOW = np.array([0.0, -26.0, 1.3, -0.45, 0.02, -0.09, np.log(0.35), -0.05])
HIGH = np.array([10.0, 1.5, 12.0, 0.45, 0.95, 0.09, np.log(3.2), 4.0])
SEEDS, GROUPS, CROWD = 16000, 10, 48  # cameras drawn at random; groups that search apart, and how many in each


def _along(a, b, n: int) -> np.ndarray:
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * np.linspace(0, 1, n)[:, None]


def _band(x0: float, x1: float, n: int) -> np.ndarray:
    x = np.linspace(x0, x1, n)
    z = NET_CENTRE_H + (NET_POST_H - NET_CENTRE_H) * np.abs(x - MID) / MID
    return np.stack([x, np.full(n, NET_Y), z], axis=1)


def _floor(xs, ys) -> np.ndarray:
    x, y = np.meshgrid(np.linspace(*xs, 7), np.linspace(*ys, 7))
    return np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)


@dataclass(frozen=True)
class Part:
    """Something white to be seen, or (`wanted` < 0) a place where the white must have stopped."""

    points: np.ndarray
    where: str  # the map it is looked for in: see `maps`
    wanted: float


PARTS = {
    "near": Part(_along((0.2, NEAR, 0), (WIDTH - 0.2, NEAR, 0), 48), "across", 1.5),
    "far": Part(_along((0.2, FAR, 0), (WIDTH - 0.2, FAR, 0), 32), "across", 1.2),
    "middle": Part(_along((MID, NEAR, 0), (MID, NET_Y - 0.6, 0), 40), "up", 1.5),
    "beyond": Part(_along((MID, NET_Y + 1.5, 0), (MID, FAR, 0), 24), "up", 0.8),
    "net": Part(_band(0.15, WIDTH - 0.15, 48), "band", 1.5),
    "past_net": Part(np.r_[_band(-0.9, -0.25, 8), _band(WIDTH + 0.25, WIDTH + 0.9, 8)], "band", -0.7),
    "past_middle": Part(_along((MID, NEAR - 1.4, 0), (MID, NEAR - 0.4, 0), 10), "up", -0.6),
    "floor": Part(_floor((0.8, WIDTH - 0.8), (NEAR + 0.4, NET_Y - 1.2)), "floor", 1.5),
    "floor_beyond": Part(_floor((0.8, WIDTH - 0.8), (NET_Y + 2.0, FAR - 0.5)), "floor", 0.8),
    # a glass shows the floor and its lines: where the court ends is where its wall stands
    "sides": Part(np.r_[_along((0, 2.5, 0), (0, 16, 0), 40), _along((WIDTH, 2.5, 0), (WIDTH, 16, 0), 40)], "edge", 1.6),
    "past_floor": Part(np.r_[_floor((-1.6, -0.5), (4, 9)), _floor((WIDTH + 0.5, WIDTH + 1.6), (4, 9))], "floor", -0.8),
    # the floor stops at the glass behind the near players: without this, a court drawn small at the back would do
    "before": Part(_floor((1, WIDTH - 1), (-3.5, -0.7)), "floor", -2.0),
}
POINTS = np.concatenate([p.points for p in PARTS.values()])
CUTS = np.cumsum([0, *(len(p.points) for p in PARTS.values())])


def project(cams: np.ndarray, points: np.ndarray, width: float, height: float) -> np.ndarray:
    """(n, 8) cameras, (k, 3) metres -> (n, k, 2) pixels; nan behind the camera."""
    x, y, z, pan, tilt, roll, focal, bend = (cams[:, i, None] for i in range(8))
    dx, dy, dz = points[None, :, 0] - x, points[None, :, 1] - y, points[None, :, 2] - z
    right = dx * np.cos(pan) - dy * np.sin(pan)
    ahead = dx * np.sin(pan) + dy * np.cos(pan)
    depth = ahead * np.cos(tilt) - dz * np.sin(tilt)
    down = -dz * np.cos(tilt) - ahead * np.sin(tilt)
    depth = np.where(depth > 0.3, depth, np.nan)
    u, v = right / depth, down / depth
    f = np.exp(focal)
    u, v = f * (u * np.cos(roll) - v * np.sin(roll)), f * (u * np.sin(roll) + v * np.cos(roll))
    r2 = u * u + v * v
    k = 1 / np.sqrt(np.maximum(1 + bend * r2, 0.2))  # what is far out comes closer, and never folds back
    return np.stack([width / 2 + width * u * k, height / 2 + width * v * k], axis=2)


def turf(img: np.ndarray) -> np.ndarray:
    """1 where the picture has the colour of the floor: the strong colour most seen in the middle of its lower half."""
    h, w = img.shape[:2]
    hue, sat, val = cv2.split(cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV))
    vivid = (sat > 70) & (val > 45)
    middle = np.zeros_like(vivid)
    middle[int(0.4 * h) : int(0.95 * h), int(0.2 * w) : int(0.8 * w)] = True
    count = np.bincount(hue[vivid & middle], minlength=180).astype(float)
    if count.sum() < 0.15 * middle.sum():
        return np.zeros((h, w), np.uint8)
    around = np.convolve(np.r_[count[-8:], count, count[:8]], np.hanning(17), "valid")
    far = np.abs((hue.astype(int) - int(around.argmax()) + 90) % 180 - 90)
    return (vivid & (far <= 13)).astype(np.uint8)


def _moved(m: np.ndarray, dx: int, dy: int) -> np.ndarray:
    size = m.shape[1], m.shape[0]
    return cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), size, borderMode=cv2.BORDER_REPLICATE)


def maps(img: np.ndarray) -> dict[str, np.ndarray]:
    """How much each pixel belongs, 0..1, to a white line painted on the floor that runs `across` the picture or `up`
    it (the floor is seen on both its sides), to the white `band` of the net (the floor is seen below it), to the `floor`,
    and to an `edge` of any kind."""
    white = cv2.GaussianBlur(img.min(axis=2), (3, 3), 0).astype(np.float32)
    ground = turf(img).astype(np.float32)
    felt = cv2.boxFilter(ground, -1, (7, 7))
    out = {"across": np.zeros_like(white), "up": np.zeros_like(white), "band": np.zeros_like(white)}
    for d in (3, 6, 10):
        for name, (dx, dy) in (("up", (d, 0)), ("across", (0, d))):
            ridge = np.clip((white - np.maximum(_moved(white, dx, dy), _moved(white, -dx, -dy))) / WHITE, 0, 1)
            sx, sy = (d + 5, 0) if dx else (0, d + 5)
            sides = np.minimum(_moved(felt, sx, sy), _moved(felt, -sx, -sy))
            out[name] = np.maximum(out[name], ridge * np.clip(2 * sides, 0, 1))
            if name == "across":
                out["band"] = np.maximum(out["band"], ridge)
    # the net lets the floor be seen through it
    under = np.maximum.reduce([_moved(cv2.boxFilter(ground, -1, (25, 9)), 0, -d) for d in (14, 28, 42)])
    out["band"] *= np.clip(2.5 * under, 0, 1)
    out["floor"] = ground
    soft = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)
    steps = (np.abs(cv2.Sobel(soft, cv2.CV_32F, *d)).max(axis=2) for d in ((1, 0), (0, 1)))
    out["edge"] = np.clip(np.hypot(*steps) / EDGE, 0, 1)
    return out


def _wide(m: np.ndarray, reach: int) -> np.ndarray:
    """The same map, each line felt from `reach` pixels away, less and less."""
    if reach <= 1:
        return m
    out = np.zeros_like(m)
    for k, share in ((reach, 0.35), (reach // 2, 0.65), (max(1, reach // 5), 1.0)):
        out = np.maximum(out, share * cv2.dilate(m, np.ones((2 * k + 1, 2 * k + 1), np.uint8)))
    return out


def _shares(cams: np.ndarray, seen_in: dict, every: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(n, parts): how much of each part is white where the camera sees it, and how much of it is in the picture."""
    h, w = seen_in["floor"].shape
    at = project(cams, POINTS[::every], w, h)
    ok = np.isfinite(at).all(axis=2)
    px = np.where(ok[..., None], at, -9).clip(-9, 1e5).round().astype(int)
    ok &= (px >= 0).all(axis=2) & (px[..., 0] < w) & (px[..., 1] < h)
    x, y = px[..., 0].clip(0, w - 1), px[..., 1].clip(0, h - 1)
    got, seen = [], []
    for part, a, b in zip(PARTS.values(), -(-CUTS // every), -(-CUTS[1:] // every)):
        inside = ok[:, a:b]
        heat = np.where(inside, seen_in[part.where][y[:, a:b], x[:, a:b]], 0)
        n = inside.sum(axis=1)
        got.append(heat.sum(axis=1) / np.maximum(n, 1))
        seen.append(n / (b - a))
    return np.stack(got, axis=1), np.stack(seen, axis=1)


WANTED = np.array([p.wanted for p in PARTS.values()])


def _worth(cams: np.ndarray, seen_in: dict, every: int = 1) -> np.ndarray:
    got, seen = _shares(cams, seen_in, every)
    worth = (got * seen * WANTED).sum(axis=1)
    # both service lines and the net are in the picture of anyone who films a match
    worth -= 1.5 * np.clip(0.75 - seen[:, [0, 1, 4]], 0, 1).sum(axis=1)
    return np.where(np.isfinite(worth), worth, -9)


def _evolve(crowd: np.ndarray, seen_in: dict, rounds: int, rng, every: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Differential evolution: each camera tries a step between others, and keeps it when it explains the picture better."""
    n, d = crowd.shape
    worth = _worth(crowd, seen_in, every)
    for _ in range(rounds):
        a, b = rng.integers(0, n, (2, n))
        best = crowd[np.argsort(-worth)[: max(4, n // 10)]]
        lead = best[rng.integers(0, len(best), n)]
        step = rng.uniform(0.4, 0.9, (n, 1))
        new = crowd + step * (lead - crowd) + step * (crowd[a] - crowd[b])
        keep = rng.random((n, d)) > 0.85
        new = np.where(keep, crowd, new)
        new = np.where((new < LOW) | (new > HIGH), crowd + 0.5 * (np.clip(new, LOW, HIGH) - crowd), new)
        w = _worth(new, seen_in, every)
        better = w > worth
        crowd, worth = np.where(better[:, None], new, crowd), np.where(better, w, worth)
    return crowd, worth


def _peaks(strength: np.ndarray, n: int, apart: int) -> np.ndarray:
    """The places of the `n` strongest peaks, at least `apart` from each other."""
    left, out = strength.astype(float).copy(), []
    while len(out) < n and left.max() > 0.05:
        k = int(left.argmax())
        out.append(k)
        left[max(0, k - apart) : k + apart + 1] = 0
    return np.array(out, int)


def _aim(y, z, v_near, v_far):
    """The tilt and the zoom that put the near and the far line at these heights of the picture, from (y, z)."""
    a, b = z / (NEAR - y), z / (FAR - y)  # how steeply each is looked down on
    # tan(near - tilt) / tan(far - tilt) = v_near / v_far, in tan(tilt)
    p, q, r = v_near * a - v_far * b, (v_far - v_near) * (a * b - 1), v_far * a - v_near * b
    root = np.sqrt(np.maximum(q * q - 4 * p * r, 0))
    best = np.full(np.shape(a), np.nan), np.full(np.shape(a), np.nan)
    for sign in (-1, 1):
        t = (-q + sign * root) / np.where(np.abs(2 * p) < 1e-9, 1e-9, 2 * p)
        near, far = (a - t) / (1 + a * t), (b - t) / (1 + b * t)
        zoom = np.where(np.abs(near) > np.abs(far), v_near / near, v_far / far)
        ok = (t > np.tan(LOW[4])) & (t < np.tan(HIGH[4])) & (zoom > np.exp(LOW[6])) & (zoom < np.exp(HIGH[6]))
        best = np.where(ok, np.arctan(t), best[0]), np.where(ok, zoom, best[1])
    return best


def _further(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The same lines seen from other places: nearer or further with another zoom, higher or lower. Two cameras can
    agree on the lines across the picture and not on how wide the court is."""
    w, h = size
    at = project(cam[None], np.array([[MID, NEAR, 0], [MID, FAR, 0], [MID, NET_Y, 0]], float), w, h)[0]
    if not np.isfinite(at).all():
        return cam[None]
    v_near, v_far = (at[:2, 1] - h / 2) / w
    y, z = (g.ravel() for g in np.meshgrid(np.linspace(LOW[1], HIGH[1], 56), np.linspace(LOW[2], HIGH[2], 64)))
    with np.errstate(invalid="ignore", divide="ignore"):
        tilt, zoom = _aim(y, z, v_near, v_far)
        pan = np.arctan2(MID - cam[0], NET_Y - y) - np.arctan2((at[2, 0] - w / 2) / w, zoom)
    ok = np.isfinite(zoom)
    out = np.repeat(cam[None], int(ok.sum()), axis=0)
    out[:, 1], out[:, 2], out[:, 3], out[:, 4], out[:, 6] = y[ok], z[ok], pan[ok], tilt[ok], np.log(zoom[ok])
    out[:, 7] = 0
    return np.clip(np.r_[cam[None], out], LOW, HIGH)


def _seeds(seen_in: dict, n: int, rng, close: float) -> tuple[np.ndarray, np.ndarray]:
    """Cameras to start from: at random places, turned and zoomed so that the two service lines fall on two of the
    lines seen across the picture, the line between them on one of those seen up it, and high enough for the band of
    the net to be where one is seen. With each, the number of the lines it was put on (0: none)."""
    h, w = seen_in["floor"].shape
    cams = rng.uniform(LOW, HIGH, (n, len(LOW)))
    cams[:, 1] = HIGH[1] - (HIGH[1] - LOW[1]) * rng.random(n) ** close  # above 1: most stand close to the glass,
    cams[:, 0] = MID + (cams[:, 0] - MID) * rng.random(n)  # in the middle,
    cams[:, 7] *= rng.random(n)  # and most lenses bend little
    cols = _peaks(seen_in["up"][int(0.4 * h) :].mean(axis=0), 4, w // 60)
    if not len(cols):
        return cams, np.zeros(n, int)
    col = cols[rng.integers(0, len(cols), n)]
    near, far, bands = np.full(n, np.nan), np.full(n, np.nan), np.zeros((n, h))
    for c in cols:
        beside = slice(max(0, c - w // 5), c + w // 5)
        rows = _peaks(cv2.dilate(seen_in["across"][:, beside], np.ones((5, 1), np.uint8)).mean(axis=1), 11, h // 60)
        here = np.flatnonzero(col == c)
        bands[here] = cv2.dilate(seen_in["band"][:, beside], np.ones((5, 1), np.uint8)).mean(axis=1)
        if len(rows) > 1:
            far[here], near[here] = np.sort(rows[rng.integers(0, len(rows), (len(here), 2))], axis=1).T
    apart = near > far + h / 30
    v = ((near - h / 2) / w)[:, None], ((far - h / 2) / w)[:, None]
    x, y = cams[:, 0], cams[:, 1]
    z = rng.uniform(LOW[2], HIGH[2], (n, 24))
    with np.errstate(invalid="ignore", divide="ignore"):
        tilt, zoom = _aim(y[:, None], z, *v)
        top = h / 2 + w * zoom * np.tan(np.arctan2(z - NET_CENTRE_H, NET_Y - y[:, None]) - tilt)
        inside = np.isfinite(top) & (top >= 0) & (top < h)
    k = np.arange(n)
    seen = np.where(inside, bands[k[:, None], np.where(inside, top, 0).astype(int)], -1)
    pick = seen.argmax(axis=1)
    ok = apart & (seen[k, pick] >= 0)
    z, tilt, zoom = z[k, pick], tilt[k, pick], zoom[k, pick]
    pan = np.arctan2(MID - x, NET_Y - y) - np.arctan2((col - w / 2) / w, zoom)
    ok &= (pan > LOW[3]) & (pan < HIGH[3])
    for i, value in ((2, z), (3, pan), (4, tilt), (6, np.log(np.where(ok, zoom, 1)))):
        cams[ok, i] = value[ok]
    cams[ok, 5] *= 0.4
    return cams, np.where(ok, (np.nan_to_num(near) * h + np.nan_to_num(far)) * w + col, 0).astype(int)


@dataclass
class Found:
    marks: np.ndarray  # (4, 2) picture pixels: the ends of the service lines
    parts: dict[str, float]  # how much of each part is plainly white
    camera: np.ndarray


def _search(seen_in: dict, wide: list[dict], rng, close: float, refined: int) -> tuple[np.ndarray, float] | None:
    """The camera that explains the picture best, and how well."""
    h, w = seen_in["floor"].shape
    seeds, lines = _seeds(seen_in, SEEDS, rng, close)
    worth = np.concatenate([_worth(part, wide[0], every=4) for part in np.array_split(seeds, SEEDS // 2000)])
    order = np.argsort(-worth)
    # one group for each choice of lines, the most promising first: they do not all fall for the same reflection
    groups = [order[lines[order] == k][:CROWD] for k in dict.fromkeys(lines[order[:4000]].tolist())]
    crowds = []
    for group in [g for g in groups if len(g) >= 12][:GROUPS]:
        crowd = seeds[np.resize(group, CROWD)]
        crowd = np.clip(crowd + rng.normal(0, 0.01, crowd.shape) * (HIGH - LOW), LOW, HIGH)
        for felt, rounds in zip(wide[:2], (50, 40)):
            crowd, worth = _evolve(crowd, felt, rounds, rng, every=2)
        crowds.append((float(worth.max()), crowd[worth.argmax()]))
    best = None
    for _, lead in sorted(crowds, key=lambda c: -c[0])[:refined]:
        others = _further(lead, (w, h))
        others = others[np.argsort(-_worth(others, wide[1]))[: 2 * CROWD]]
        others, worth = _evolve(np.resize(others, (2 * CROWD, len(LOW))), wide[1], 40, rng, every=2)
        lead = max(lead, others[worth.argmax()], key=lambda c: _worth(c[None], wide[1])[0])
        for felt, spread in ((wide[1], 0.05), (wide[2], 0.015)):  # what is left is to put it exactly in place
            near = np.clip(lead + rng.normal(0, spread, (2 * CROWD, len(LOW))) * (HIGH - LOW), LOW, HIGH)
            near[0] = lead
            near, worth = _evolve(near, felt, 60, rng)
            lead = near[worth.argmax()]
        if best is None or worth.max() > best[1]:
            best = lead, float(worth.max())
    return best


def find(img: np.ndarray) -> Found | None:
    """The court of a picture, sure or not."""
    k = VIEW / img.shape[1]
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    h, w = small.shape[:2]
    seen_in = maps(small)
    if not seen_in["floor"].any():
        return None
    wide = [
        {
            name: m if name == "floor" else _wide(m, reach // 2 if name == "edge" else reach)
            for name, m in seen_in.items()
        }
        for reach in (10, 5, 2)
    ]
    rng = np.random.default_rng(0)  # the same picture always gives the same court
    best = None
    # looked for a second time when the first court is not believed: from anywhere behind the glass, and further on
    for close, refined in ((1.5, 3), (0.7, 6)):
        got = _search(seen_in, wide, rng, close, refined)
        if got is None:
            return None
        if best is None or got[1] > best[1]:
            best = got
        parts = dict(zip(PARTS, _shares(best[0][None], wide[2])[0][0].tolist()))
        if parts["sides"] >= LIKELY:
            break
    marks = project(best[0][None], MARKS, w, h)[0]
    return Found(marks / k, parts, best[0]) if np.isfinite(marks).all() else None


# how far to believe a court: where its walls stand is what a false one never has right (a reflection has the lines too)
SURE, LIKELY = 0.93, 0.86


def propose(img: np.ndarray) -> dict | None:
    """The court to propose for this picture, as table tennis does with its table (find_table.py), or None when none
    is believed: the ends of its service lines, in the order they are clicked (padel/anchors.py)."""
    got = find(img)
    if got is None:
        return None
    p = got.parts
    h, w = img.shape[:2]
    out = (got.marks < -0.03 * w) | (got.marks > np.array([1.03 * w, 1.03 * h]))
    if p["sides"] < LIKELY or min(p["near"], p["middle"], p["net"]) < 0.5 or out.any():
        return None
    edges = float(min(p["sides"], (p["near"] + p["far"] + p["middle"] + p["net"]) / 4))
    return {
        "corners": np.clip(got.marks, 0, [w - 1, h - 1]).round(1).tolist(),
        "how": "lines",
        "error_px": None,
        "confidence": "high" if p["sides"] >= SURE and edges >= 0.8 else "medium",
        "edges": round(edges, 3),
    }
