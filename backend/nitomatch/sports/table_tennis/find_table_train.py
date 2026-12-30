"""Teaches the table finder (find_table.py) tables and angles that television does not show.

The published weights know tables filmed high, from behind an end. Clubs film from the side, low, close, tables of any
colour, in any hall. Tables are drawn here from any such place: the camera is drawn at random in 3D, the table with its
thickness, legs, lines and net is put in the picture through it, over a photo without a table, and partly hidden by
people. A quarter of the pictures are real photos with the corners placed by hand (table_photos.json, the ones kept for
settings, never those kept to check), turned, cut and recoloured.

    python -m nitomatch.sports.table_tennis.find_table_train --start model.pt --out table.pt
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .find_table import FAR, FLAT, HIGH, MEAN, PLACES, STD, VIEW, _homographies, _poses
from .find_table_check import FOLDER, LISTED, fetch
from .table import FLOOR_Z, LENGTH, NET_H, NET_Y, POST_OUT, WIDTH

W, L = WIDTH, LENGTH
SIZE = VIEW  # half of the network's first pictures: four times quicker, and a table that fills it is large enough
SPREAD = 4.0  # pixels: the width of a hot spot
STEPS, BATCH, RATE = 5000, 8, 6e-4
REAL = 0.25


class Drawing:
    """A camera and the picture drawn through it, twice as large as wanted (smoothed by the reduction)."""

    def __init__(self, r: np.random.Generator, img: np.ndarray):
        self.r, self.img = r, img
        self.h, self.w = img.shape[:2]
        while True:  # a possible camera that sees most of the table
            high = float(np.exp(r.uniform(np.log(0.2), np.log(3.0))))
            far = float(np.exp(r.uniform(np.log(2.4), np.log(11))))
            side = r.uniform(-np.pi / 2, np.pi / 2)  # 0: behind end 0, the nearest one
            eye = np.array([W / 2 + far * np.sin(side), NET_Y - far * np.cos(side), high])
            aim = np.array([W / 2, NET_Y, 0]) + r.normal(0, 0.35, 3)
            ahead = (aim - eye) / np.linalg.norm(aim - eye)
            right = np.cross(ahead, [0, 0, 1.0])
            right /= np.linalg.norm(right)
            down = np.cross(ahead, right)
            lean = r.normal(0, 0.04)
            right, down = np.cos(lean) * right + np.sin(lean) * down, np.cos(lean) * down - np.sin(lean) * right
            self.eye, self.turn = eye, np.stack([right, down, ahead])
            share = r.uniform(0.3, 1.1)  # of the picture's width that the table fills
            self.f, self.mid = 1.0, np.zeros(2)
            corners = self.at(PLACES[[0, 1, 5, 4]])
            if corners is None:
                continue
            self.f = share * self.w / np.ptp(corners[:, 0])
            c = self.f * corners
            self.mid = (
                np.array([self.w, self.h]) / 2 - (c.max(0) + c.min(0)) / 2 + r.normal(0, 0.09, 2) * [self.w, self.h]
            )
            c = self.at(PLACES[[0, 1, 5, 4]])
            inside = ((c > 0) & (c < [self.w, self.h])).all(axis=1).sum()
            if inside >= 3 and np.ptp(c[:, 1]) > 0.02 * self.h and HIGH[0] < high < HIGH[1] and FAR[0] < far < FAR[1]:
                return

    def at(self, points) -> np.ndarray | None:
        p = (np.asarray(points, float) - self.eye) @ self.turn.T
        return None if p[:, 2].min() < 0.15 else self.f * p[:, :2] / p[:, 2:] + self.mid

    def fill(self, points, colour, alpha: float = 1.0) -> None:
        p = self.at(points)
        if p is None or np.abs(p).max() > 2e4:
            return
        over = self.img.copy() if alpha < 1 else self.img
        cv2.fillPoly(over, [np.round(p * 16).astype(np.int32)], tuple(map(float, colour)), cv2.LINE_AA, 4)
        if alpha < 1:
            cv2.addWeighted(over, alpha, self.img, 1 - alpha, 0, self.img)

    def bar(self, a, b, thick: float, colour) -> None:
        """A line in space, `thick` metres."""
        p = self.at([a, b])
        if p is None or np.abs(p).max() > 2e4:
            return
        away = np.linalg.norm((np.asarray(a, float) + b) / 2 - self.eye)
        px = max(1, int(round(self.f * thick / away)))
        cv2.line(self.img, *(tuple(map(int, q)) for q in p), tuple(map(float, colour)), px, cv2.LINE_AA)


def _colour(r, low=0, high=255) -> np.ndarray:
    return r.uniform(low, high, 3)


def _surface(r) -> np.ndarray:
    """BGR: mostly blue, green, grey, black; sometimes anything (parks, homes)."""
    hue = {0: (105, 122), 1: (55, 95), 2: (0, 180), 3: (0, 180)}[int(r.choice(4, p=[0.42, 0.25, 0.23, 0.1]))]
    sat = r.uniform(90, 255) if hue != (0, 180) or r.random() < 0.3 else r.uniform(0, 50)
    hsv = np.uint8([[[r.uniform(*hue), sat, np.clip(r.normal(125, 60), 20, 245)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(float)


def _table(d: Drawing, r, shift=(0.0, 0.0)) -> bool:
    """Draws one table; whether its net goes past the sidelines (a park's stops there)."""
    s = np.array([*shift, 0.0])
    rect = lambda x0, y0, x1, y1, z=0.0: np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]) + s  # noqa: E731
    d.fill(rect(-0.1, -0.1, W + 0.1, L + 0.1, FLOOR_Z), _colour(r, 0, 60), r.uniform(0.1, 0.5))  # its shadow
    legs = _colour(r, 0, 220) if r.random() < 0.4 else np.full(3, r.uniform(0, 230))
    inset, stout = r.uniform(0.05, 0.5), r.uniform(0.03, 0.09) if r.random() < 0.8 else r.uniform(0.1, 0.35)
    ys = [inset, L - inset] if r.random() < 0.5 else [inset, NET_Y - 0.25, NET_Y + 0.25, L - inset]
    for y in ys:
        for x in (0.12, W - 0.12):
            d.bar(s + [x, y, 0], s + [x + r.normal(0, 0.04), y, FLOOR_Z], stout, legs)
        if r.random() < 0.5:
            z = r.uniform(FLOOR_Z, -0.1)
            d.bar(s + [0.12, y, z], s + [W - 0.12, y, z], 0.04, legs)
    thick = r.uniform(0.02, 0.09)
    skirt = np.full(3, r.choice([r.uniform(0, 60), r.uniform(150, 255)])) if r.random() < 0.8 else _colour(r)
    c = rect(0, 0, W, L)
    order = sorted(range(4), key=lambda k: -np.linalg.norm((c[k] + c[k - 1]) / 2 - d.eye))
    for k in order:
        d.fill([c[k], c[k - 1], c[k - 1] - [0, 0, thick], c[k] - [0, 0, thick]], skirt * r.uniform(0.7, 1.0))
    top = _surface(r)
    lined = r.random() < 0.88
    white = np.full(3, r.uniform(190, 255))
    d.fill(c, white if lined else top)
    b = r.uniform(0.015, 0.03) if lined else 0.0
    d.fill(rect(b, b, W - b, L - b), top)
    for _ in range(r.integers(0, 4)):  # the light of a window or a lamp, a stain, leaves
        x, y, a = r.uniform(0, W), r.uniform(0, L), r.uniform(0.1, 0.9)
        x0, x1, y0, y1 = max(0, x - a), min(W, x + a), max(0, y - a), min(L, y + a)
        d.fill(
            rect(x0, y0, x1, y1),
            top * r.uniform(0.6, 1) + (0 if r.random() < 0.4 else r.uniform(0, 110)),
            r.uniform(0.15, 0.7),
        )
    if r.random() < 0.85:
        d.fill(rect(W / 2 - 0.004, 0, W / 2 + 0.004, L), white, r.uniform(0.5, 1))
    if r.random() < 0.06:  # no net: put away
        return False
    out = POST_OUT if r.random() < 0.75 else r.uniform(0, 0.05)
    net = lambda x0, x1, z0, z1: np.array([[x0, NET_Y, z0], [x1, NET_Y, z0], [x1, NET_Y, z1], [x0, NET_Y, z1]]) + s  # noqa: E731
    cloth = np.full(3, r.choice([r.uniform(0, 70), r.uniform(120, 255)])) if r.random() < 0.8 else _colour(r)
    d.fill(net(-out, W + out, 0.005, NET_H), cloth, r.uniform(0.25, 0.75) if r.random() < 0.7 else 1.0)
    if r.random() < 0.8:
        d.fill(net(-out, W + out, NET_H - 0.015, NET_H), np.full(3, r.uniform(180, 255)))
    if out > 0.1:
        for x in (-out, W + out):
            d.bar(s + [x, NET_Y, -0.03], s + [x, NET_Y, NET_H + 0.01], 0.02, np.full(3, r.uniform(0, 90)))
    return out > 0.1


def _person(d: Drawing, r) -> None:
    """Someone near an end, or between the camera and the table: a head, a body, limbs."""
    end = r.choice([-1, 1])
    at = np.array([W / 2 + r.normal(0, 0.8), NET_Y + end * (NET_Y + r.uniform(0.15, 1.6)), FLOOR_Z])
    if r.random() < 0.2:
        at[:2] = d.eye[:2] + (np.array([W / 2, NET_Y]) - d.eye[:2]) * r.uniform(0.35, 0.8) + r.normal(0, 0.6, 2)
    skin, shirt, short = r.uniform(60, 220) * np.array([0.7, 0.85, 1.0]), _colour(r), _colour(r, 0, 120)
    lean = r.normal(0, 0.25, 2)
    hip, neck = at + [0, 0, 0.9], at + [*lean, 1.42]
    for k in (-1, 1):
        d.bar(at + [0.22 * k, 0, 0], hip + [0.1 * k, 0, 0], 0.12, skin)
        d.bar(at + [0.16 * k, 0, 0.5], hip + [0.1 * k, 0, 0], 0.2, short)
        d.bar(neck + [0.2 * k, 0, -0.05], neck + [*r.normal(0, 0.35, 2), r.uniform(-0.6, 0.1)], 0.09, skin)
    d.bar(hip, neck, 0.42, shirt)
    d.bar(neck + [0, 0, 0.12], neck + [0, 0, 0.2], 0.2, skin)


def _scene(r, img: np.ndarray) -> None:
    """Lines on the floor and boards around the court, over the photo: what is most like a table's edge in a hall."""
    h, w = img.shape[:2]
    for _ in range(r.integers(0, 7)):
        a, b = r.uniform([-0.2 * w, 0.35 * h], [1.2 * w, h]), r.uniform([-0.2 * w, 0.35 * h], [1.2 * w, h])
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), tuple(_colour(r)), int(r.integers(1, 9)), cv2.LINE_AA)
    for _ in range(r.integers(0, 4)):
        x, y, a, b = r.uniform(0, w), r.uniform(0.3 * h, 0.8 * h), r.uniform(60, 500), r.uniform(20, 120)
        t = r.normal(0, 0.15) * a
        cv2.fillPoly(
            img,
            [np.int32([[x, y], [x + a, y + t], [x + a, y + t + b], [x, y + b]])],
            tuple(_colour(r, 0, 200)),
            cv2.LINE_AA,
        )


def _camera_wear(r, img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32)
    x = x * r.uniform(0.6, 1.35) * r.uniform(0.9, 1.1, 3) + r.uniform(-25, 25)
    if r.random() < 0.08:
        x = np.repeat(cv2.cvtColor(np.clip(x, 0, 255).astype(np.float32), cv2.COLOR_BGR2GRAY)[..., None], 3, axis=2)
    if r.random() < 0.4:
        x = cv2.GaussianBlur(x, (0, 0), r.uniform(0.3, 1.5))
    x = np.clip(x + r.normal(0, r.uniform(0, 9), x.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(35, 95))])[1], 1)


def _backdrop(r, photo: np.ndarray, size) -> np.ndarray:
    h, w = photo.shape[:2]
    a = r.uniform(0.5, 1.0) * min(w / size[0], h / size[1])
    cw, ch = int(size[0] * a), int(size[1] * a)
    x, y = int(r.integers(0, w - cw + 1)), int(r.integers(0, h - ch + 1))
    out = cv2.resize(photo[y : y + ch, x : x + cw], size, interpolation=cv2.INTER_LINEAR)
    return out[:, ::-1].copy() if r.random() < 0.5 else out


def drawn(r, backdrops) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(picture, the thirteen places (13, 2), which of them count)."""
    big = (2 * SIZE[0], 2 * SIZE[1])
    img = _backdrop(r, backdrops[int(r.integers(len(backdrops)))], big)
    _scene(r, img)
    if r.random() < 0.07:  # no table at all
        return (
            _camera_wear(r, cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)),
            np.full((13, 2), -99.0),
            np.ones(13),
        )
    d = Drawing(r, img)
    if r.random() < 0.6:
        d.fill(
            [[-9, -9, FLOOR_Z], [9, -9, FLOOR_Z], [9, 14, FLOOR_Z], [-9, 14, FLOOR_Z]], _colour(r), r.uniform(0.4, 1)
        )
    if r.random() < 0.3:  # the next table, further away
        away = -np.sign(d.eye[0] - W / 2) * r.uniform(2.6, 5)
        _table(d, r, (away, r.normal(0, 1.5)) if abs(d.eye[0] - W / 2) > 1 else (r.normal(0, 1.5), r.uniform(4, 6)))
    posts = _table(d, r)
    for _ in range(r.integers(0, 4)):
        _person(d, r)
    places = d.at(PLACES) / 2
    counts = np.ones(13)
    if not posts:  # the ends of a net that stops at the sidelines are not where the laws put them
        counts[[6, 7, 9, 10]] = 0
    return _camera_wear(r, cv2.resize(d.img, SIZE, interpolation=cv2.INTER_AREA)), places, counts


def real(r, photos) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img, places, counts = photos[int(r.integers(len(photos)))]
    low, high = places[[0, 1, 5, 4]].min(0), places[[0, 1, 5, 4]].max(0)
    s = r.uniform(0.35, 1.05) * SIZE[0] / max(high[0] - low[0], (high[1] - low[1]) * 1.4)
    a = r.normal(0, 0.06)
    m = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a) + r.normal(0, 0.05), np.cos(a) * r.uniform(0.85, 1.15)]])
    flip = r.random() < 0.5
    if flip:
        m[:, 0] *= -1
    t = np.array(SIZE) / 2 - m @ ((low + high) / 2) + r.normal(0, 0.08, 2) * SIZE
    src = cv2.GaussianBlur(img, (0, 0), 0.4 / s) if s < 0.6 else img
    view = cv2.warpAffine(src, np.c_[m, t], SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    places = places @ m.T + t
    if flip:  # left is right in a mirror
        order = [1, 0, 3, 2, 5, 4, 7, 6, 8, 10, 9, 11, 12]
        places, counts = places[order], counts[order]
    return _camera_wear(r, view), places, counts


def photos_of(folder: Path) -> list:
    """The photos kept for settings, with their thirteen places worked out from the four corners."""
    from .camera import orient

    out = []
    images = fetch("photos", folder)
    for p in LISTED["photos"]:
        if p["set"] != "settings" or p["id"] not in images:
            continue
        img = images[p["id"]]
        h, w = img.shape[:2]
        c = orient(np.array(p["corners"]) * [w, h], w, h, img)
        flat = _homographies(PLACES[None, [0, 1, 5, 4], :2], c[None])
        cam, _ = _poses(flat, (w / 2, h / 2), max(w, h))
        seen = np.c_[PLACES, np.ones(13)] @ cam[0].T
        seen[FLAT] = np.c_[PLACES[FLAT, :2], np.ones(len(FLAT))] @ flat[0].T
        counts = np.ones(13)
        counts[[6, 7, 9, 10]] = 0  # the nets of parks stop at the sidelines
        out.append((img, seen[:, :2] / seen[:, 2:], counts))
    return out


_POOL: dict = {}


def _start(backgrounds: str, photos: str, listed: str) -> None:
    cv2.setNumThreads(1)
    files = sorted(Path(backgrounds).glob("*.jpg"))
    _POOL["back"] = [
        p for i, f in enumerate(files) if i % 4 and (p := cv2.imread(str(f))) is not None
    ]  # 1 of 4 to check
    _POOL["real"] = photos_of(Path(photos), Path(listed))


def batch(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    got = [real(r, _POOL["real"]) if r.random() < REAL else drawn(r, _POOL["back"]) for _ in range(BATCH)]
    return tuple(np.stack([g[k] for g in got]) for k in range(3))


def main() -> None:
    import torch

    from nitobad.device import current
    from nitobad.wasb_net import build

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--start", type=Path, required=True, help="the published weights the training starts from")
    a.add_argument("--photos", type=Path, default=FOLDER)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--steps", type=int, default=STEPS)
    a.add_argument("--workers", type=int, default=3)
    o = a.parse_args()
    device = current().spec
    net = build(frames_in=1, heat_maps=13)
    state = torch.load(o.start, map_location="cpu", weights_only=True)["model_state_dict"]
    net.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    net.to(device).train()
    steady = {k: v.detach().clone() for k, v in net.state_dict().items()}  # the average of the last steps: calmer
    opt = torch.optim.AdamW(net.parameters(), RATE, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, RATE, total_steps=o.steps, pct_start=0.08)
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) * 255 for v in (MEAN, STD))
    ys, xs = torch.meshgrid(torch.arange(SIZE[1], device=device), torch.arange(SIZE[0], device=device), indexing="ij")
    began, lost = time.time(), []
    with ProcessPoolExecutor(
        o.workers, initializer=_start, initargs=(str(o.backgrounds), str(o.photos), str(o.listed))
    ) as pool:
        waiting = [pool.submit(batch, k) for k in range(8)]
        for step in range(o.steps):
            img, at, counts = waiting.pop(0).result()
            waiting.append(pool.submit(batch, step + 8))
            x = (torch.from_numpy(img).to(device).permute(0, 3, 1, 2).float() - mean) / std
            at = torch.from_numpy(at).float().to(device)[..., None, None]
            want = torch.exp(-((xs - at[:, :, 0]) ** 2 + (ys - at[:, :, 1]) ** 2) / (2 * SPREAD**2))
            weight = torch.from_numpy(counts).float().to(device)[..., None, None] * (1 + 40 * want)
            loss = (weight * (net(x)[0] - want) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    steady[k].lerp_(v, 0.005) if v.is_floating_point() else steady[k].copy_(v)
            lost.append(loss.detach())
            if step % 100 == 99:
                print(f"{step + 1}: {torch.stack(lost).mean().item():.5f}, {time.time() - began:.0f} s", flush=True)
                lost = []
            if step % 1000 == 999 or step == o.steps - 1:
                torch.save({"model_state_dict": {k: v.cpu() for k, v in steady.items()}}, o.out)


if __name__ == "__main__":
    main()
