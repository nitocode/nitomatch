"""Teaches the reader of the umpire's board (`board.py`), on drawn numbers only.

    python -m nitomatch.sports.table_tennis.board_train [board.npz]

No video is needed: the numbers 0 to 20 are drawn in the kind of fonts boards use and as seven segments, light on dark
(`board.py` turns the others), leaning, narrow, blurred, small, compressed, with what stands around them on a board. What
is not a number (letters, bars, edges, half a number) is taught as such. A few minutes on the processor.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from nitobad.config import MODELS_DIR

from .board import MOST, NONE, PATCH, WEIGHTS, net

LETTERS = "ABCDEFGHIJKLMNPQRSTUVWXYZabcdefhkmnrstuvwxyz%&#=+/<>?"
SEGMENTS = ("abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgedc", "abc", "abcdefg", "abcdfg")
LINES = {"a": (0, 0, 1, 0), "b": (1, 0, 1, 1), "c": (1, 1, 1, 2), "d": (0, 2, 1, 2), "e": (0, 1, 0, 2),
         "f": (0, 0, 0, 1), "g": (0, 1, 1, 1)}  # fmt: skip
TALL = 80  # a number is drawn this tall, then made small


# What a score board is written in: heavy, narrow figures without serifs on the cards that are turned, wider ones of the
# Helvetica kind on some. All free (SIL Open Font License 1.1), from github.com/google/fonts at a fixed revision; the
# value is the axis that varies and how far. The lit boards are drawn by `segments`.
FONTS_URL = "https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/"
FONTS = {
    "oswald/Oswald[wght].ttf": (400, 700),
    "bebasneue/BebasNeue-Regular.ttf": None,
    "anton/Anton-Regular.ttf": None,
    "archivonarrow/ArchivoNarrow[wght].ttf": (500, 700),
    "robotocondensed/RobotoCondensed[wght].ttf": (500, 900),
    "barlowcondensed/BarlowCondensed-Bold.ttf": None,
    "leaguegothic/LeagueGothic[wdth].ttf": (85, 100),
    "fjallaone/FjallaOne-Regular.ttf": None,
    "sairacondensed/SairaCondensed-Bold.ttf": None,
    "arimo/Arimo[wght].ttf": (500, 700),
    "archivoblack/ArchivoBlack-Regular.ttf": None,
    "overpass/Overpass[wght].ttf": (600, 900),
}
KEPT = Path(os.environ.get("NITOMATCH_FONTS_DIR") or MODELS_DIR / "table-tennis-board" / "fonts")


def fetch() -> None:
    """The fonts, on the first training only: neither the application nor its model holds them."""
    KEPT.mkdir(parents=True, exist_ok=True)
    for name in FONTS:
        to = KEPT / name.split("/")[1]
        if not to.exists():
            with urllib.request.urlopen(FONTS_URL + quote(name), timeout=60) as r:
                to.write_bytes(r.read())


@lru_cache(1)
def fonts() -> list[tuple[str, int]]:
    """Each font, as many times whatever its number of weights: (file, value of its axis, 0 without one)."""
    out = []
    for name, axis in FONTS.items():
        for k in range(4):
            out.append((str(KEPT / name.split("/")[1]), round(axis[0] + (axis[1] - axis[0]) * k / 3) if axis else 0))
    return out


@lru_cache(8000)
def written(text: str, font: tuple[str, int]) -> np.ndarray:
    """`text` in white on black, cut at its edges."""
    from PIL import Image, ImageDraw, ImageFont

    f = ImageFont.truetype(font[0], 100)
    if font[1]:
        f.set_variation_by_axes([font[1]])
    x0, y0, x1, y1 = f.getbbox(text)
    im = Image.new("L", (int(x1 - x0) + 8, int(y1 - y0) + 8))
    ImageDraw.Draw(im).text((4 - x0, 4 - y0), text, font=f, fill=255)
    a = np.asarray(im)
    ys, xs = np.nonzero(a > 60)
    return a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if len(ys) else np.zeros((60, 30), np.uint8)


def segments(text: str, rng) -> np.ndarray:
    """`text` as a lit display shows it."""
    w, h, thick = int(rng.integers(34, 52)), TALL, int(rng.integers(6, 15))
    gap = int(rng.integers(8, 24))
    im = np.zeros((h + 2 * thick, len(text) * (w + gap + thick) + thick), np.uint8)
    for i, ch in enumerate(text):
        x = thick + i * (w + gap + thick)
        for s in SEGMENTS[int(ch)]:
            x0, y0, x1, y1 = LINES[s]
            trim = thick // 2 + 1
            a = np.array([x + x0 * w, thick + y0 * h // 2])
            b = np.array([x + x1 * w, thick + y1 * h // 2])
            d = np.sign(b - a) * trim
            cv2.line(im, tuple(map(int, a + d)), tuple(map(int, b - d)), 255, thick)
    ys, xs = np.nonzero(im)
    return im[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def scene(rng) -> np.ndarray:
    """What is around a board: edges of furniture and clothes, folds, wood."""
    H, W = PATCH[0] * 4, PATCH[1] * 4
    im = np.full((H, W), rng.uniform(0, 255), np.float32)
    for _ in range(int(rng.integers(0, 6))):
        mid = rng.uniform(-0.2, 1.2, 2) * (W, H)
        far = rng.uniform(0.1, 1.0, (int(rng.integers(3, 7)), 1)) * W
        turn = np.sort(rng.uniform(0, 2 * np.pi, len(far)))
        shape = (mid + far * np.c_[np.cos(turn), np.sin(turn)]).astype(np.int32)
        cv2.fillPoly(im, [shape], float(rng.uniform(0, 255)), lineType=cv2.LINE_AA)
    for _ in range(int(rng.integers(0, 4))):  # coarse, then fine
        k = int(rng.integers(2, 24))
        grain = rng.normal(0, rng.uniform(1, 25), (max(2, H // k), max(2, W // int(rng.integers(2, 24))))).astype(
            np.float32
        )
        im += cv2.resize(grain, (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(np.clip(im, 0, 255), (0, 0), rng.uniform(0.5, 9))


def sample(rng) -> tuple[np.ndarray, int]:
    """A patch as `board.cut` makes it, and the number it shows (NONE: no number)."""
    if rng.random() < 0.25:
        return filmed(scene(rng), PATCH[0] * 4 * 0.68, rng), NONE
    kinds = fonts()
    label = int(rng.integers(0, MOST + 1)) if rng.random() < 0.8 else NONE
    font = kinds[int(rng.integers(len(kinds)))]
    if label != NONE:
        text = f"{label:02d}" if label < 10 and rng.random() < 0.06 else str(label)
        glyph = segments(text, rng) if rng.random() < 0.15 else written(text, font)
    else:
        kind = rng.random()
        if kind < 0.45:
            glyph = written("".join(rng.choice(list(LETTERS), int(rng.integers(1, 4)))), font)
        elif kind < 0.75:  # a piece of a number, or one with a hand over it
            glyph = written(str(rng.integers(0, 21)), font).copy()
            h, w = glyph.shape
            share = rng.uniform(0.4, 0.7)
            side = int(rng.integers(4))
            if side == 0:
                glyph = glyph[: int(h * (1 - share)) + 2]
            elif side == 1:
                glyph = glyph[int(h * share) :]
            elif side == 2:
                glyph[:, : int(w * share)] = rng.integers(0, 256)
            else:
                glyph[int(h * (1 - share)) :] = rng.integers(0, 256)
        else:
            glyph = np.zeros((TALL, int(rng.integers(20, 110))), np.uint8)
            for _ in range(int(rng.integers(1, 5))):
                a, b = rng.integers(0, (glyph.shape[1], TALL), (2, 2))
                cv2.line(
                    glyph, tuple(map(int, a)), tuple(map(int, b)), int(rng.integers(90, 256)), int(rng.integers(3, 30))
                )
    squeeze = rng.uniform(0.5, 1.1) if glyph.shape[1] > 0.45 * glyph.shape[0] else rng.uniform(0.8, 1.2)
    k = TALL / glyph.shape[0]
    glyph = cv2.resize(glyph, (max(6, int(glyph.shape[1] * k * squeeze)), TALL), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.3:
        size = int(rng.integers(2, 6))
        glyph = (cv2.dilate if rng.random() < 0.5 else cv2.erode)(glyph, np.ones((size, size), np.uint8))
    H, W = PATCH[0] * 4, PATCH[1] * 4  # the canvas, four times the patch
    ground, ink = sorted(rng.uniform(0, 255, 2))
    if ink - ground < 60:
        ground, ink = rng.uniform(0, 80), rng.uniform(150, 255)
    canvas = np.full((H, W), ground, np.float32)
    if rng.random() < 0.6:  # the edges of the board, its rings, a tag, the next number
        for _ in range(int(rng.integers(1, 4))):
            c = rng.uniform(0, 255)
            far = rng.uniform(0.0, 0.16)
            x, y = int(far * W), int(far * H * 0.8)
            where = int(rng.integers(4))
            box = [(slice(None), slice(0, x)), (slice(None), slice(W - x, W)), (slice(0, y), slice(None)),
                   (slice(H - y, H), slice(None))][where]  # fmt: skip
            canvas[box] = c
    lean, turn = rng.normal(0, 0.22), rng.normal(0, 0.1)
    tall = H * rng.uniform(0.6, 0.76)
    s = tall / TALL
    gh, gw = glyph.shape
    m = np.array([[s, lean * s], [turn * s, s]])
    mid = np.array([W / 2 + rng.normal(0, 0.045) * W, H / 2 + rng.normal(0, 0.045) * H])
    M = np.c_[m, mid - m @ (gw / 2, gh / 2)]
    mask = cv2.warpAffine(glyph, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    if rng.random() < 0.5:  # what stands beside it: the games won, the other number, a name
        near = written(str(rng.choice(list("0123456789" + LETTERS))), font)
        nh = tall * rng.uniform(0.4, 1.0)
        k = nh / near.shape[0]
        side = 1 if rng.random() < 0.5 else -1
        far = 0.5 * s * gw + 0.5 * k * near.shape[1] + tall * rng.uniform(0.08, 0.5)
        to = mid + (side * far, side * far * turn + rng.uniform(-0.3, 0.3) * tall)
        N = np.array([[k, lean * k], [turn * k, k]])
        N = np.c_[N, to - N @ (near.shape[1] / 2, near.shape[0] / 2)]
        if rng.random() < 0.6:  # on a card of its own
            card = cv2.warpAffine(np.full_like(near, 255), N, (W, H)).astype(np.float32) / 255
            canvas = canvas * (1 - card) + rng.uniform(0, 255) * card
        other = cv2.warpAffine(near, N, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        canvas = canvas * (1 - other) + (ink if rng.random() < 0.6 else rng.uniform(0, 255)) * other
    canvas = canvas * (1 - mask) + ink * mask
    if rng.random() < 0.4:  # light that changes over the board
        canvas += np.linspace(-1, 1, W)[None] * rng.uniform(-40, 40) + np.linspace(-1, 1, H)[:, None] * rng.uniform(
            -30, 30
        )
    return filmed(canvas, tall, rng), label


def filmed(canvas: np.ndarray, tall: float, rng) -> np.ndarray:
    """The canvas as small as it is filmed, soft, and compressed."""
    H, W = canvas.shape
    small = min(rng.uniform(8, 34), rng.uniform(8, 60)) / tall
    size = (max(6, int(W * small)), max(6, int(H * small)))
    im = cv2.resize(canvas, size, interpolation=cv2.INTER_AREA)
    if rng.random() < 0.7:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.3, 1.1))
    im = np.clip(im + rng.normal(0, rng.uniform(0, 7), im.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 95))])[1], 0)
    return cv2.resize(im, (PATCH[1], PATCH[0]), interpolation=cv2.INTER_LINEAR)


def batch(job: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    seed, n = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    got = [sample(rng) for _ in range(n)]
    return np.array([g[0] for g in got]), np.array([g[1] for g in got])


def train(out: Path, n: int = 130_000, rounds: int = 8) -> float:
    import torch

    from .board import level

    fetch()
    out.parent.mkdir(parents=True, exist_ok=True)
    with Pool(4) as pool:
        got = pool.map(batch, [(s, 2000) for s in range(n // 2000)], chunksize=1)
    x = torch.from_numpy(level(np.concatenate([g[0] for g in got])))[:, None]
    y = torch.from_numpy(np.concatenate([g[1] for g in got])).long()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    test, size = 6000, 256
    model = net()
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-3)
    steps = rounds * ((len(x) - test) // size)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    right = 0.0
    for r in range(rounds):
        model.train()
        order = torch.randperm(len(x) - test) + test
        for i in range((len(x) - test) // size):
            k = order[i * size : (i + 1) * size]
            loss = torch.nn.functional.cross_entropy(model(x[k]), y[k], label_smoothing=0.03)
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
        model.eval()
        with torch.no_grad():
            right = float((model(x[:test]).argmax(1) == y[:test]).float().mean())
        print(f"{r + 1}/{rounds} {right:.3f}", flush=True)
    np.savez_compressed(out, **{k: v.numpy().astype(np.float16 if v.is_floating_point() else np.int64)
                                for k, v in model.state_dict().items()})  # fmt: skip
    return right


if __name__ == "__main__":
    train(Path(sys.argv[1]) if len(sys.argv) > 1 else WEIGHTS)
