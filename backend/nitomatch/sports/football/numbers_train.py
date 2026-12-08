"""Teaches the reader of shirt numbers (`football numbers-train`), on drawn shirts only.

No video with its numbers written down is needed: the backs of players are drawn (`sample`), as numbers.torso
frames them (shoulders at 20 % of the height, hips at 85 %), with what makes a number hard to read on a match
video: any colours of shirt and number, the fonts of this computer, a name under the number, stripes, arms and
other players in front, a body turned or leaning, the picture small, blurred by movement and compressed. What is
drawn too small, too blurred or half hidden is taught as "no number": the reader must say nothing rather than
guess (a wrong number names another player).

Measured on the first 11-a-side test (1080p, 24 frames per second, numbers read by eye on 95 pieces of track):
see docs/football.md.

The shirts are drawn by a few processes that never load PyTorch (on Windows each process that loads it takes
gigabytes of paging file); the main one only trains. A few minutes on a graphics card.
"""

import multiprocessing
import time
from pathlib import Path

import numpy as np

from .numbers import PATCH

BIG = 2 * PATCH  # the shirts are drawn twice as big, then made small
GLYPH = 96  # the digits of each font, kept this tall
BATCH, CHUNK = 256, 2048
LETTERS = "ABCDEFGHIKLMNOPRSTUVZ"
# thick fonts without serifs, as on shirts: the ones found on this computer are used
FONTS = [
    "impact.ttf",
    "ariblk.ttf",
    "arialbd.ttf",
    "bahnschrift.ttf",
    "framd.ttf",
    "framdcn.ttf",
    "tahomabd.ttf",
    "verdanab.ttf",
    "trebucbd.ttf",
    "segoeuib.ttf",
    "seguibl.ttf",
    "calibrib.ttf",
    "consolab.ttf",
    "dejavusans-bold.ttf",
    "dejavusanscondensed-bold.ttf",
    "liberationsans-bold.ttf",
    "notosans-bold.ttf",
    "roboto-bold.ttf",
    "ubuntu-b.ttf",
    "freesansbold.ttf",
    "arial bold.ttf",
    "arial black.ttf",
    "verdana bold.ttf",
    "tahoma bold.ttf",
    "trebuchet ms bold.ttf",
]
FONT_FOLDERS = [
    r"C:\Windows\Fonts",
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "~/.fonts",
    "~/.local/share/fonts",
    "/System/Library/Fonts",
    "/Library/Fonts",
    "~/Library/Fonts",
]
_glyphs = None


def fonts() -> list[Path]:
    """The fonts of FONTS this computer has."""
    wanted, found = set(FONTS), {}
    for folder in FONT_FOLDERS:
        folder = Path(folder).expanduser()
        if folder.is_dir():
            for path in folder.rglob("*.[tT][tT][fF]"):
                if path.name.lower() in wanted:
                    found.setdefault(path.name.lower(), path)
    return [found[name] for name in FONTS if name in found]


def glyphs() -> list[dict]:
    """Per font, the digits and a few letters (for the name under the number) as masks GLYPH pixels tall."""
    global _glyphs
    if _glyphs is None:
        import cv2
        from PIL import Image, ImageDraw, ImageFont

        _glyphs = []
        for path in fonts():
            font = ImageFont.truetype(str(path), 140)
            masks = {}
            for char in "0123456789" + LETTERS:
                box = font.getbbox(char)
                image = Image.new("L", (box[2] + 8, box[3] + 8), 0)
                ImageDraw.Draw(image).text((4, 4), char, 255, font=font)
                mask = np.array(image)
                ys, xs = np.nonzero(mask > 40)
                mask = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                masks[char] = cv2.resize(
                    mask, (max(int(mask.shape[1] * GLYPH / mask.shape[0]), 2), GLYPH), interpolation=cv2.INTER_AREA
                )
            _glyphs.append(masks)
        if not _glyphs:
            raise SystemExit(
                "no font found to draw the shirt numbers with (looked for bold fonts such as Arial, "
                "Impact, DejaVu Sans, Liberation Sans in the system's font folders)"
            )
    return _glyphs


def text_mask(masks: dict, text: str, gap: float) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """The characters side by side, GLYPH tall, and the columns of each one."""
    spans, x = [], 0
    space = int(gap * GLYPH)
    for char in text:
        spans.append((x, x + masks[char].shape[1]))
        x += masks[char].shape[1] + space
    out = np.zeros((GLYPH, x - space), np.uint8)
    for char, (a, b) in zip(text, spans):
        out[:, a:b] = masks[char]
    return out, spans


def colour(rng, dark: bool | None = None) -> np.ndarray:
    """A colour: dark, light, or any (None)."""
    level = rng.uniform(15, 240) if dark is None else rng.uniform(10, 110) if dark else rng.uniform(150, 250)
    return np.clip(level + rng.normal(0, 25, 3), 0, 255)


def place(mask: np.ndarray, height: float, squeeze: float, angle: float, shear: float, cx: float, cy: float):
    """The mask drawn in the big square: `height` pixels tall, squeezed, turned, its middle at (cx, cy)."""
    import cv2

    h, w = mask.shape
    s = height / h
    a = np.deg2rad(angle)
    m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[s * squeeze, s * shear], [0, s]])
    t = np.array([cx, cy]) - m @ np.array([w / 2, h / 2])
    return cv2.warpAffine(
        mask, np.c_[m, t].astype(np.float32), (BIG, BIG), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    )


def paint(canvas: np.ndarray, mask: np.ndarray, ink: np.ndarray, on: np.ndarray, strength: float = 1.0):
    alpha = (mask.astype(np.float32) / 255)[..., None] * (on > 0)[..., None] * strength
    canvas[:] = canvas * (1 - alpha) + ink * alpha


def sample(rng) -> tuple[np.ndarray, int, int, int]:
    """One drawn back: (patch PATCH x PATCH in grey levels, how many digits, the first, the second). 0 digits: no
    number, or one that cannot be read (too small, too blurred, half hidden)."""
    import cv2

    every = glyphs()
    canvas = np.empty((BIG, BIG, 3), np.float32)
    # what is behind the player: grass most of the time
    canvas[:] = (
        np.array([rng.uniform(40, 110), rng.uniform(80, 150), rng.uniform(40, 110)])
        if rng.random() < 0.7
        else colour(rng)
    )
    if rng.random() < 0.3:  # a line, a board, somebody
        x = int(rng.uniform(0, BIG))
        cv2.rectangle(
            canvas,
            (x, int(rng.uniform(0, BIG))),
            (x + int(rng.uniform(4, 60)), int(rng.uniform(0, BIG))),
            colour(rng).tolist(),
            -1,
        )
    # the torso
    mid = BIG * (0.5 + rng.normal(0, 0.02))
    # half the width at the shoulders: on the test video the shoulders are 0.35 (seen at an angle) to 0.7 (from
    # straight behind) of the torso's length apart, the torso being 65 % of the patch
    shoulders = BIG * rng.uniform(0.15, 0.28)
    hips = shoulders * rng.uniform(0.6, 0.9)
    top, bottom = BIG * (0.2 - rng.uniform(0.02, 0.06)), BIG * 0.87
    lean = BIG * rng.normal(0, 0.03)
    shape = np.array(
        [
            [mid - shoulders, top + 6],
            [mid - shoulders * 0.6, top - 2],
            [mid + shoulders * 0.6, top - 2],
            [mid + shoulders, top + 6],
            [mid + hips + lean, bottom],
            [mid + hips + lean, BIG],
            [mid - hips + lean, BIG],
            [mid - hips + lean, bottom],
        ],
        np.int32,
    )
    shirt_dark = rng.random() < 0.6
    shirt = colour(rng, shirt_dark)
    body = np.zeros((BIG, BIG), np.uint8)
    cv2.fillPoly(body, [shape], 255)
    skin = colour(rng, rng.random() < 0.5)
    for side in (-1, 1):  # arms: the sleeve of the shirt, then the skin
        if rng.random() < 0.85:
            sx, sy = mid + side * shoulders * 0.95, top + 8
            ex, ey = sx + side * BIG * rng.uniform(0.0, 0.22), sy + BIG * rng.uniform(0.15, 0.5)
            thick = int(BIG * rng.uniform(0.07, 0.11))
            cut = rng.uniform(0.25, 0.6)
            elbow = (int(sx + (ex - sx) * cut), int(sy + (ey - sy) * cut))
            cv2.line(canvas, (int(sx), int(sy)), (int(ex), int(ey)), skin.tolist(), thick)
            cv2.line(canvas, (int(sx), int(sy)), elbow, shirt.tolist(), thick + 2)
            if rng.random() < 0.3:  # a cuff of another colour
                cv2.circle(canvas, elbow, thick // 2 + 1, colour(rng, not shirt_dark).tolist(), -1)
    canvas[body > 0] = shirt
    if rng.random() < 0.25:  # stripes, or a band across
        other = colour(rng)
        marks = np.zeros_like(body)
        if rng.random() < 0.5:
            step = int(rng.uniform(8, 24))
            for x in range(int(rng.uniform(0, step)), BIG, step * 2):
                marks[:, x : x + step] = 255
        else:
            y = int(rng.uniform(top, bottom))
            marks[y : y + int(rng.uniform(4, 16))] = 255
        canvas[(marks > 0) & (body > 0)] = other
    shorts = np.zeros_like(body)
    shorts[int(bottom + rng.uniform(0, 6)) :] = 255
    canvas[(shorts > 0) & (body > 0)] = colour(rng)
    cv2.ellipse(
        canvas,
        (int(mid + rng.normal(0, 3)), int(top - BIG * 0.09)),
        (int(BIG * rng.uniform(0.06, 0.09)), int(BIG * rng.uniform(0.08, 0.12))),
        0,
        0,
        360,
        colour(rng, rng.random() < 0.7).tolist(),
        -1,
    )
    # the number
    count = int(rng.choice([0, 1, 2], p=[0.2, 0.3, 0.5]))
    masks = every[int(rng.integers(len(every)))]
    ink = colour(rng, not shirt_dark)
    first = second = 0
    readable = count > 0
    angle, shear = rng.normal(0, 6), rng.normal(0, 0.08)
    cx = mid + shoulders * rng.normal(0, 0.12)
    cy = BIG * rng.uniform(0.4, 0.54)
    height = BIG * rng.uniform(0.22, 0.38)
    squeeze = 1.0
    digits = []  # each digit alone, to know how much of it is hidden
    if count:
        first = int(rng.integers(0, 10)) if count == 1 else int(rng.integers(1, 10))
        second = int(rng.integers(0, 10)) if count == 2 else 0
        mask, spans = text_mask(masks, str(first) if count == 1 else f"{first}{second}", rng.uniform(0.04, 0.16))
        # a number is as wide as the back lets it be: narrower on a body seen at an angle
        room = 2 * shoulders * rng.uniform(0.6, 0.95)
        squeeze = min(room / (mask.shape[1] * height / GLYPH), 1.0) * rng.uniform(0.8, 1.0)
        number = place(mask, height, squeeze, angle, shear, cx, cy)
        for a, b in spans:
            one = np.zeros_like(mask)
            one[:, a:b] = mask[:, a:b]
            digits.append(place(one, height, squeeze, angle, shear, cx, cy))
        if rng.random() < 0.25:  # an outline
            paint(canvas, cv2.dilate(number, np.ones((5, 5), np.uint8)), colour(rng, shirt_dark), body)
        paint(canvas, number, ink, body)
    elif rng.random() < 0.5:  # the front of a shirt: a badge, a small number
        mask, _ = text_mask(masks, str(int(rng.integers(1, 100))), 0.1)
        paint(
            canvas,
            place(
                mask,
                BIG * rng.uniform(0.06, 0.13),
                1,
                0,
                0,
                mid + BIG * rng.uniform(-0.15, 0.15),
                BIG * rng.uniform(0.3, 0.45),
            ),
            ink,
            body,
        )
    for where in (cy + height * 0.5 + BIG * rng.uniform(0.03, 0.08), cy - height * 0.5 - BIG * rng.uniform(0.04, 0.08)):
        if rng.random() < 0.45:  # a name or a club under the number, a sponsor above
            word = "".join(rng.choice(list(LETTERS) + [" "], int(rng.integers(3, 10)))).strip() or "FC"
            mask, _ = text_mask(masks, word.replace(" ", ""), 0.12)
            tall = BIG * rng.uniform(0.04, 0.09)
            narrow = min(2 * shoulders * rng.uniform(0.5, 0.95) / (mask.shape[1] * tall / GLYPH), 1.0)
            paint(canvas, place(mask, tall, narrow, angle, 0, cx, where), ink, body, rng.uniform(0.6, 1))
    # light and folds
    canvas *= cv2.resize(rng.normal(1, 0.12, (5, 5)).astype(np.float32), (BIG, BIG), interpolation=cv2.INTER_CUBIC)[
        ..., None
    ]
    if rng.random() < 0.3:  # something in front: an arm, another player, the edge of the box
        hide = np.zeros((BIG, BIG), np.uint8)
        if rng.random() < 0.5:
            x = int(rng.uniform(0.15, 0.85) * BIG)
            cv2.line(
                hide,
                (x, int(rng.uniform(0, BIG))),
                (x + int(rng.normal(0, 25)), int(rng.uniform(0, BIG))),
                255,
                int(BIG * rng.uniform(0.06, 0.2)),
            )
        else:
            edge = int(rng.uniform(0.15, 0.45) * BIG)
            if rng.random() < 0.5:
                hide[:, :edge] = 255
            else:
                hide[:, BIG - edge :] = 255
        canvas[hide > 0] = colour(rng)
        if any(float(one[hide == 0].sum()) < 0.7 * float(one.sum()) for one in digits):
            readable = False
    # the camera: a small picture, blurred by movement, compressed
    image = np.clip(canvas, 0, 255).astype(np.uint8)
    # (a box of 100 pixels gives a patch of 46: seldom smaller than that)
    small = int(rng.uniform(24, PATCH) if rng.random() < 0.3 else rng.uniform(40, PATCH))
    image = cv2.resize(image, (small, small), interpolation=cv2.INTER_AREA)
    tall = height / BIG * small  # the digits, in pixels of the small picture
    if tall < 6.5 or squeeze < 0.3:
        readable = False
    if rng.random() < 0.5:
        length = max(int(rng.uniform(1, 0.1 * small)), 1)
        if length > 0.5 * tall:
            readable = False
        kernel = np.zeros((length, length), np.float32)
        if rng.random() < 0.7:
            kernel[length // 2, :] = 1.0 / length
        else:
            kernel[:, length // 2] = 1.0 / length
        image = cv2.filter2D(image, -1, kernel)
    blur = rng.uniform(0, 1) * small / PATCH
    if blur > 0.2:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    image = cv2.resize(image, (PATCH, PATCH), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.7:
        _, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(25, 90))])
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grey = grey * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25) + rng.normal(0, rng.uniform(0, 5), grey.shape)
    grey = np.clip(grey, 0, 255).astype(np.uint8)
    return (grey, count, first, second) if readable else (grey, 0, 0, 0)


def chunk(args: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Many drawn backs at once, for a pool of processes: (patches (n, PATCH, PATCH), labels (n, 3))."""
    seed, n = args
    rng = np.random.default_rng([seed, 20261206])
    grey = np.empty((n, PATCH, PATCH), np.uint8)
    labels = np.empty((n, 3), np.int64)
    for i in range(n):
        grey[i], *labels[i] = sample(rng)
    return grey, labels


def loss_of(answers, labels):
    """What the reader is taught: the count always, the first digit where there is one, the second where there are
    two. Returns the loss and which answers are right."""
    from torch import nn

    count, first, second = labels[:, 0], labels[:, 1], labels[:, 2]
    said_count, said_first, said_second = answers
    loss = nn.functional.cross_entropy(said_count, count, label_smoothing=0.05)
    one, two = count >= 1, count == 2
    if one.any():
        loss = loss + nn.functional.cross_entropy(said_first[one], first[one], label_smoothing=0.05)
    if two.any():
        loss = loss + nn.functional.cross_entropy(said_second[two], second[two], label_smoothing=0.05)
    right = (
        (said_count.argmax(1) == count)
        & (~one | (said_first.argmax(1) == first))
        & (~two | (said_second.argmax(1) == second))
    )
    return loss, right


def train(out: Path, thousands: int = 600, workers: int = 6, device: str | None = None, log=print) -> Path:
    """Teaches a new reader on `thousands` thousand drawn backs and writes its weights to `out`."""
    import torch

    from .numbers import network, normalise

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    log(f"{len(glyphs())} fonts found; {thousands} thousand shirts to draw, on {device}")
    model = network().to(device)
    chunks = max(thousands * 1000 // CHUNK, 1)
    steps = chunks * (CHUNK // BATCH)
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=3e-3, total_steps=steps, pct_start=0.1)
    start, step, seen, good = time.time(), 0, 0, 0
    model.train()
    with multiprocessing.Pool(workers) as pool:
        for grey, labels in pool.imap_unordered(chunk, [(seed, CHUNK) for seed in range(chunks)]):
            for at in range(0, CHUNK, BATCH):
                x = normalise(torch.from_numpy(grey[at : at + BATCH]).to(device))
                y = torch.from_numpy(labels[at : at + BATCH]).to(device)
                with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                    loss, right = loss_of(model(x), y)
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
                schedule.step()
                step, seen, good = step + 1, seen + len(right), good + int(right.sum())
                if step % 400 == 0 or step == steps:
                    log(
                        f"  {step} of {steps} steps, {good / seen:.0%} of the drawn shirts read right, "
                        f"{time.time() - start:.0f} s"
                    )
                    seen = good = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    return out
