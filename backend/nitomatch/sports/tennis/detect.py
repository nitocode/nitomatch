"""One reading of the video for everything the graphics card has to find: the people with their poses and the ball's
candidates (WASB, on the part of the picture where the ball can be).

People: the whole picture, then zooms on the far half, where a player may be 40 pixels tall. A zoom on the whole far
half would barely enlarge it (it is a wide strip), so the zooms are tiles of about 8 metres: one on each far player,
following them (placed from the previous batch), and every second a sweep of tiles over the whole far half to find
them again.

The analysis runs at no more than 30 frames a second: above 40 fps the video is read every other frame (`step` = 2)
and every array of the analysis is indexed by these samples (sample i = video frame i * step).

Caches in the match folder: `people.pkl` (detections of every sample, zoom merged in) and `ball.npz` (candidates),
each with the key it was computed for (the court and the models): a new court redoes the zoom and the ball window.
"""

from __future__ import annotations

import pickle
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from nitobad.cancel import checkpoint
from nitobad.config import MODELS_DIR, settings
from nitobad.detect import Detection, PoseDetector
from nitobad.tracker import merge_detections
from nitobad.video import iter_frames, prefetch, probe

from . import ball as ballmod
from .court import LENGTH, NET_Y, WIDTH, Court

WASB_DIR = MODELS_DIR / "wasb-tennis"
WASB_WEIGHTS = WASB_DIR / "wasb_tennis_best.pth.tar"
PLAYER_H = 1.85  # metres: a standing player, for the crop's head room (a raised racket adds the rest)
TILE_M = 8.0  # metres of far baseline a zoom tile covers
SWEEP_S = 1.0  # seconds between two sweeps of the far half


def step_of(fps: float) -> int:
    return 2 if fps > 40 else 1


def far_box(court: Court, width: int, height: int, far_end: int = 1) -> tuple[int, int, int, int] | None:
    """The picture box around the far half court, the run-off behind it and the air above the players."""
    ys = (NET_Y - 1.0, LENGTH + 6.0) if far_end == 1 else (-6.0, NET_Y + 1.0)
    pts = court.to_image(np.array([[x, y] for x in (-3.0, WIDTH + 3.0) for y in ys]))
    scale = court.scale_at((WIDTH / 2, LENGTH if far_end == 1 else 0.0))
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min() - 1.7 * PLAYER_H * scale, pts[:, 1].max() + 0.2 * PLAYER_H * scale
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(width, x1)), int(min(height, y1))
    return (x0, y0, x1, y1) if x1 - x0 >= 48 and y1 - y0 >= 48 else None


def ball_window(court: Court, width: int, height: int) -> ballmod.Window:
    """Where the ball can be seen: the court with its run-off and the air above it (a lob climbs 10 m)."""
    pts = court.to_image(np.array([[x, y] for x in (-4.0, WIDTH + 4.0) for y in (-6.0, LENGTH + 6.0)]))
    scale_far = court.scale_at((WIDTH / 2, LENGTH))
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min() - 10.0 * scale_far, pts[:, 1].max()
    return ballmod.Window.around((max(0, x0), max(0, y0), min(width, x1), min(height, y1)), width, height)


def tile_size(court: Court, width: int, height: int) -> tuple[int, int]:
    """A zoom tile (4:3, room for a serve's raised racket): TILE_M metres at the far baseline."""
    w = int(np.clip(TILE_M * court.scale_at((WIDTH / 2, LENGTH)), 96, width))
    return w, min(height, int(round(w * 3 / 4)))


def _tile_at(cx: float, cy: float, tw: int, th: int, width: int, height: int) -> tuple[int, int, int, int]:
    x0 = int(np.clip(cx - tw / 2, 0, max(0, width - tw)))
    y0 = int(np.clip(cy - th / 2, 0, max(0, height - th)))
    return x0, y0, x0 + tw, y0 + th


def sweep_tiles(far: tuple[int, int, int, int], tw: int, th: int, width: int, height: int) -> list[tuple]:
    """Tiles covering the far box, overlapping by a third."""
    x0, y0, x1, y1 = far
    cy = (y0 + y1) / 2
    rows = max(1, int(np.ceil((y1 - y0) / (0.75 * th))))
    cols = max(1, int(np.ceil((x1 - x0 - tw) / (0.66 * tw))) + 1) if x1 - x0 > tw else 1
    out = []
    for r in range(rows):
        yc = cy if rows == 1 else y0 + th / 2 + r * (y1 - y0 - th) / max(1, rows - 1)
        for c in range(cols):
            xc = (x0 + x1) / 2 if cols == 1 else x0 + tw / 2 + c * (x1 - x0 - tw) / max(1, cols - 1)
            out.append(_tile_at(xc, yc, tw, th, width, height))
    return out


def _far_people(dets: list[Detection], pps: int) -> list[np.ndarray]:
    """Picture centres of the likeliest far players (feet in the far half or behind it, inside the run-off)."""
    cands = []
    for d in dets:
        x, y = d.court
        if -4.0 <= x <= WIDTH + 4.0 and NET_Y + 0.3 <= y <= LENGTH + 8.0:
            out = max(0.0, -x, x - WIDTH) + max(0.0, y - LENGTH)
            cands.append((out, -d.conf, d))
    cands.sort(key=lambda c: (c[0], c[1]))
    return [np.array([(c[2].bbox[0] + c[2].bbox[2]) / 2, (c[2].bbox[1] + c[2].bbox[3]) / 2]) for c in cands[:pps]]


def _shift(d: Detection, x0: int, y0: int, court: Court) -> Detection:
    s = np.array([x0, y0], dtype=np.float64)
    d.bbox = d.bbox + np.concatenate([s, s])
    d.kpts[:, :2] += s.astype(np.float32)
    d.foot_img = d.foot_img + s
    d.court = court.to_court(d.foot_img[None])[0]
    return d


def detect_video(
    video: Path,
    court: Court,
    out_dir: Path,
    progress=None,
    ball: bool = True,
    players_per_side: int = 1,
) -> dict:
    """People and ball candidates of every sample, from the caches when they match. Returns
    {"fps", "step", "n" (samples), "width", "height", "people": [[Detection]], "ball": [(k, 3)] or None,
    "window": ball window, "far": far crop box}."""
    meta = probe(video)
    fps, W, H, n_frames = meta["fps"], meta["width"], meta["height"], meta["n_frames"]
    step = step_of(fps)
    n = (n_frames + step - 1) // step
    far = far_box(court, W, H)
    win = ball_window(court, W, H)
    key = {
        "corners": np.round(court.image_corners, 1).tolist(),
        "pose": [settings.pose_model, settings.pose_imgsz],
        "n": n,
        "step": step,
        "far": far,
        "tiles": list(tile_size(court, W, H)) + [players_per_side, SWEEP_S],
        "window": win.to_json(),
    }
    people_cache, ball_cache = out_dir / "people.pkl", out_dir / "ball.npz"
    people = cands = None
    if people_cache.exists():
        with open(people_cache, "rb") as fh:
            data = pickle.load(fh)
        if data.get("key") == {k: key[k] for k in ("corners", "pose", "n", "step", "far", "tiles")}:
            people = data["people"]
    if ball and ball_cache.exists():
        z = np.load(ball_cache, allow_pickle=True)
        if z["key"].item() == {k: key[k] for k in ("n", "step", "window")}:
            cands = list(z["cands"])
    need_people, need_ball = people is None, ball and cands is None
    if need_people or need_ball:
        people_new, cands_new = _run(
            video, court, n, step, fps, W, H, far, win, need_people, need_ball, progress, players_per_side
        )
        if need_people:
            people = people_new
            with open(people_cache, "wb") as fh:
                pickle.dump(
                    {"key": {k: key[k] for k in ("corners", "pose", "n", "step", "far", "tiles")}, "people": people}, fh
                )
        if need_ball:
            cands = cands_new
            arr = np.empty(len(cands), dtype=object)
            arr[:] = cands
            np.savez(ball_cache, key=np.array({k: key[k] for k in ("n", "step", "window")}, dtype=object), cands=arr)
    return {
        "fps": fps,
        "step": step,
        "n": n,
        "width": W,
        "height": H,
        "people": people,
        "ball": cands if ball else None,
        "window": win,
        "far": far,
    }


def _run(video, court, n, step, fps, W, H, far, win, need_people, need_ball, progress, pps=1):
    det = PoseDetector.shared() if need_people else None
    if need_ball and not WASB_WEIGHTS.exists():
        raise RuntimeError(
            f"the tennis ball model is missing ({WASB_WEIGHTS}): run `python scripts/download_models.py` once"
        )
    bdet = ballmod.BallDetector(WASB_WEIGHTS) if need_ball else None
    people: list[list[Detection]] = []
    zoom: dict[int, list[Detection]] = {}
    cands: list[np.ndarray] = [np.zeros((0, 3), np.float32) for _ in range(n)]
    batch, ids = [], []
    triplets, trip_ids, cur, cur_ids = [], [], [], []
    bs = settings.batch_size
    t0 = time.time()

    tw, th = tile_size(court, W, H)
    sweep_every = max(1, int(round(SWEEP_S * fps / step)))
    targets: list[np.ndarray] = []

    def flush_people():
        nonlocal targets
        if not batch:
            return
        found = det.detect(batch)
        for i, dets in zip(ids, found):
            for d in dets:
                d.court = court.to_court(d.foot_img[None])[0]
            people.append(dets)
        if far is not None:
            # the tiles of each sample: one per far player followed, plus the sweep once a second
            jobs = []  # (sample i, frame index in batch, tile)
            for b, i in enumerate(ids):
                # a followed tile is centred a little above the body (the head and a raised racket)
                tiles = [_tile_at(c[0], c[1] - 0.1 * th, tw, th, W, H) for c in targets]
                lost = len(targets) < pps
                if i % sweep_every == 0 or (lost and i % 4 == 0):
                    tiles += sweep_tiles(far, tw, th, W, H)
                for t in tiles:
                    jobs.append((i, b, t))
            crops = [batch[b][t[1] : t[3], t[0] : t[2]] for _, b, t in jobs]
            for start in range(0, len(crops), bs):
                part = jobs[start : start + bs]
                for (i, _b, (x0, y0, x1, y1)), dets in zip(part, det.detect(crops[start : start + bs])):
                    for d in dets:
                        bx0, by0, bx1, by1 = d.bbox
                        # cut by the tile's edge (and not the picture's): seen whole in another tile, or by the
                        # first pass
                        # (a raised racket cut by the top does not matter: the feet are what is used)
                        if (bx0 <= 2 and x0 > 0) or (bx1 >= x1 - x0 - 2 and x1 < W) or (by1 >= y1 - y0 - 2 and y1 < H):
                            continue
                        zoom.setdefault(i, []).append(_shift(d, x0, y0, court))
            # where to look in the next batch: the far players of the latest sample that shows them (lost when
            # none of the batch does)
            found_far: list[np.ndarray] = []
            for i in reversed(ids):
                found_far = _far_people(people[i] + zoom.get(i, []), pps)
                if len(found_far) == pps:
                    break
            if len(found_far) == pps or not found_far:
                targets = found_far
            else:
                targets = found_far + targets[len(found_far) : pps]
        batch.clear()
        ids.clear()

    def flush_ball():
        if not triplets:
            return
        hms = bdet.heatmaps(triplets, win)
        for tids, hm in zip(trip_ids, hms):
            for k, i in enumerate(tids):
                if i >= 0:
                    cands[i] = ballmod.blobs(hm[k], win)
        triplets.clear()
        trip_ids.clear()

    i = -1
    with closing(prefetch(iter_frames(video), depth=2 * bs)) as frames:
        for f, frame in enumerate(frames):
            if f % step:
                continue
            i = f // step
            if i >= n:
                break
            if need_people:
                batch.append(frame)
                ids.append(i)
                if len(batch) == bs:
                    checkpoint()
                    flush_people()
            if need_ball:
                cur.append(frame)
                cur_ids.append(i)
                if len(cur) == 3:
                    triplets.append(cur)
                    trip_ids.append(cur_ids)
                    cur, cur_ids = [], []
                    if len(triplets) == bs:
                        checkpoint()
                        flush_ball()
            if progress and i % 64 == 0:
                progress("detect", min(0.999, i / max(1, n)))
    if need_people:
        flush_people()
    if need_ball:
        if cur:
            while len(cur) < 3:
                cur.append(cur[-1])
                cur_ids.append(-1)
            triplets.append(cur)
            trip_ids.append(cur_ids)
        flush_ball()
    if need_people:
        while len(people) < n:
            people.append([])
        people = merge_detections(people, zoom)
    print(f"[tennis] detection: {n} samples in {time.time() - t0:.1f}s ({len(zoom)} zoomed)")
    if progress:
        progress("detect", 1.0)
    return people, cands
