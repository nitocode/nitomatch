"""Two-rate experimental detector. Indoor V2 worker subprocess."""

import os
import sys
import csv
import math
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


from nitomatch.sports.football.detect import read_frames
from nitomatch.sports.football.track import track_file, DETECTION_FIELDS
from nitobad.detectors.rfdetr import Detector


def network(channels=3):
    layers = [nn.PixelUnshuffle(4)]
    c = 16 * channels
    for n in (32, 32, 48, 48, 48, 32):
        layers.extend([nn.Conv2d(c, n, 3, padding=1, bias=False), nn.BatchNorm2d(n), nn.ReLU()])
        c = n
    layers.append(nn.Conv2d(c, 4, 1))
    return nn.Sequential(*layers)


def interpolate(left, right, t):
    out = []
    used = set()
    for p in left:
        x, y, r, s, conf = p
        distances = [
            (math.hypot((x + r - u - w) / max(1, r - x), (y + s - v - z) / max(1, s - y)), i)
            for i, (u, v, w, z, _) in enumerate(right)
            if i not in used
        ]
        dist, j = min(distances, default=(2, None))
        if dist < 1.2:
            used.add(j)
            out.append([a * (1 - t) + b * t for a, b in zip(p, right[j])])
        elif t <= 0.5:
            out.append(p)
    if t > 0.5:
        out.extend(p for i, p in enumerate(right) if i not in used)
    return out


@torch.inference_mode()
def balls(net, images):
    if isinstance(images[0], tuple):
        # Each decoded grey image appears in several overlapping windows.
        unique = {}
        gather = [[unique.setdefault(id(im), len(unique)) for im in seq] for seq in images]
        frames = {id(im): im for seq in images for im in seq}
        h, w = images[0][0].shape
        x = torch.from_numpy(np.stack(list(frames.values()))).cuda()
        x = x[torch.as_tensor(gather, device=x.device)].half() / 127.5 - 1
    else:
        h, w = images[0].shape[:2]
        x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).half() / 127.5 - 1
    x = F.pad(x, (0, (-w) % 4, 0, (-h) % 4))
    out = net(x.contiguous(memory_format=torch.channels_last))
    heat = out[:, 0:1].sigmoid()
    peaks = heat * (F.max_pool2d(heat, 5, 1, 2) == heat)
    vals, idx = peaks.flatten(1).topk(10)
    _, dx, dy, size = out.flatten(2).gather(2, idx[:, None].expand(-1, 4, -1)).unbind(1)
    cx = (idx % out.size(3) + 0.5 + dx) * 4
    cy = (idx // out.size(3) + 0.5 + dy) * 4
    radius = (8 * size.exp()).clamp(4, 29)
    return torch.stack([cx - radius, cy - radius, cx + radius, cy + radius, vals], 2).float().cpu().tolist()


def triplets(frames, fps, five=False):
    """Keep the original colour image for people. Replicate boundary frames."""
    stride = max(1, round(0.04 * fps))
    gap = stride * (2 if five else 1)
    cache = {}

    def window(j, end):
        views = tuple(cache[min(end, max(0, k))][1] for k in range(j - gap, j + gap + 1, stride))
        return views if five else cv2.merge(views)

    total = 0
    for i, frame in frames:
        cache[i] = (frame, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        total = i + 1
        if i < gap:
            continue
        j = i - gap
        yield j, cache[j][0], window(j, i)
        cache.pop(j - gap, None)
    for j in range(max(0, total - gap), total):
        yield j, cache[j][0], window(j, total - 1)


def targeted(j, fps, boxes, rows, players):
    """Request a teacher check for a contested touch, disappearance or fast release."""
    past = rows.get(j - max(1, round(0.08 * fps)), [])

    def feet(box):
        x, y, r, s, _ = box
        return sum(math.hypot((x + r - u - w) / 2, (y + s) / 2 - q) < 0.48 * (q - v) for u, v, w, q, _ in players)

    if past and feet(past[0]):
        if not boxes:
            return "loss"
        x, y, r, s, _ = past[0]
        u, v, w, q, _ = boxes[0]
        speed = math.hypot((x + r - u - w) / 2, (y + s - v - q) / 2) / max(4, r - x)
        if 2.8 < speed < 16:
            return "release"
    if boxes:
        count = feet(boxes[0])
        if count >= 2 or (count and (boxes[0][-1] < 0.55 or len(boxes) > 1 and boxes[1][-1] > 0.35)):
            return "contact"
    return None


def prefetch(frames):
    """Prepare a bounded batch of temporal channels during inference."""
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice

    def batch():
        return list(islice(frames, 10))

    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(batch)
        while chunk := pending.result():
            pending = pool.submit(batch)
            yield from chunk


def main(video, output, weights, shared=None):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(5)
    cap.release()
    stride = max(1, round(fps / 12.5))
    temporal = five = True
    if shared is None:
        net = network(5 if five else 3)
        net.load_state_dict(
            torch.load(
                weights.with_name("five.pt"),
                map_location="cpu",
                weights_only=True,
            )
        )
        net = net.eval().half().cuda().to(memory_format=torch.channels_last)
        people = Detector("rfdetr-nano", 544)
        large = None
    else:
        net, people, large = shared
    last = -999
    rows = {}
    anchors = {}
    extra = 0
    checks = {}
    batch = []
    output.parent.mkdir(exist_ok=True, parents=True)
    from itertools import chain

    frames = triplets(read_frames(video), fps, five) if temporal else ((i, im, im) for i, im in read_frames(video))
    if "--second-view" in sys.argv:
        frames = prefetch(frames)
    for i, frame, sequence in chain(frames, [(None, None, None)]):
        if i is not None:
            batch.append((i, frame, sequence))
        if len(batch) < 10 and i is not None:
            continue
        if not batch:
            break
        selected = [(j, im) for j, im, _ in batch if not j % stride]
        if selected:
            found = people.find([im for j, im in selected], 0.48, classes=(0,))
            for (j, _), v in zip(selected, found):
                anchors[j] = [box + [conf] for box, conf in zip(v.xyxy.tolist(), v.conf.tolist())]
        for (j, im, _), boxes in zip(batch, balls(net, [seq for _, _, seq in batch])):
            if temporal:
                boxes = [b[:4] + [b[-1] ** 2] for b in boxes if b[-1] > 0.32]
            elif os.environ.get("LIGHT_FAST") == "1":
                # Downweight the moderate scores produced by focal loss.
                boxes = [b[:4] + [b[-1] ** 3] for b in boxes if b[-1] > 0.47]
            else:
                boxes = [b for b in boxes if b[-1] > 0.22]
            reason = targeted(j, fps, boxes, rows, anchors[j - j % stride]) if five else "uncertain"
            if (
                True
                and reason
                and j - last >= fps * (0.65 if reason == "release" else 1.5)
                and (five or not boxes or boxes[0][-1] < 0.5 or (len(boxes) > 1 and boxes[1][-1] > 0.7))
            ):
                checks[reason] = checks.get(reason, 0) + 1
                if large is None:
                    from .refine import detector

                    large = detector(weights, 1280)
                v = large.find([im], 0.25, classes=(32,))[0]
                for box, score in zip(v.xyxy.tolist(), v.conf.tolist()):
                    if score > 0.4:
                        boxes.append(box + [score])
                last = j
                extra += 1
            rows[j] = boxes
        if batch[0][0] % 500 == 0:
            print("frame", batch[0][0], flush=True)
        batch = []
    if not rows:
        raise RuntimeError("Empty video")
    print(len(rows), "frames", len(anchors), "player passes", extra, "refinements", checks)
    path = output.with_name("detections.csv")
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(DETECTION_FIELDS)
        for j, boxes in rows.items():
            a = j - j % stride
            players = (
                anchors[a]
                if j == a or a + stride not in anchors
                else interpolate(anchors[a], anchors[a + stride], (j - a) / stride)
            )
            for kind, values in [("person", players), ("ball", boxes)]:
                for x, y, r, s, c in values:
                    writer.writerow([j, round(j / fps, 3), kind, round(c, 3), *[round(v, 1) for v in (x, y, r, s)]])
    print(track_file(path, output))
    return net, people, large


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", RFDETR_TELEMETRY_ENABLED="false", NITOMATCH_BATCH_SIZE="5")
    args = sys.argv
    shared = main(Path(args[3]), Path(args[args.index("-o") + 1]), Path(args[1]))
    i = args.index("--second-view")
    main(Path(args[i + 1]), Path(args[i + 2]), Path(args[1]), shared)
