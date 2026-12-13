"""A goalkeeper's video cut into sequences, and the sequences grouped into views.

A goalkeeper who films a whole match sends one take: one sequence, one view. One who sends their best moments
sends an edited video: a new clip every few seconds, the camera clipped to another corner of the net from one
match to the next, a title, a replay. The analysis follows one goalkeeper through one sequence at a time, and the
goal is marked once per view (the camera does not move during a clip), so both are found first, from small
pictures of the video (THUMB, RATE a second: the whole of a ten-minute video in a few seconds):

- a cut is a picture unlike the one before it, far more than the pictures around differ from one another
  (SPIKE), and still unlike it a moment later (LAG: a camera hit by the ball shakes for a frame or two and shows
  the same place again);
- a fade from a clip to the next has no such picture: there, the pictures half a second apart differ for as
  long as it lasts (FADE);
- two sequences show the same view when what does not move in them (the median of their pictures) is the same
  picture (SAME_VIEW).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

THUMB = (96, 54)  # width, height of the pictures compared
RATE = 12.5  # pictures a second
AROUND_S = 1.5  # a cut is judged against the pictures this long before and after
SPIKE = 4.0  # ...it differs from the previous picture this many times more than they do from theirs
SPIKE_MIN = 0.025  # ...and by this much at least (share of the range of a pixel, averaged over the picture)
LAG = 3  # pictures: what is on each side of a cut still differs this many pictures apart...
LAG_SPIKE = 2.0  # ...this many times more than usual
FADE_S = 0.4  # a fade: pictures this far apart...
FADE_SPIKE = 3.0  # ...differ this many times more than usual...
FADE_MIN = 0.06  # ...and by this much at least...
FADE_LONG_S = 0.5  # ...for this long at least
SHORT_S = 1.0  # a sequence shorter than this is not analysed (a title, a flash between two clips)
SAME_VIEW = 0.82  # correlation of what does not move in two sequences, from which they show the same view
MEDIAN_OF = 40  # pictures of a sequence its still picture is made of, at most
EDGE = 1  # pictures left out at each end of a sequence (the cut is known to one picture)


def thumbnails(video: Path, rate: float = RATE, size: tuple[int, int] = THUMB) -> tuple[np.ndarray, dict]:
    """The small grey pictures of the video, `rate` a second: (n, height, width) uint8, and the video's own
    figures {fps, frames, width, height, duration_s}. Read with ffmpeg when it is there (several times faster),
    else with OpenCV."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot read the video {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    info = {
        "fps": float(fps),
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    found = _with_ffmpeg(video, rate, size)
    if found is None:
        found = _with_opencv(capture, fps, rate, size)
    capture.release()
    info["frames"] = readable(info["frames"], len(found), rate, fps)
    info["duration_s"] = round(info["frames"] / fps, 3) if fps else 0.0
    return found, info


def readable(declared: int, pictures: int, rate: float, fps: float) -> int:
    """The frames of a video that can really be read. A file cut without being encoded again (a phone's trim, an
    editor's quick export) may declare frames that are never shown: the pictures read say how long it is, to a
    picture or two, so the count declared is kept unless they fall clearly short of it."""
    if not pictures or not fps:
        return declared
    covered = pictures / rate * fps
    return int(covered) if declared - covered > 2 * fps / rate else declared


def _with_ffmpeg(video: Path, rate: float, size: tuple[int, int]) -> np.ndarray | None:
    from ..video import ffmpeg_exe

    ffmpeg = ffmpeg_exe()
    if not ffmpeg:
        return None
    width, height = size
    command = [ffmpeg, "-v", "error", "-nostdin", "-i", str(video), "-an", "-sn"]
    command += ["-vf", f"fps={rate},scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    try:
        done = subprocess.run(command, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    count = len(done.stdout) // (width * height)
    if not count:
        return None
    return np.frombuffer(done.stdout[: count * width * height], np.uint8).reshape(count, height, width)


def _with_opencv(capture, fps: float, rate: float, size: tuple[int, int]) -> np.ndarray:
    import cv2

    out, index, wanted = [], 0, 0.0
    while True:
        if not capture.grab():
            break
        if index / fps >= wanted:
            ok, frame = capture.retrieve()
            if ok:
                out.append(cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
            wanted += 1.0 / rate
        index += 1
    return np.array(out, np.uint8).reshape(-1, size[1], size[0])


def _apart(pictures: np.ndarray, lag: int) -> np.ndarray:
    """How much picture i + lag differs from picture i - 1 - lag (n,), 0 where one of them does not exist."""
    n = len(pictures)
    out = np.zeros(n)
    span = 2 * lag + 1
    if n > span:
        a = pictures[span:].astype(np.int16)
        b = pictures[: n - span].astype(np.int16)
        out[lag + 1 : n - lag] = np.abs(a - b).mean(axis=(1, 2)) / 255.0
    return out


def _usual(values: np.ndarray, reach: int, hole: int = 1) -> np.ndarray:
    """The median of the values at most `reach` places from each one, the `hole` nearest ones left out."""
    n = len(values)
    out = np.zeros(n)
    for i in range(n):
        near = np.r_[values[max(0, i - reach) : max(0, i - hole)], values[i + hole + 1 : i + reach + 1]]
        out[i] = np.median(near) if len(near) else 0.0
    return out


def cuts(pictures: np.ndarray, rate: float = RATE) -> list[int]:
    """The pictures that start a new sequence (indices into `pictures`, the first one left out)."""
    n = len(pictures)
    if n < 4:
        return []
    reach = max(3, int(round(AROUND_S * rate)))
    step = _apart(pictures, 0)  # picture i against picture i - 1
    lagged = _apart(pictures, LAG)
    usual, usual_lagged = _usual(step, reach), _usual(lagged, reach, LAG + 1)
    found = []
    for i in range(1, n):
        if step[i] < max(SPIKE_MIN, SPIKE * usual[i]):
            continue
        # still another place a moment later (when there is one: the ends of the video have none)
        there = LAG < i < n - LAG
        if there and lagged[i] < max(SPIKE_MIN, LAG_SPIKE * usual_lagged[i]):
            continue
        if found and i - found[-1] <= 1:  # two pictures of the same cut (a frame blended by the editing)
            if step[i] > step[found[-1]]:
                found[-1] = i
            continue
        found.append(i)
    # fades: no single picture stands out, but the pictures FADE_S apart differ for a while
    half = max(1, int(round(FADE_S * rate / 2)))
    wide = _apart(pictures, half)
    usual_wide = _usual(wide, 2 * reach, 2 * half + 2)
    high = wide > np.maximum(FADE_MIN, FADE_SPIKE * usual_wide)
    start = None
    for i in range(n + 1):
        if i < n and high[i]:
            start = i if start is None else start
            continue
        if start is not None:
            long, middle = i - start, (start + i) // 2
            # a cut gives the same bump, as wide as the gap compared: a fade is wider, and has no cut in it
            if long >= 2 * half + 1 + int(round(FADE_LONG_S * rate)) and not any(start - 1 <= c <= i for c in found):
                found.append(middle)
            start = None
    return sorted(found)


def still(pictures: np.ndarray) -> np.ndarray:
    """What does not move in these pictures: their median, as a picture of mean 0 and spread 1."""
    if len(pictures) > MEDIAN_OF:
        pictures = pictures[np.linspace(0, len(pictures) - 1, MEDIAN_OF).astype(int)]
    median = np.median(pictures.astype(np.float32), axis=0)
    spread = float(median.std())
    return (median - median.mean()) / spread if spread > 1e-6 else np.zeros_like(median)


def alike(a: np.ndarray, b: np.ndarray) -> float:
    """How much two still pictures are the same one (their correlation, -1 to 1)."""
    return float((a * b).mean())


def group(stills: list[np.ndarray], same: float = SAME_VIEW) -> list[int]:
    """The view of each sequence (numbers from 0, in order of first appearance)."""
    views: list[np.ndarray] = []
    out = []
    for picture in stills:
        scores = [alike(picture, view) for view in views]
        best = int(np.argmax(scores)) if scores else -1
        if best >= 0 and scores[best] >= same:
            out.append(best)
        else:
            views.append(picture)
            out.append(len(views) - 1)
    return out


def sequences(pictures: np.ndarray, info: dict, rate: float = RATE) -> dict:
    """The sequences and the views of a video, from its small pictures: what scan.json holds."""
    n = len(pictures)
    fps, frames = info["fps"], info["frames"]
    edges = [0, *cuts(pictures, rate), n]
    found, stills = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        start = int(round(a / rate * fps))
        end = min(frames, int(round(b / rate * fps))) if b < n else frames
        seconds = (end - start) / fps
        found.append(
            {
                "id": len(found) + 1,
                "start": start,
                "end": end,  # the frame after its last one
                "start_s": round(start / fps, 3),
                "end_s": round(end / fps, 3),
                "skip": bool(seconds < SHORT_S),
            }
        )
        inner = pictures[a + EDGE : b - EDGE] if b - a > 2 * EDGE + 1 else pictures[a:b]
        stills.append(still(inner))
    kept = [k for k, s in enumerate(found) if not s["skip"]]
    numbers = group([stills[k] for k in kept])
    views: dict[int, dict] = {}
    for k, number in zip(kept, numbers):
        sequence = found[k]
        sequence["view"] = number + 1
        view = views.setdefault(number + 1, {"id": number + 1, "sequences": [], "seconds": 0.0, "frame": 0})
        view["sequences"].append(sequence["id"])
        view["seconds"] = round(view["seconds"] + sequence["end_s"] - sequence["start_s"], 2)
    for view in views.values():
        # the picture the goal is marked on: the middle of its longest sequence
        longest = max((found[i - 1] for i in view["sequences"]), key=lambda s: s["end"] - s["start"])
        view["frame"] = (longest["start"] + longest["end"]) // 2
        view["at_s"] = round(view["frame"] / fps, 3)
    for sequence in found:
        sequence.setdefault("view", None)
    return {**info, "sequences": found, "views": [views[k] for k in sorted(views)]}


def scan(video: Path) -> dict:
    """The sequences and the views of `video`."""
    pictures, info = thumbnails(video)
    return sequences(pictures, info)


def frame_at(video: Path, frame: int):
    """One frame of the video (BGR), or None."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame)))
    ok, image = capture.read()
    capture.release()
    return image if ok else None
