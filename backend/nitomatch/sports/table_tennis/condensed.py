"""The condensed match: the rallies of the match's list one after the other, each with a moment before and
after it, drawn as the whole video is (hud.py) and with their sound.

It is made from the results as they stand, so it follows the owner's corrections: a rally said not to be a point is
not in it, and the score it shows is the corrected one. A point the analysis missed is not in it either."""

from __future__ import annotations

import hashlib
import json
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

from .hud import Hud, _tracks

NAME = "condensed.mp4"
# as the page does when it plays the points back to back (frontend/src/table-tennis/lib/play.ts)
BEFORE_S, AFTER_S = 1.0, 2.2
RATE, CHANNELS = 48000, 2
FADE_S = 0.01  # the sound goes down and up again where two points meet: cut short, it clicks
TAIL_S = 0.5  # silence after the last point: the picture ends first, never the sound


def spans(points: list[dict], fps: float, total: int) -> list[tuple[int, int]]:
    """The frames kept, [first, last): in order, and never twice when two points are close."""
    out: list[tuple[int, int]] = []
    for p in sorted(points, key=lambda p: p["t0"]):
        first = max(0, int(round((p["t0"] - BEFORE_S) * fps)))
        last = min(total, int(round((p["t1"] + AFTER_S) * fps)))
        if out and first <= out[-1][1]:
            out[-1] = (out[-1][0], max(last, out[-1][1]))
        elif last > first:
            out.append((first, last))
    return out


def seconds(match: dict) -> float:
    """How long the video of these points is."""
    fps = float(match["video"]["fps"])
    total = int(round(float(match["video"]["duration_s"]) * fps))
    return sum(b - a for a, b in spans(match["points"], fps, total)) / fps


def stamp(match: dict) -> str:
    """What the video shows, in a few letters: another one means that the results or the HUD changed since."""
    said = [match["points"], match["names"], match["score"], match["settings"].get("hud")]
    return hashlib.sha1(json.dumps(said, sort_keys=True).encode()).hexdigest()[:16]


def _has_sound(video: Path) -> bool:
    from nitobad.video import ffmpeg_bin

    told = subprocess.run([ffmpeg_bin(), "-hide_banner", "-i", str(video)], capture_output=True).stderr
    return b" Audio: " in told


def _sound(video: Path, pieces: list[tuple[int, int]], fps: float, out: Path) -> bool:
    """The sound of the pieces, each exactly as long as its pictures. False when the video has none."""
    from nitobad.cancel import checkpoint
    from nitobad.video import ffmpeg_bin

    if not _has_sound(video):
        return False
    size = 2 * CHANNELS
    # first_pts: a sound that starts after the picture is led by silence, not brought forward
    cmd = [ffmpeg_bin(), "-v", "error", "-i", str(video), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0",
           "-ac", str(CHANNELS), "-ar", str(RATE), "-f", "s16le", "-"]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    ramp = np.linspace(0.0, 1.0, int(FADE_S * RATE))[:, None]
    at, drawn, written = 0, 0, 0
    try:
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(CHANNELS)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            for first, last in pieces:
                start = int(round(first / fps * RATE))
                while at < start:
                    checkpoint()
                    n = min(start - at, 10 * RATE)
                    if not proc.stdout.read(n * size):
                        break
                    at += n
                # counted from the start of the video made: the roundings do not add up
                drawn += last - first
                n = int(round(drawn / fps * RATE)) - written
                got = np.frombuffer(proc.stdout.read(n * size), np.int16)
                at = start + n
                x = np.zeros((n, CHANNELS))
                got = got[: len(got) // CHANNELS * CHANNELS].reshape(-1, CHANNELS)
                x[: len(got)] = got
                x[: len(ramp)] *= ramp
                x[-len(ramp) :] *= ramp[::-1]
                wav.writeframes(x.astype("<i2").tobytes())
                written += n
            wav.writeframes(bytes(int(TAIL_S * RATE) * size))
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    return True


def render(video: Path, folder: Path, match: dict, hud: dict | None, progress=None) -> dict:
    """`folder`/condensed.mp4, whole or not at all; what the job keeps of it."""
    from nitobad.cancel import checkpoint
    from nitobad.outputs import whole
    from nitobad.video import Capture, VideoWriter

    cap = Capture(video)
    sound = folder / "condensed.new.wav"
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {video}")
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(match["video"]["fps"])
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(match["video"]["duration_s"] * fps)
        pieces = spans(match["points"], fps, length)
        if not pieces:
            raise ValueError("no point to show")
        heard = _sound(video, pieces, fps, sound)
        drawer = Hud(match, _tracks(folder), hud, W, H, fps)
        total, n = sum(b - a for a, b in pieces), 0
        with whole(folder / NAME) as new:
            writer = VideoWriter(new, W, H, fps, audio_from=sound if heard else None)
            try:
                for first, last in pieces:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                    drawer.last_ball = None  # the last point's
                    frame = None
                    for f in range(first, last):
                        ok, read = cap.read()
                        if ok:
                            frame = read
                        elif frame is None:
                            raise ValueError(f"cannot read the video at {first / fps:.1f} s")
                        # a file that ends before it says keeps its last picture: the sound stays in step
                        writer.write(drawer.draw(frame.copy(), f))
                        n += 1
                        if n % 30 == 0:
                            checkpoint()
                            if progress:
                                progress("render", min(0.999, n / total))
            except BaseException:
                writer.abort()
                raise
            writer.close()
    finally:
        cap.release()
        sound.unlink(missing_ok=True)
    if progress:
        progress("render", 1.0)
    return {
        "points": len(match["points"]),
        "duration_s": round(total / fps, 1),
        "bytes": (folder / NAME).stat().st_size,
        "stamp": stamp(match),
    }
