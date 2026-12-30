"""The light copy of a camera's video, made to be watched on a web page.

What a camera records is made to be kept: 4K at 60 frames per second weighs 60 Mbit/s, in HEVC. The analysis
needs all of it, a browser does not: on an ordinary line the picture stops to load, and each jump to another
action takes seconds. The copy shows the same moment at the same second (its clock is the video's own), in what
every browser decodes and what jumps fast: H.264, 1080 lines at most, 25 or 30 frames per second, 6 Mbit/s at
most, a key frame every second, ordinary colours.

A worker makes it while the analysis runs (worker.py, `"watch": true` in the job's settings): the graphics card
has circuits of its own to read and write a video, and the network does not use them. It never stops an analysis:
a copy that cannot be made is left out, and the page plays the video itself.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from nitobad.cancel import run_process

from .video import SDR_FILTERS, _need, hardware_encoder, probe_any, tone_maps

HEIGHT = 1080
KBPS = 6000
AUDIO_KBPS = 96
# a file is sent in one go, 5 GB at most on S3 storages: a very long match gets fewer bits per second
MAX_BYTES = 4_500_000_000
# a video this light is watched as it is
LIGHT_KBPS = 8000
LIGHT_FPS = 31
TRY_S = 2  # each way of making the copy is tried on this many seconds first


def needed(facts: dict) -> bool:
    """Whether a video is worth a light copy (`facts`: video.probe). One whose facts are not known is."""
    return not (
        facts.get("codec") == "h264"
        and not facts.get("hdr")
        and 0 < (facts.get("height") or 0) <= HEIGHT
        and 0 < (facts.get("bitrate") or 0) <= LIGHT_KBPS * 1000
        and 0 < (facts.get("avg_fps") or facts.get("fps") or 0) <= LIGHT_FPS
    )


def rate(fps: float) -> float:
    """The frame rate of the copy: the video's own up to 30, else 25 for a camera that films at 50 or 100."""
    if fps <= 0:
        return 30.0
    if any(abs(fps - k) < 0.5 for k in (50, 100, 200)):
        return 25.0
    return min(30.0, round(fps, 3))


def bitrate(seconds: float) -> int:
    """kbit/s of picture, for a file that stays under MAX_BYTES."""
    if seconds <= 0:
        return KBPS
    return max(800, min(KBPS, int(MAX_BYTES * 8 / 1000 / seconds) - AUDIO_KBPS))


def commands(src: Path, dst: Path, facts: dict, ffmpeg: str, encoder: str, sdr: bool = False) -> list[list[str]]:
    """The ways to make the copy, the fastest first: everything on an NVIDIA card, then read by the card and made
    smaller by the processor, then the processor alone (with `encoder`, the card's when it has one).
    `sdr`: a picture in high dynamic range is brought back to ordinary colours."""
    fps = f"fps={rate(facts.get('avg_fps') or facts.get('fps') or 0):g}"
    size = f"-2:'min({HEIGHT},ih)'"
    kbps = bitrate(facts.get("duration") or 0)
    tone = [SDR_FILTERS] if sdr else []
    on_card = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    if sdr:
        # the card makes it smaller, the processor changes the colours of a picture four times smaller
        small = [f"scale_cuda={size}:format=p010le", "hwdownload", "format=p010le", *tone]
    else:
        small = [f"scale_cuda={size}:format=yuv420p"]
    by_hand = [fps, f"scale={size}", *tone]
    ways = [([], by_hand)]
    if encoder == "h264_nvenc":
        ways = [(on_card, [fps, *small]), (["-hwaccel", "cuda"], by_hand), *ways]
    gop = str(round(rate(facts.get("avg_fps") or facts.get("fps") or 0)))
    limits = ["-maxrate", f"{kbps}k", "-bufsize", f"{2 * kbps}k"]
    if encoder == "h264_nvenc":
        picture = ["-c:v", encoder, "-preset", "p4", "-rc", "vbr", "-cq", "27", "-b:v", "0", *limits]
    elif encoder == "libx264":
        picture = ["-c:v", encoder, "-preset", "veryfast", "-crf", "23", *limits, "-sc_threshold", "0"]
    else:  # the other makers' encoders have no common word for a quality: a bitrate
        picture = ["-c:v", encoder, "-b:v", f"{kbps}k", *limits]
    out = []
    for reading, filters in ways:
        # frames left on the card are given to its encoder as they are
        pixels = [] if reading == on_card and not sdr else ["-pix_fmt", "yuv420p"]
        out.append(
            [ffmpeg, "-y", "-v", "error", "-nostdin", *reading, "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?"]
            + ["-vf", ",".join(filters), *picture, *pixels, "-g", gop]
            + ["-c:a", "aac", "-b:a", f"{AUDIO_KBPS}k", "-ac", "1", "-movflags", "+faststart", str(dst)]
        )
    return out


def _tried(command: list[str]) -> bool:
    """Does this command work here, on the first seconds of the video? (an ffmpeg names filters and readers that
    this machine's card does not have)"""
    trial = [*command[:-1], "-t", str(TRY_S), "-f", "null", "-"]
    trial = [word for i, word in enumerate(trial) if word != "-movflags" and (i == 0 or trial[i - 1] != "-movflags")]
    try:
        return subprocess.run(trial, capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _behind(command: list[str]) -> list[str]:
    """The copy leaves the processor to the analysis whenever both want it."""
    return command if sys.platform == "win32" else ["nice", "-n", "10", *command]


def make(src: Path, dst: Path) -> Path | None:
    """Writes the light copy of `src`, or None when the video is light already. Raises when no way works."""
    facts = probe_any(src)
    if not needed(facts):
        return None
    ffmpeg = _need("ffmpeg")
    ways = commands(src, dst, facts, ffmpeg, hardware_encoder(ffmpeg), bool(facts.get("hdr")) and tone_maps(ffmpeg))
    command = next((way for way in ways if _tried(way)), None)
    if command is None:
        raise RuntimeError(f"ffmpeg cannot make a light copy of {src.name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_process(_behind(command))
    return dst
