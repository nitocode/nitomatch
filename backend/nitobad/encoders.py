"""Which H.264 encoder writes the HUD video.

Graphics cards encode video several times faster than the CPU, each maker with its own
ffmpeg encoder. Being listed by ffmpeg proves nothing (a build lists every encoder it was
compiled with, whatever the machine holds), so each candidate is tried on a tenth of a
second of black video and the first one that works is used. `libx264` (CPU) always works.

``NITOMATCH_ENCODER`` forces one of them; ``auto`` is the default.
"""

from __future__ import annotations

import functools
import subprocess
import sys

SOFTWARE = "libx264"


def candidates(platform: str = sys.platform) -> list[str]:
    """Hardware encoders worth trying on this system, most common first."""
    if platform == "darwin":
        return ["h264_videotoolbox"]
    # NVIDIA, AMD (Windows), Intel
    hardware = ["h264_nvenc", "h264_amf", "h264_qsv"]
    return hardware if platform == "win32" else ["h264_nvenc", "h264_qsv"]


def quality_args(encoder: str, crf: int) -> list[str]:
    """ffmpeg arguments giving about the quality of libx264 at this CRF. The hardware
    encoders need a slightly higher value for the same look."""
    q = str(crf + 3)
    if encoder == "h264_nvenc":
        return ["-c:v", encoder, "-preset", "p5", "-rc", "vbr", "-cq", q, "-b:v", "0"]
    if encoder == "h264_amf":
        return ["-c:v", encoder, "-quality", "quality", "-rc", "cqp", "-qp_i", q, "-qp_p", q, "-qp_b", q]
    if encoder == "h264_qsv":
        return ["-c:v", encoder, "-preset", "medium", "-global_quality", q]
    if encoder == "h264_videotoolbox":
        # VideoToolbox has no CRF: a constant quality scale from 1 to 100
        return ["-c:v", encoder, "-q:v", str(max(1, min(100, 100 - 2 * crf)))]
    # "faster" compresses better than "veryfast" for about the same speed here
    return ["-c:v", encoder, "-preset", "faster", "-crf", str(crf)]


def works(ffmpeg: str, encoder: str, crf: int = 20) -> bool:
    """Does this encoder really encode on this machine, with the arguments we give it?"""
    try:
        test = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=256x256:d=0.1",
                *quality_args(encoder, crf),
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=30,
        )
        return test.returncode == 0
    except Exception:
        return False


@functools.lru_cache(maxsize=4)
def pick(ffmpeg: str, wanted: str = "auto", crf: int = 20) -> str:
    """The encoder to use. A forced encoder that does not work is an error, not a silent
    change of plan."""
    if wanted != "auto":
        if wanted != SOFTWARE and not works(ffmpeg, wanted, crf):
            raise RuntimeError(f"NITOMATCH_ENCODER={wanted}: ffmpeg cannot encode with it on this machine")
        return wanted
    try:
        listed = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20
        ).stdout
    except Exception:
        return SOFTWARE
    for encoder in candidates():
        if encoder in listed and works(ffmpeg, encoder, crf):
            return encoder
    return SOFTWARE
