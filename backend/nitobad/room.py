"""Room on the disk: how much an analysis takes, refused before it starts when it cannot fit, and told in
plain words when the disk fills up on the way (instead of "[Errno 28] No space left on device")."""

from __future__ import annotations

import errno
import shutil
from pathlib import Path

# kept free on the disk of the data folder: the analysis also writes its detections, and a system disk that is
# full stops Windows from growing its page file (memory.py)
MARGIN = 1_000_000_000
# below, a program that failed to write a video failed because the disk was full
FULL = 64_000_000

# Bits per pixel of the videos written again, rounded up from what was measured on tennis filmed in 1080p and
# in 2.7K at 60 frames per second (docs/install.md, "How much room")
CUT_BPP = 0.38  # the part of the video analysed, cut at high quality (pipeline.trimmed_video)
HUD_BPP = 0.21  # the video with the HUD (settings.crf)
# and how much larger than its part of the source each may be: one from the web is compressed far more than these
CUT_OF_SOURCE = 3.0
HUD_OF_SOURCE = 3.5


class NoRoom(OSError):
    """Not enough room in `folder`: `needed` bytes (None: not known), `free` left."""

    def __init__(self, folder: Path, needed: int | None = None, free: int | None = None) -> None:
        self.folder = str(folder)
        self.needed = needed
        self.free = _free(folder) if free is None else free
        want = f"about {needed / 1e9:.1f} GB needed, " if needed is not None else ""
        super().__init__(
            errno.ENOSPC,
            f"not enough room on the disk of {folder}: {want}{(self.free or 0) / 1e9:.1f} GB free. Free some space, "
            "analyse a shorter part, or choose another data folder (Storage page)",
        )

    def __str__(self) -> str:
        return self.strerror

    def told(self) -> dict:
        """For the interface, which says it in its language."""
        return {"code": "no_room", "folder": self.folder, "needed": self.needed, "free": self.free}


def _free(folder: Path) -> int | None:
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return None


def check(folder: Path, needed: int) -> None:
    """Refuse what cannot fit. A disk that does not say its room (some network ones) refuses nothing."""
    free = _free(folder)
    if free is not None and needed + MARGIN > free:
        raise NoRoom(folder, needed + MARGIN, free)


def is_no_room(exc: BaseException) -> bool:
    seen: BaseException | None = exc
    while seen is not None:
        # 112: ERROR_DISK_FULL, when Python did not translate it
        if isinstance(seen, OSError) and (seen.errno == errno.ENOSPC or getattr(seen, "winerror", None) == 112):
            return True
        if "no space left on device" in str(seen).lower():  # ffmpeg's words
            return True
        seen = seen.__cause__
    return False


def is_full(folder: Path) -> bool:
    """Asked when ffmpeg stopped, before what it wrote is deleted: it does not say why in its exit code."""
    free = _free(folder)
    return free is not None and free < FULL


def analysis_bytes(meta: dict, source_bytes: int | None, seconds: float, cut: bool, cut_made: bool = False) -> int:
    """About what an analysis writes: the video with the HUD and, when only a part is analysed (`cut`), that part
    (not again when it is there already: `cut_made`). The detections are small: the margin holds them."""
    bits = float(meta["width"]) * float(meta["height"]) * float(meta["fps"]) * seconds
    cut_bytes, hud_bytes = bits * CUT_BPP / 8, bits * HUD_BPP / 8
    if source_bytes and meta.get("duration_s"):
        part = source_bytes * min(1.0, seconds / meta["duration_s"])
        cut_bytes, hud_bytes = min(cut_bytes, part * CUT_OF_SOURCE), min(hud_bytes, part * HUD_OF_SOURCE)
    return int(hud_bytes + (cut_bytes if cut and not cut_made else 0))
