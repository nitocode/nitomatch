"""The videos volleyball may use, and how they are received.

    <root>/videos/    videos sent from the browser
    <root>/clips/     videos put there by hand
    NITOMATCH_VIDEOS  folders of another disk: used where they are, never copied

Anything else is refused: the interface can be reached from the Wi-Fi, and must not read any file of the
computer. Volleyball's own small copy of what football does (a sport never imports another sport's code).
"""

from __future__ import annotations

import functools
import re
import shutil
from pathlib import Path

from .i18n import tr

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
VIDEO_FOLDERS = ("videos", "clips")
UPLOAD_MARGIN = 1_000_000_000  # bytes kept free on the data disk when a video is sent (the analysis needs room)


class Library:
    def __init__(self, root: Path, video_folders=(), read_only: bool = False):
        self.root = Path(root).resolve()
        self.video_folders = [Path(f).resolve() for f in video_folders if Path(f).is_dir()]  # NITOMATCH_VIDEOS
        self.read_only = read_only  # those folders cannot be written: nothing is ever written next to a video
        self._facts = {}  # video -> (mtime, facts)

    # ---- the videos -------------------------------------------------------------------------------------------
    def videos(self) -> list[dict]:
        out = []
        for folder in VIDEO_FOLDERS:
            for path in sorted((self.root / folder).glob("*")):
                if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                    out.append(
                        {
                            "path": str(path.relative_to(self.root)).replace("\\", "/"),
                            "name": path.name,
                            "folder": folder,
                            "size_mb": round(path.stat().st_size / 1e6, 1),
                        }
                    )
        # folders given with NITOMATCH_VIDEOS (another disk...): used where they are; sub-folders too
        for extra in self.video_folders:
            for path in sorted(extra.rglob("*")):
                if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                    out.append(
                        {
                            "path": path.as_posix(),
                            "name": path.name,
                            "folder": str(path.parent.relative_to(extra.parent)).replace("\\", "/"),
                            "size_mb": round(path.stat().st_size / 1e6, 1),
                        }
                    )
        return out

    def _allowed(self, path: str) -> Path | None:
        given = Path(path)
        full = (given if given.is_absolute() else self.root / path).resolve()
        allowed = [self.root] + self.video_folders
        return full if any(base in full.parents for base in allowed) and full.is_file() else None

    def safe_video(self, path: str) -> Path:
        """A video the interface may use: in the data folder, or in a folder given with NITOMATCH_VIDEOS."""
        full = self._allowed(path) if path else None
        if full is None or full.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(tr("not_a_video", path=path))
        return full

    def safe_bundle(self, path: str) -> Path:
        """A bundle the interface may name: a .zip in the data folder or a folder given with NITOMATCH_VIDEOS."""
        full = self._allowed(path) if path else None
        if full is None or full.suffix.lower() != ".zip":
            raise ValueError(tr("not_a_bundle", path=path))
        return full

    def named(self, name: str) -> str | None:
        """The path (as `videos` gives it) of the first video of that file name, None when there is none."""
        return next((v["path"] for v in self.videos() if v["name"] == name), None) if name else None

    def facts(self, video) -> dict:
        """{"frames", "fps", "size": [w, h], "duration_s"} of a video (read once; None for what cannot be)."""
        import cv2

        path = Path(video)
        empty = {"frames": None, "fps": None, "size": None, "duration_s": None}
        if not path.is_file():
            return empty
        stamp = path.stat().st_mtime
        cached = self._facts.get(str(path))
        if not cached or cached[0] != stamp:
            capture = cv2.VideoCapture(str(path))
            frames, fps = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS)
            width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            capture.release()
            found = {
                "frames": int(frames) if frames > 0 else None,
                "fps": round(float(fps), 3) if fps > 0 else None,
                "size": [int(width), int(height)] if width > 0 and height > 0 else None,
                "duration_s": round(frames / fps, 1) if frames > 0 and fps > 0 else None,
            }
            cached = (stamp, found)
            self._facts[str(path)] = cached
        return dict(cached[1])

    def length(self, video) -> tuple[int | None, float | None]:
        """Frames and seconds of a video."""
        found = self.facts(video)
        return found["frames"], found["duration_s"]

    def frame(self, video, at_s: float) -> bytes:
        """One picture of a video at a given time (JPEG)."""
        import cv2

        fps = self.facts(video)["fps"] or 25.0
        capture = cv2.VideoCapture(str(video))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(max(0.0, at_s) * fps))))
            ok, image = capture.read()
        finally:
            capture.release()
        if not ok:
            raise LookupError(tr("no_picture"))
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    # ---- videos sent from the browser ---------------------------------------------------------------------------
    @property
    def uploads(self) -> Path:
        return self.root / "videos"

    def disk(self) -> dict:
        """Room left for videos sent from the browser (the margin kept for the analysis taken off)."""
        self.uploads.mkdir(parents=True, exist_ok=True)
        return {
            "free_bytes": max(0, shutil.disk_usage(self.uploads).free - UPLOAD_MARGIN),
            "video_folders": [str(f) for f in self.video_folders],
        }

    def upload_target(self, name: str, size: int) -> tuple[Path, Path]:
        """Where a video sent from the browser goes, and the name it has while it is being written (not listed
        as a video until complete). A copy that cannot fit is refused before it starts."""
        name = re.sub(r"[^\w.\- ]+", "_", Path(name or "video.mp4").name)
        if Path(name).suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(tr("send_a_video"))
        self.uploads.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.uploads).free
        if size + UPLOAD_MARGIN > free:
            room = max(0, free - UPLOAD_MARGIN) / 1e9
            raise ValueError(tr("no_room", size=f"{size / 1e9:.1f}", room=f"{room:.1f}"))
        target = self.uploads / name
        return target, target.with_name(target.name + ".part")

    def uploaded(self, target: Path) -> dict:
        return {"path": str(target.relative_to(self.root)).replace("\\", "/"), "name": target.name}


# ---- the computer -----------------------------------------------------------------------------------------------
@functools.cache
def gpu() -> str | None:
    """The graphics card the analysis runs on, for people; None on a computer without one (or without PyTorch)."""
    try:
        import torch  # noqa: F401

        from nitobad import device

        chosen = device.current()
        return chosen.name if chosen.accelerated else None
    except Exception:  # said as "no graphics card": the page shows anyway
        return None


def ffmpeg() -> str | None:
    """ffmpeg on the PATH, else the one bundled with the imageio-ffmpeg package."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None
