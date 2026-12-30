"""Video reading (OpenCV) and writing (ffmpeg pipe, keeps the source audio).

Frames are always given with square pixels, as players and browsers show them (`Capture`): open a video with
it, not with OpenCV."""

from __future__ import annotations

import functools
import queue
import shutil
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np

from . import encoders, room
from .config import settings


def shown_width(width: int, sar_num: float, sar_den: float) -> int:
    """How wide a picture is shown when its pixels are sar_num:sar_den, its height kept. Even, as encoders want it;
    unchanged for square pixels, or when the file does not say (0). Converters round the sides of a picture they shrink
    and write what is left as a shape (1520:1521): that is square too."""
    if sar_num <= 0 or sar_den <= 0 or abs(sar_num / sar_den - 1) < 0.01:
        return width
    return max(2, 2 * round(width * sar_num / sar_den / 2))


class Capture:
    """`cv2.VideoCapture`, with square pixels.

    Some videos are stored squeezed or stretched, with the shape of their pixels written beside: a 4:3 picture kept as
    1920x1080 is to be shown 1440 wide. OpenCV gives the pixels as they are stored. A camera's geometry supposes square
    ones (one focal length), the networks learnt round balls, and the browser, which does apply the shape, would not
    show the proportions the analysis works with."""

    def __init__(self, path: str | Path):
        self._cap = cv2.VideoCapture(str(path))
        self._stored = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        sar = self._cap.get(cv2.CAP_PROP_SAR_NUM), self._cap.get(cv2.CAP_PROP_SAR_DEN)
        if self._cap.get(cv2.CAP_PROP_ORIENTATION_META) % 180:  # OpenCV turns the picture: its pixels turn too
            sar = sar[::-1]
        self._shown = shown_width(self._stored, *sar)

    def _square(self, ok: bool, frame: np.ndarray | None) -> tuple[bool, np.ndarray | None]:
        if not ok or self._shown == self._stored:
            return ok, frame
        way = cv2.INTER_AREA if self._shown < self._stored else cv2.INTER_LINEAR
        return ok, cv2.resize(frame, (self._shown, frame.shape[0]), interpolation=way)

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self._square(*self._cap.read())

    def grab(self) -> bool:
        return self._cap.grab()

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        return self._square(*self._cap.retrieve())

    def get(self, prop: int) -> float:
        return float(self._shown) if prop == cv2.CAP_PROP_FRAME_WIDTH else self._cap.get(prop)

    def set(self, prop: int, value: float) -> bool:
        return self._cap.set(prop, value)

    def isOpened(self) -> bool:  # OpenCV's name
        return self._cap.isOpened()

    def release(self) -> None:
        self._cap.release()


def probe(path: str | Path) -> dict:
    cap = Capture(path)
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot decode video: {path}")
    h, w = frame.shape[:2]
    return {"fps": float(fps), "n_frames": n, "width": w, "height": h, "duration_s": n / fps if fps else 0}


def read_frame(path: str | Path, t: float) -> np.ndarray:
    cap = Capture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("cannot read frame")
    return frame


def read_frames(path: str | Path, times: list[float]):
    """The pictures at these times (seconds, in order), the same as `read_frame`'s. Read in one go: for pictures a few
    seconds apart, several times faster than looking each one up."""
    if not times:
        return
    cap = Capture(path)
    try:
        half = 500 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, times[0]) * 1000)
        for k, t in enumerate(times):
            ok = cap.grab()
            while ok and cap.get(cv2.CAP_PROP_POS_MSEC) < t * 1000 - half:
                ok = cap.grab()
            ok, frame = cap.retrieve() if ok else (False, None)
            if not ok:  # a file whose clock is wrong: each picture is looked up
                yield from (read_frame(path, late) for late in times[k:])
                return
            yield frame
    finally:
        cap.release()


def iter_frames(path: str | Path):
    cap = Capture(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def prefetch(frames, depth: int = 8):
    """Decode the next frames in a background thread (OpenCV releases the GIL while
    decoding), so that decoding overlaps with drawing the HUD.

    Closing the generator stops the thread and closes `frames`. Without it, a render that
    stops early (cancelled, failed) left the thread waiting for room in the queue for ever,
    with the video file open: on Windows the job could then not be deleted."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    done = object()
    stop = threading.Event()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def worker():
        try:
            for f in frames:
                if not put(f):
                    break
        finally:
            close = getattr(frames, "close", None)
            if close:
                close()
            put(done)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        while True:
            f = q.get()
            if f is done:
                break
            yield f
    finally:
        stop.set()
        th.join(timeout=5)


def trim_name(start: float, end: float) -> str:
    """The file, in the job's folder, of the part of the video analysed (pipeline.trimmed_video)."""
    return f"trim_{start:.2f}_{end:.2f}.mp4"


def drop_cuts(folder: Path) -> None:
    """The whole video was analysed: the part an earlier run cut is not used any more, and it is gigabytes."""
    for old in folder.glob("trim_*.mp4"):
        try:
            old.unlink(missing_ok=True)
        except OSError:
            pass  # playing in a browser: the next run deletes it


@functools.lru_cache(maxsize=1)
def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found in PATH")
    return exe


class VideoWriter:
    """Pipes BGR frames to ffmpeg; muxes the audio of `audio_from` if it has any."""

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float,
        audio_from: str | Path | None = None,
        crf: int | None = None,
    ):
        """`crf`: the quality of this video (settings.crf when not given, the one of the HUD video)."""
        crf = settings.crf if crf is None else crf
        # the graphics card's encoder when one works here (NVIDIA, AMD, Intel, Apple), else the CPU
        enc = encoders.pick(ffmpeg_bin(), settings.encoder, crf)
        cmd = [
            ffmpeg_bin(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "-",
        ]
        if audio_from:
            cmd += [
                "-i",
                str(audio_from),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-af",
                "apad",  # silence after a sound that ends before the pictures: ffmpeg would stop there
                "-shortest",
            ]
        cmd += encoders.quality_args(enc, crf)
        cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        self.folder = Path(path).parent
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.encoder = enc
        self.closed = False

    def write(self, frame: np.ndarray) -> None:
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).data)  # the buffer itself: no copy of the frame
        except OSError as exc:  # ffmpeg stopped: a broken pipe does not say that the disk is full
            if room.is_full(self.folder):
                raise room.NoRoom(self.folder) from exc
            raise

    def abort(self) -> None:
        """Stop now, without letting ffmpeg finish the file (the analysis was cancelled): what
        it wrote so far is not a playable video and is the caller's to delete."""
        if self.closed:
            return
        self.closed = True
        self.proc.kill()
        for pipe in (self.proc.stdin, self.proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass  # frames still in the pipe of a process that is gone
        self.proc.wait()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.proc.stdin.close()
        except OSError:
            pass  # the last frames did not go through: its exit code tells
        err = self.proc.stderr.read().decode(errors="replace")
        code = self.proc.wait()
        if code != 0:
            if room.is_full(self.folder):
                raise room.NoRoom(self.folder)
            raise RuntimeError(f"ffmpeg failed ({code}): {err[-800:]}")
