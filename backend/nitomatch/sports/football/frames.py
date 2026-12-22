"""The frames of a video, read faster than OpenCV gives them, with the same pixels.

OpenCV turns every frame it reads into a BGR picture, in one thread: 38 ms a frame for a 4K video filmed in high
dynamic range (an iPhone's HLG, 10 bits), whose colours it brings to ordinary video (BT.709) on the way; 3 ms for
1080p. Most steps want a few frames a second (the colours of the players, their numbers) or a small grey picture (the
camera's movement, the clock), and turn many full pictures into nothing. Here PyAV (FFmpeg's libraries, as OpenCV
uses) decodes in several threads, and only the frames asked for become pictures, the way OpenCV makes them: the same
BGR pixels (tests/football/test_frames.py; checked on 8-bit videos and on the 10-bit HLG clip of the eleven-a-side
test). Grey pictures are made straight from the video, a few grey levels from OpenCV's (3 ms a 4K frame made half
its size, against 38 + 3). Decoding a frame without making a picture of it costs what OpenCV's `grab` does. Without
PyAV, OpenCV does it all.
"""

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from .formats import FULL

# colour properties of a video (FFmpeg's numbers) that OpenCV brings to ordinary video when it makes a picture
HDR_TRANSFERS = {16, 18}  # SMPTE ST 2084 (PQ), ARIB STD-B67 (HLG)
WIDE_PRIMARIES = {9}  # BT.2020
# what OpenCV's conversion amounts to, written for FFmpeg's scale filter (the same pixels, to rounding)
TO_SDR = "out_transfer=bt709:out_primaries=bt709:out_range=pc"
THREADS = 8  # threads of FFmpeg's scale filter when the colours are brought back (high dynamic range)
TABLE_FRAMES = 6  # ...and the frames its grey is compared on, to bring it to OpenCV's (`grey_table`)
# on a full-size pitch filmed by one camera that follows play, the steps that look at the players (teams, identify,
# numbers) take every crop from the same frames, one every this many seconds: only these frames become pictures
# (`shared`)
GRID_S = 0.25


def grid(rows: dict, step_s: float = GRID_S) -> set[int]:
    """The frames the steps that look at the players read: of the frames of the tracks (rows = track -> array whose
    first two columns are frame and time), the first at or after each multiple of `step_s` seconds. A track looked at
    every 0.5 s on its own clock wanted nearly every frame of the video (6,441 of 14,829 frames, 40 ms each for a 4K
    one); on this grid, at most one frame every `step_s`."""
    every = [np.asarray(r, float)[:, :2] for r in rows.values() if len(r)]
    if not every:
        return set()
    frame, time = np.unique(np.concatenate(every), axis=0).T
    order = np.argsort(frame, kind="stable")
    frame, time = frame[order], time[order]
    tick = np.floor(time / step_s + 1e-6)
    first = np.r_[True, tick[1:] != tick[:-1]]
    return set(frame[first].astype(int).tolist())


def shared(rows: dict, calibration, pitch) -> set[int] | None:
    """The frames every track is looked at on (`grid`), or None: each track on its own clock. Only a full-size pitch
    (`pitch` = formats.PitchKind) filmed by a camera that follows play has the grid: it gives each track a few crops
    fewer, which costs little there (the same ball, the same team with it, 0.1 player a picture apart) and saves most of
    the reading. With two fixed cameras on a five-a-side pitch, whose frames are quick to read, it made the actions
    worse for hardly any time: 28 right of 44 instead of 31, 8 wrong ones instead of 6 (63 clips read by eye)."""
    follows = bool(getattr(getattr(calibration, "drift", None), "follows", False))
    return grid(rows) if follows and pitch.name == FULL else None


def _av():
    try:
        import av
    except ImportError:
        return None
    return av


def needs_sdr(codec_context) -> bool:
    """Whether OpenCV changes this video's colours on the way to a picture (high dynamic range, wide colours)."""
    return (
        getattr(codec_context, "color_trc", None) in HDR_TRANSFERS
        or getattr(codec_context, "color_primaries", None) in WIDE_PRIMARIES
    )


class _Pictures:
    """Turns a decoded frame into what OpenCV would give: BGR at the video's size, or a grey picture (area-averaged
    to `grey` = (width, height)). A video in high dynamic range has its colours brought back to ordinary video on the
    way to BGR, as OpenCV does (41 ms a 4K frame); its grey is the brightness of its own signal (7 ms), brought to
    OpenCV's grey by a table fitted on a few frames (`grey_table`: 3 levels from it, 21 without)."""

    def __init__(self, av, stream, grey: tuple[int, int] | None, video: Path | None = None):
        self.grey = grey
        self.sdr = None
        self.table = None
        self.hdr = needs_sdr(stream.codec_context)
        if self.hdr and not grey:
            self.sdr = _to_sdr(av, stream)
        elif self.hdr and video is not None:
            self.table = grey_table(av, video, grey)

    def __call__(self, frame) -> np.ndarray:
        if self.sdr is not None:
            return self.sdr(frame)
        if self.grey:
            if not self.hdr and tuple(self.grey) == (frame.width, frame.height):
                import cv2

                # at the video's size: the grey OpenCV makes of its own picture, to the level (a clock's digits are
                # told by how much the grey changes)
                return cv2.cvtColor(frame.to_ndarray(format="bgr24"), cv2.COLOR_BGR2GRAY)
            grey = frame.to_ndarray(format="gray", width=self.grey[0], height=self.grey[1], interpolation="AREA")
            if self.table is None:
                return grey
            import cv2

            return cv2.LUT(grey, self.table)
        return frame.to_ndarray(format="bgr24")


def _to_sdr(av, stream):
    """frame -> BGR picture of a video in high dynamic range, its colours brought back to ordinary video (BT.709) as
    OpenCV does (FFmpeg's scale filter)."""
    graph = av.filter.Graph()
    source = graph.add_buffer(template=stream)
    scale = graph.add("scale", f"{TO_SDR}:threads={THREADS}")
    pixels = graph.add("format", "bgr24")
    sink = graph.add("buffersink")
    source.link_to(scale)
    scale.link_to(pixels)
    pixels.link_to(sink)
    graph.configure()

    def convert(frame) -> np.ndarray:
        graph.push(frame)
        return graph.pull().to_ndarray()

    return convert


def grey_table(av, video: Path, grey: tuple[int, int]) -> np.ndarray | None:
    """For a video in high dynamic range: the table (256 levels) that brings the grey of its own signal to the grey
    OpenCV makes of its picture (colours brought back to ordinary video, made small, then grey), fitted on TABLE_FRAMES
    frames spread over it. None when they cannot be read."""
    import cv2

    plain, managed = [], []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        sdr = _to_sdr(av, stream)
        first = stream.start_time or 0
        length = float(stream.duration * stream.time_base) if stream.duration else (container.duration or 0) / 1e6
        for k in range(TABLE_FRAMES):
            try:
                container.seek(first + int(length * (k + 0.5) / TABLE_FRAMES / stream.time_base), stream=stream)
                frame = next(container.decode(stream))
            except (StopIteration, av.FFmpegError):
                continue
            plain.append(frame.to_ndarray(format="gray", width=grey[0], height=grey[1], interpolation="AREA").ravel())
            small = cv2.resize(sdr(frame), tuple(grey), interpolation=cv2.INTER_AREA)
            managed.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).ravel())
    if not plain:
        return None
    plain, managed = np.concatenate(plain), np.concatenate(managed).astype(float)
    count = np.bincount(plain, minlength=256)
    total = np.bincount(plain, weights=managed, minlength=256)
    seen = count >= 20
    if seen.sum() < 2:
        return None
    levels = np.arange(256)
    table = np.interp(levels, levels[seen], total[seen] / count[seen])
    return np.clip(np.round(np.maximum.accumulate(table)), 0, 255).astype(np.uint8)


def size(video: Path) -> tuple[int, int, float, int]:
    """(width, height, frames a second, frames) of a video, as OpenCV reads them."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        return (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            capture.get(cv2.CAP_PROP_FPS) or 25.0,
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()


def frames(
    video: Path,
    wanted: Iterable[int] | None = None,
    grey: tuple[int, int] | None = None,
    stop: int | None = None,
    engine: str = "auto",
    seek: int | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """(number, picture) of the frames of a video, in order, numbered from 0 as OpenCV numbers them. `wanted`: the
    frame numbers to make pictures of (None: every one); the others are only decoded. `grey` = (width, height): grey
    pictures (area-averaged) instead of BGR ones at the video's size. `stop`: no frame from this number on. `seek`:
    with `wanted`, the next frame wanted further than this many frames ahead is jumped to rather than decoded to
    (numbered then from its time, as OpenCV does). engine = "pyav", "opencv" or "auto" (PyAV when it is installed)."""
    want = None if wanted is None else set(int(n) for n in wanted)
    last = None if want is None else max(want, default=-1)
    end = last + 1 if last is not None else None
    if stop is not None:
        end = stop if end is None else min(end, stop)
    if end is not None and end <= 0:
        return
    av = _av() if engine in ("auto", "pyav") else None
    if av is None and engine == "pyav":
        raise RuntimeError("PyAV is not installed")
    jump = seek if seek and want is not None else None
    if av is not None:
        yield from _with_pyav(av, video, want, grey, end, jump)
    else:
        yield from _with_opencv(video, want, grey, end, jump)


def _with_pyav(av, video: Path, want, grey, end: int | None, jump: int | None = None):
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        picture = _Pictures(av, stream, grey, video)
        ahead = sorted(want) if jump else []
        rate = float(stream.average_rate or stream.guessed_rate or 0)
        number, first, at = -1, None, 0  # at: index in `ahead` of the next frame wanted
        decoded = container.decode(stream)
        while True:
            try:
                frame = next(decoded)
            except StopIteration:
                return
            number += 1
            if first is None:
                first = frame.pts
            if end is not None and number >= end:
                return
            if want is None or number in want:
                yield number, picture(frame)
            if not jump:
                continue
            while at < len(ahead) and ahead[at] <= number:
                at += 1
            if at == len(ahead) or ahead[at] - number <= jump or first is None or not rate:
                continue
            # far to the next frame wanted: from the keyframe before it, numbered from the time of the frames
            target = ahead[at]
            container.seek(int(first + target / rate / stream.time_base), stream=stream, backward=True)
            decoded = container.decode(stream)
            for frame in decoded:
                if frame.pts is None:
                    continue
                number = round(float((frame.pts - first) * stream.time_base) * rate)
                if number >= target:
                    break
            else:
                return
            if end is not None and number >= end:
                return
            if number in want:
                yield number, picture(frame)


def _with_opencv(video: Path, want, grey, end: int | None, jump: int | None = None):
    import cv2

    capture = cv2.VideoCapture(str(video))
    ahead = sorted(want) if jump else []
    number, at = 0, 0
    try:
        while end is None or number < end:
            while at < len(ahead) and ahead[at] < number:
                at += 1
            if at < len(ahead) and ahead[at] - number > jump:
                capture.set(cv2.CAP_PROP_POS_FRAMES, ahead[at])
                number = ahead[at]
                continue
            if want is not None and number not in want:
                if not capture.grab():
                    break
                number += 1
                continue
            ok, image = capture.read()
            if not ok:
                break
            if grey:
                image = cv2.cvtColor(cv2.resize(image, grey, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            yield number, image
            number += 1
    finally:
        capture.release()
