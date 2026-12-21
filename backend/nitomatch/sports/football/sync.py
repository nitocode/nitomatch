"""Lines up the cameras: with their soundtracks (a clap at the start makes it easy and precise), or, for complex
cameras without sound, with the clock shown on the video (`clock_offset`)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def envelope(samples: np.ndarray, rate: int, hop: float = 0.005) -> np.ndarray:
    """Loudness onsets: energy per small window, then only its rises (claps, ball kicks, shouts)."""
    size = max(1, int(rate * hop))
    usable = len(samples) // size * size
    energy = np.sqrt((samples[:usable].reshape(-1, size) ** 2).mean(axis=1))
    rise = np.maximum(np.diff(energy, prepend=energy[:1]), 0)
    return (rise - rise.mean()) / (rise.std() + 1e-9)


def find_offset(a: np.ndarray, b: np.ndarray, rate: int, max_offset: float = 60.0, hop: float = 0.005) -> float:
    """Seconds to add to a time in video B to get the same moment in video A (positive: B started later)."""
    ea, eb = envelope(a, rate, hop), envelope(b, rate, hop)
    n = 1 << int(np.ceil(np.log2(len(ea) + len(eb))))
    corr = np.fft.irfft(np.fft.rfft(ea, n) * np.conj(np.fft.rfft(eb, n)), n)
    # Lags: corr[k] for k >= 0 means A is ahead by k windows; negative lags are wrapped at the end
    lags = np.concatenate([np.arange(0, len(ea)), np.arange(-len(eb) + 1, 0)])
    values = np.concatenate([corr[: len(ea)], corr[n - len(eb) + 1 :]])
    allowed = np.abs(lags) * hop <= max_offset
    best = lags[allowed][np.argmax(values[allowed])]
    return float(best * hop)


PIECE_S = 300.0  # the sound compared piece by piece, each this long...
PIECE_REACH_S = 30.0  # ...looked for this far around where the whole recordings put it
AGREE_S = 0.2  # a piece agrees with the whole when it finds the same offset to this


@dataclass
class SoundSync:
    offset_s: float  # time in video B + offset = time in video A
    pieces: int  # pieces of B compared one by one with A
    agreeing: int  # ...that give the same offset as the whole (AGREE_S)
    spread_s: float  # how far apart those are (their standard deviation)

    @property
    def sure(self) -> bool:
        """Most pieces of the match tell the same offset: the two cameras do hear the same match."""
        return self.pieces >= 1 and self.agreeing >= max(1, (self.pieces + 1) // 2)


def sound_offset(a: np.ndarray, b: np.ndarray, rate: int) -> SoundSync | None:
    """The offset between two whole soundtracks (time in B + offset = time in A), wherever the cameras were
    started: no clap needed, the kicks and the shouts of a match are enough, and one camera may start minutes
    after the other. Found on the whole recordings, then checked piece by piece (PIECE_S of B against A around
    the same moment): the offset kept is the median of the pieces that agree. None when the recordings have no
    stretch in common."""
    if len(a) < rate or len(b) < rate:
        return None
    whole = find_offset(a, b, rate, max_offset=max(len(a), len(b)) / rate)
    piece, reach = int(PIECE_S * rate), int(PIECE_REACH_S * rate)
    found = []
    for start in range(0, max(len(b) - piece // 2, 1), piece):
        part = b[start : start + piece]
        at = start + int(round(whole * rate))  # where this piece of B is in A
        lo, hi = max(0, at - reach), min(len(a), at + len(part) + reach)
        if hi - lo < len(part) // 2 or len(part) < rate:
            continue  # A was not recording then
        local = find_offset(a[lo:hi], part, rate, max_offset=2 * PIECE_REACH_S + PIECE_S)
        found.append(lo / rate + local - start / rate)
    close = [f for f in found if abs(f - whole) <= AGREE_S]
    if not found:
        return SoundSync(float(whole), 0, 0, 0.0)
    offset = float(np.median(close)) if close else float(whole)
    return SoundSync(offset, len(found), len(close), float(np.std(close)) if close else 0.0)


def sound_offset_of(video_a: Path, video_b: Path, rate: int = 8000) -> SoundSync | None:
    """`sound_offset` of two videos (None when one of them has no sound)."""
    from .video import audio, probe

    for video in (video_a, video_b):
        if not probe(Path(video))["has_audio"]:
            return None
    return sound_offset(audio(Path(video_a), rate), audio(Path(video_b), rate), rate)


# ---- the clock shown on the video ------------------------------------------------------------------------------
# A clock overlay (score banner of a five-a-side complex) changes its seconds digit once a second, always at the same
# moment of the second; the pitch changes all the time, at any moment; the rest of the overlay never. So the clock
# is found without reading it: the small cells of the image that change about once a second, always in phase. Its
# minutes and tens digits are the cells next to it that change only at those same moments. Then the pictures of
# the clock, second after second, are compared between two videos: the offset is where they match.

SEEK_FRAMES = 250  # reading the video: further than this to the first frame looked at, jump rather than decode
CELL = 8  # image cells of CELL x CELL pixels
CHANGE = 10.0  # a cell changes when its mean grey level moves by more than this between two frames
IN_PHASE = 0.8  # share of a cell's changes at the same moment of the second, for a clock cell
MIN_MATCHES = 10  # seconds of clock to compare, at least


@dataclass
class Clock:
    """Where the clock is in the video, and when its seconds tick (video time)."""

    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    ticks: np.ndarray  # video times of the ticks, seconds
    fps: float


def _frames(video: Path, start_s: float, window_s: float):
    """Grey frames from start_s for window_s seconds, with their video time. Read grey straight away (frames.py): a
    4K video in high dynamic range took 46 s for each 20 s looked at, its colours brought back to ordinary video
    first."""
    import math

    from .frames import frames, size

    width, height, fps, _ = size(video)
    first, end = int(round(start_s * fps)), math.ceil((start_s + window_s) * fps)
    reading = frames(video, range(first, end), grey=(width, height), seek=SEEK_FRAMES)
    try:
        for index, grey in reading:
            yield index / fps, grey, fps
    finally:
        reading.close()


def find_clock(video: Path, start_s: float = 0.0, window_s: float = 90.0) -> Clock | None:
    """Finds the clock overlay and its ticks; None when the video shows no clock."""
    import cv2

    times, small, fps = [], [], 25.0
    for t, grey, fps in _frames(video, start_s, window_s):
        h, w = grey.shape[0] // CELL, grey.shape[1] // CELL
        small.append(cv2.resize(grey[: h * CELL, : w * CELL], (w, h), interpolation=cv2.INTER_AREA))
        times.append(t)
    if len(small) < 10 * fps:
        return None
    small = np.array(small, np.uint8)
    times = np.array(times)
    changes = np.abs(np.diff(small.astype(np.int16), axis=0)) > CHANGE  # (T-1, h, w): changed from frame k to k+1
    when = times[1:]
    seconds = len(times) / fps
    count = changes.sum(axis=0)
    # seconds digit: about one change per second, nearly all at the same moment of the second
    bins = int(round(fps))
    phase = np.floor((when % 1.0) * bins).astype(int) % bins  # (T-1,)
    hist = np.stack([changes[phase == b].sum(axis=0) for b in range(bins)])  # (bins, h, w)
    near = hist + np.roll(hist, 1, axis=0) + np.roll(hist, -1, axis=0)  # +- one frame
    concentration = near.max(axis=0) / np.maximum(count, 1)
    clock = (count >= 0.4 * seconds) & (count <= 1.3 * seconds) & (concentration >= IN_PHASE)
    if clock.sum() < 2:
        return None
    tick_bin = int(np.argmax(near[:, clock].sum(axis=1)))
    on_tick = np.abs(((phase - tick_bin + bins // 2) % bins) - bins // 2) <= 1  # (T-1,) frames at the tick
    # the clock's other digits: cells next to it that change only at the ticks
    quiet = (changes & ~on_tick[:, None, None]).sum(axis=0) == 0
    ys, xs = np.nonzero(clock)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    grown = True
    while grown:
        grown = False
        for y in range(max(y0 - 1, 0), min(y1 + 2, clock.shape[0])):
            for x in range(max(x0 - 3, 0), min(x1 + 4, clock.shape[1])):
                if not (y0 <= y <= y1 and x0 <= x <= x1) and quiet[y, x] and count[y, x] >= 1:
                    y0, y1, x0, x1 = min(y0, y), max(y1, y), min(x0, x), max(x1, x)
                    grown = True
    # tick times: in each second, the frame where most clock cells change
    strength = changes[:, clock].sum(axis=1).astype(float) * on_tick
    ticks = []
    for second in np.unique(np.floor(when - (tick_bin / bins))):
        inside = np.flatnonzero(np.floor(when - (tick_bin / bins)) == second)
        best = inside[np.argmax(strength[inside])]
        if strength[best] > 0:
            ticks.append(when[best])
    box = (int(x0 * CELL), int(y0 * CELL), int((x1 + 1) * CELL), int((y1 + 1) * CELL))
    return Clock(box, np.array(ticks), fps)


def clock_pictures(video: Path, clock: Clock, delay_frames: int = 2) -> list[np.ndarray]:
    """The clock's picture just after each tick (grey, normalised), in tick order."""
    wanted = {int(round(t * clock.fps)) + delay_frames: k for k, t in enumerate(clock.ticks)}
    pictures = [None] * len(clock.ticks)
    x1, y1, x2, y2 = clock.box
    start = min(wanted) / clock.fps if wanted else 0.0
    end = max(wanted) / clock.fps + 1 if wanted else 0.0
    for t, grey, fps in _frames(video, start, end - start):
        k = wanted.get(int(round(t * fps)))
        if k is not None:
            crop = grey[y1:y2, x1:x2].astype(np.float32)
            pictures[k] = (crop - crop.mean()) / (crop.std() + 1e-6)
    return pictures


def _alike(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised correlation of two pictures (b resized to a)."""
    import cv2

    if a is None or b is None:
        return np.nan
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        b = (b - b.mean()) / (b.std() + 1e-6)
    return float((a * b).mean())


@dataclass
class ClockSync:
    offset_s: float  # time in video B + offset = time in video A
    score: float  # how alike the two clocks are at that offset (1 = identical pictures)
    margin: float  # how much better than the next best whole-second offset
    seconds: int  # seconds of clock compared


def clock_offset(
    video_a: Path, video_b: Path, window_s: float = 90.0, start_a: float = 0.0, start_b: float = 0.0
) -> ClockSync | None:
    """Offset between two videos showing the same clock overlay (the same complex system). Looks at window_s
    seconds of each, from start_a / start_b; the clocks must show common values in those windows."""
    clock_a, clock_b = find_clock(video_a, start_a, window_s), find_clock(video_b, start_b, window_s)
    if clock_a is None or clock_b is None or len(clock_a.ticks) < MIN_MATCHES or len(clock_b.ticks) < MIN_MATCHES:
        return None
    pa, pb = clock_pictures(video_a, clock_a), clock_pictures(video_b, clock_b)
    na, nb = len(pa), len(pb)
    scores = {}
    for shift in range(-(na - MIN_MATCHES), nb - MIN_MATCHES + 1):  # tick i of A shows the clock of tick i+shift of B
        pairs = [(i, i + shift) for i in range(na) if 0 <= i + shift < nb]
        values = [_alike(pa[i], pb[j]) for i, j in pairs]
        values = [v for v in values if not np.isnan(v)]
        if len(values) >= MIN_MATCHES:
            scores[shift] = (float(np.mean(values)), pairs)
    if not scores:
        return None
    ranked = sorted(scores.items(), key=lambda kv: -kv[1][0])
    shift, (score, pairs) = ranked[0]
    margin = score - ranked[1][1][0] if len(ranked) > 1 else score
    offset = float(np.median([clock_a.ticks[i] - clock_b.ticks[j] for i, j in pairs]))
    return ClockSync(round(offset, 3), round(score, 3), round(margin, 3), len(pairs))


SURE_MARGIN = 0.05  # a clock offset this much better than the next one is taken


def clock_offset_anywhere(video_a: Path, video_b: Path, window_s: float = 90.0, log=None) -> ClockSync | None:
    """clock_offset, looking further into the videos when their start shows no clock (an advert, a title, the
    camera starting): windows from 0 s, 30 s, 1 min, 2 min, 4 min and the middle, until one is sure."""
    import cv2

    capture = cv2.VideoCapture(str(video_a))
    frames, fps = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS) or 25.0
    capture.release()
    length = frames / fps if frames > 0 else 0.0
    starts = [s for s in (0.0, 30.0, 60.0, 120.0, 240.0, length / 2) if s == 0 or s + window_s / 2 < length]
    best = None
    for start in dict.fromkeys(round(s, 1) for s in starts):
        found = clock_offset(video_a, video_b, window_s, start, start)
        if log:
            log(
                f"clock from {start:.0f} s: "
                + ("not found" if found is None else f"offset {found.offset_s:+.2f} s, margin {found.margin:.2f}")
            )
        if found is not None and (best is None or found.margin > best.margin):
            best = found
        if best is not None and best.margin >= SURE_MARGIN:
            break
    return best
