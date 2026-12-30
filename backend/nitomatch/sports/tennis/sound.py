"""The sound of the ball on the strings: when exactly the hits are.

A camera loses a fast ball around the racket for a tenth of a second or more, often just when it is hit. The
microphone does not. The sound alone cannot tell a hit from the next court's, a bounce or a shoe, and it is late by an
amount that changes from one video to another (0.2 s is common on phones) and drifts along the video. So:

  * `onsets`: how suddenly the sound rises, every 5 ms;
  * `delay_of`: the delay under which the hits read from the picture meet a sudden sound, as a slowly changing curve;
    None when they do not (no sound, music, a film edited afterwards): the picture is then read alone;
  * `Sound.near`: the sounds around a moment, the delay and the time the sound takes from the hitter removed.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 16000
STEP_S = 0.005
BANDS = ((400, 1000), (1000, 2500), (2500, 6000))  # Hz: strings and ball, above voices' and wind's lows
WAVE_MPS = 340.0
FULL = 18.0  # dB over what was there before: a sound as sudden as a clear hit
LAGS = np.arange(-0.6, 1.0001, 0.01)
DRIFT = 0.02  # s of change of the delay between two hits that costs as much as a hit without its sound
MIN_HITS = 6
DRAWS = 8
STANDS_OUT = 5.5  # how far one delay for all the hits must stand above the other delays, in their spreads
MANY_HITS = 12  # below, one delay may stand out by chance
AROUND = 0.2  # s the delay may drift away from it
MIN_OVER = 0.08  # how much more sudden the sound must be at the hits than at as many moments drawn at random


def onsets(video: Path) -> np.ndarray | None:
    """0..1 every STEP_S: how suddenly the sound rises there. None without a usable sound track."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=1800).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    x = np.frombuffer(raw[: len(raw) // 2 * 2], np.int16).astype(np.float32) / 32768.0
    if len(x) < RATE or float(np.abs(x).max()) < 1e-3:
        return None
    return rises(x)


def rises(x: np.ndarray) -> np.ndarray:
    """`onsets` of a mono signal at RATE."""
    hop, size = int(RATE * STEP_S), 256
    n = (len(x) - size) // hop + 1
    freq = np.fft.rfftfreq(size, 1.0 / RATE)
    inside = [(freq >= lo) & (freq < hi) for lo, hi in BANDS]
    win = np.hanning(size).astype(np.float32)
    db = np.empty((len(BANDS), n), np.float32)
    for a in range(0, n, 20000):  # by blocks: an hour of sound is long
        b = min(n, a + 20000)
        rows = np.lib.stride_tricks.sliding_window_view(x[a * hop : (b - 1) * hop + size], size)[::hop]
        p = np.abs(np.fft.rfft(rows * win, axis=1)) ** 2
        for k, m in enumerate(inside):
            db[k, a:b] = 10.0 * np.log10(p[:, m].mean(axis=1) + 1e-7)
    # against the loudest of the 20 to 80 ms before: an echo or a voice that goes on is no news
    before = np.full_like(db, -np.inf)
    for k in range(4, 17):
        before[:, k:] = np.maximum(before[:, k:], db[:, :-k])
    before[:, :16] = db[:, :16]
    rise = np.clip(db - before, 0.0, 30.0).mean(axis=0)
    return np.clip(rise / FULL, 0.0, 1.0)


@dataclass
class Sound:
    rise: np.ndarray  # `onsets`
    t: np.ndarray  # seconds of the hits the delay was read at
    delay: np.ndarray  # seconds the sound is late there
    at_hits: float = 0.8  # how sudden it is at the hits, on average, and at any moment: what hearing a hit is worth
    anywhere: float = 0.1

    def delay_at(self, t: float) -> float:
        return float(np.interp(t, self.t, self.delay))

    def _span(self, t: float, before: float, after: float, far_m: float) -> tuple[int, np.ndarray]:
        late = self.delay_at(t) + far_m / WAVE_MPS
        a = max(0, int(round((t - before + late) / STEP_S)))
        return a, self.rise[a : max(a, int(round((t + after + late) / STEP_S)) + 1)]

    def heard(self, t: float, far_m: float, within: float = 0.05) -> float:
        """0..1: how sudden the sound is within `within` seconds of a hit at t, `far_m` metres from the camera."""
        _, s = self._span(t, within, within, far_m)
        return float(s.max()) if len(s) else 0.0

    def says(self, t: float, far_m: float) -> float:
        """What the sound says of a hit at t (log-likelihood ratio): the hits of a film whose microphone hears them
        all cannot be silent; with a television's commentary, silence says little."""
        q, p = float(np.clip(self.at_hits, 0.2, 0.92)), float(np.clip(self.anywhere, 0.05, 0.5))
        s = self.heard(t, far_m)
        return s * float(np.log(q / p)) + (1.0 - s) * float(np.log((1.0 - q) / (1.0 - p)))

    def near(self, t: float, before: float, after: float, far_m: float, least: float = 0.35) -> list:
        """The sudden sounds of t - before .. t + after: [(time of the hit it would be, 0..1)]."""
        a, s = self._span(t, before, after, far_m)
        late = self.delay_at(t) + far_m / WAVE_MPS
        out = []
        for i in np.flatnonzero(s >= least):
            if s[i] >= s[max(0, i - 8) : i + 9].max() and (not out or (a + i) * STEP_S - late - out[-1][0] > 0.04):
                out.append(((a + i) * STEP_S - late, float(s[i])))
        return out


def _one_delay(wide: np.ndarray, t: np.ndarray, far: np.ndarray) -> tuple[float, float]:
    """The one delay under which all the hits meet the most sudden sounds, and how far it stands out from the others.
    A few hits read wrong, or timed badly, do not hide it: the right ones still agree."""
    lags = np.arange(-1.5, 1.5001, 0.01)
    at = np.rint(((t + far / WAVE_MPS)[:, None] + lags[None]) / STEP_S).astype(int)
    p = np.where((at >= 0) & (at < len(wide)), wide[np.clip(at, 0, len(wide) - 1)], 0.0).mean(axis=0)
    k = int(np.argmax(np.where((lags >= LAGS[0]) & (lags <= LAGS[-1]), p, -1.0)))
    others = p[np.abs(lags - lags[k]) > 0.1]
    return float(lags[k]), float((p[k] - others.mean()) / max(float(others.std()), 1e-6))


def _best_delay(
    wide: np.ndarray, t: np.ndarray, far: np.ndarray, about: float | None = None
) -> tuple[float, np.ndarray]:
    """How sudden the sound is at the hits under the best slowly changing delay (`about`: near this one), and that
    delay (Viterbi)."""
    lags = LAGS if about is None else LAGS[np.abs(LAGS - about) <= AROUND]
    at = np.rint(((t + far / WAVE_MPS)[:, None] + lags[None]) / STEP_S).astype(int)
    S = np.where((at >= 0) & (at < len(wide)), wide[np.clip(at, 0, len(wide) - 1)], 0.0)
    cost = np.minimum(np.abs(lags[:, None] - lags[None]) / DRIFT * 0.5, 3.0)
    best, back = S[0].copy(), []
    for i in range(1, len(S)):
        tot = best[None] - cost
        j = tot.argmax(axis=1)
        back.append(j)
        best = tot[np.arange(len(lags)), j] + S[i]
    path = [int(best.argmax())]
    for j in back[::-1]:
        path.append(int(j[path[-1]]))
    k = np.array(path[::-1])
    return float(S[np.arange(len(S)), k].mean()), lags[k]


def delay_of(rise: np.ndarray, hits: list[tuple[float, float]]) -> Sound | None:
    """The delay of the sound, from the hits read in the picture: [(seconds, metres from the camera)]. None when
    moments drawn at random between them meet sudden sounds almost as well."""
    if len(hits) < MIN_HITS or rise is None or not len(rise):
        return None
    hits = sorted(hits)
    k = 4  # a hit is timed to about 20 ms, by the ball at its best
    wide = np.max([np.roll(rise, i) for i in range(-k, k + 1)], axis=0)
    t, far = np.array(hits, float).T
    if len(t) >= MANY_HITS:
        about, stands = _one_delay(wide, t, far)
        if stands >= STANDS_OUT:
            got, delay = _best_delay(wide, t, far, about)
            return Sound(rise, t, delay, got, float(wide.mean()))
    got, delay = _best_delay(wide, t, far)
    rng = np.random.default_rng(0)
    by_chance = max(_best_delay(wide, np.sort(rng.uniform(t[0], t[-1], len(t))), far)[0] for _ in range(DRAWS))
    if got < by_chance + MIN_OVER:
        return None
    return Sound(rise, t, delay, got, float(wide.mean()))
