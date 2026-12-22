"""Shots heard on the sound track.

A shuttle hit by a racket makes a short, sharp sound. Filmed near the court or broadcast, a match lets hear most
of its shots, also those the camera does not see (the shuttle behind a player, too fast, too small); in a hall
full of other matches the sound says nothing. The sounds are therefore only used when they agree with the shots
that were seen (see `Heard`): that agreement also gives the delay between sound and picture of the video.

This module finds the sharp sounds; which one is a shot is decided with the rally (events.py)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, sosfilt

from .cancel import checkpoint
from .outputs import whole
from .video import ffmpeg_bin

RATE = 22050  # Hz
HOP = 110  # samples: loudness every 5 ms
BAND_HZ = (1500, 8000)  # voices and steps are lower
AROUND = 201  # loudness is compared with that of the second around
LOUD_DB = 9.0  # a sound stands out by this much
APART_S = 0.15
CHUNK_S = 20

DELAYS_S = (-0.3, 0.4)  # sound against picture: the distance from the camera, and the video's own delay
SAME_S = 0.05  # a sound this close to a shot (delay taken out) is its sound
MIN_SHOTS = 12  # shots seen, to know whether they are heard
# share of them that are, at the best delay: 0.33 to 0.67 on the videos whose shots are heard, 0.14 to 0.19 on
# those filmed among other matches
MIN_HEARD = 0.26
MIN_OVER_CHANCE = 2.5  # ... and how many times the share found at any other delay
FIND_DB = 10.0  # an unseen shot is put on a sound at least this loud
MIDDLE_DB = 16.0  # ... the loudest, less this much per duration away from half way between its neighbours
NEXT_TO_S = 0.25  # no shot this soon after another one


def sharp_sounds(video: str | Path, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The sharp sounds of a video: (times in seconds, how much each stands out in dB). Empty without sound."""
    if cache is not None and cache.exists():
        kept = np.load(cache)
        return kept["times"], kept["db"]
    cmd = [ffmpeg_bin(), "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    band = butter(4, BAND_HZ, "band", fs=RATE, output="sos")
    state = np.zeros((band.shape[0], 2))
    levels = []
    try:
        while True:
            checkpoint()
            raw = proc.stdout.read(CHUNK_S * RATE // HOP * HOP * 2)
            if len(raw) < 2 * HOP:
                break
            x = np.frombuffer(raw[: len(raw) // (2 * HOP) * (2 * HOP)], np.int16).astype(np.float64) / 32768
            y, state = sosfilt(band, x, zi=state)
            levels.append(np.sqrt((y.reshape(-1, HOP) ** 2).mean(axis=1)))
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    times, db = np.zeros(0), np.zeros(0)
    if levels:
        level = np.concatenate(levels)
        over = 20 * np.log10(np.maximum(level, 1e-7) / np.maximum(median_filter(level, AROUND), 1e-6))
        peaks, _ = find_peaks(over, height=LOUD_DB, distance=int(APART_S * RATE / HOP))
        times, db = peaks * HOP / RATE, over[peaks]
    if cache is not None:
        with whole(cache) as new:
            np.savez_compressed(new, times=times, db=db)
    return times, db


@dataclass
class Heard:
    """The sounds of a video whose shots are heard, on the time of its picture."""

    times: np.ndarray  # (s)
    db: np.ndarray
    delay: float  # of the sound (s)
    share: float  # of the shots seen that are heard

    @classmethod
    def trusted(cls, sounds: tuple[np.ndarray, np.ndarray] | None, shots: np.ndarray) -> Heard | None:
        """`shots`: the times of the shots seen. None when the sounds do not go with them."""
        if sounds is None or len(shots) < MIN_SHOTS:
            return None
        times, db = sounds
        if not len(times):
            return None
        delays = np.arange(DELAYS_S[0], DELAYS_S[1] + 1e-9, 0.01)
        share = np.zeros(len(delays))
        for k, d in enumerate(delays):
            at = np.searchsorted(times, shots + d)
            before = np.abs(times[np.clip(at - 1, 0, len(times) - 1)] - shots - d)
            after = np.abs(times[np.clip(at, 0, len(times) - 1)] - shots - d)
            share[k] = np.mean(np.minimum(before, after) <= SAME_S)
        steady = np.convolve(share, np.ones(5) / 5, "same")
        best = int(np.argmax(steady))
        if share[best] < MIN_HEARD or share[best] < MIN_OVER_CHANCE * float(np.median(share)):
            return None
        return cls(times - delays[best], db, float(delays[best]), float(share[best]))

    def between(self, t0: float, t1: float) -> float | None:
        """When a shot was played between two others (at t0 and t1), if it was heard."""
        ok = (self.times > t0 + NEXT_TO_S) & (self.times < t1 - NEXT_TO_S) & (self.db >= FIND_DB)
        if not ok.any():
            return None
        times, db = self.times[ok], self.db[ok]
        return float(times[int(np.argmax(db - MIDDLE_DB * np.abs(times - (t0 + t1) / 2) / (t1 - t0)))])
