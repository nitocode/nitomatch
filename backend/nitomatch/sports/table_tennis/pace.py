"""How long an analysis still takes, from the speed it really goes at on this computer.

Three stages follow one another: the ball and the players (`detect`), the points and the umpire's board (`track`), the
drawing of the video (`render`). Those to come are taken from the last analysis made here, kept in `pace.json` as
seconds per billion pixels of video: a longer or a larger video takes longer. The one running is timed on what it has
done so far, and near its start on the last analysis too, unless their speeds are far apart. On a computer's first
analysis the stages to come are not known, and the time told is a least (`sure` is false).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

from nitobad.outputs import whole

STAGES = ("detect", "track", "render")
ENOUGH = 0.03  # of a stage, done before its own speed is believed
ALIKE = 1.5  # times faster or slower than the last analysis: beyond, only the stage's own speed is believed


def pixels(meta: dict, trim: list | None = None) -> float:
    """The size of the part analysed, in billions of pixels."""
    total = float(meta["duration_s"])
    start = max(0.0, float(trim[0] or 0.0)) if trim else 0.0
    end = min(total, float(trim[1])) if trim and len(trim) > 1 and trim[1] else total
    return max(0.0, end - start) * meta["fps"] * meta["width"] * meta["height"] / 1e9


class Pace:
    """The analysis running now, one at a time (jobs.py)."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.monotonic) -> None:
        self.path, self.clock = path, clock
        self.lock = threading.Lock()
        self.job: str | None = None
        try:
            kept = json.loads(path.read_text(encoding="utf-8"))
            self.rates = {k: float(kept[k]) for k in STAGES if k in kept}
        except (OSError, ValueError, TypeError, AttributeError):
            self.rates = {}

    def begin(self, job: str, size: float) -> None:
        with self.lock:
            self.job, self.size = job, size
            self.stage: str | None = None
            self.fresh = False  # the video was read, not taken from what an earlier run kept
            self.first = self.last = (self.clock(), 0.0)

    def told(self, stage: str, frac: float) -> None:
        """What the analysis says of itself (its `progress`)."""
        if stage not in STAGES:
            return
        now = self.clock()
        with self.lock:
            if stage != self.stage:
                self._ended(now)
                self.stage, self.first = stage, (now, frac)
            elif self.first[1] == 0.0 and stage == "detect" and 0.0 < frac < 1.0:
                self.first = (now, frac)  # the models are loaded and the part chosen is cut: the reading starts here
            self.fresh |= stage == "detect" and 0.0 < frac < 1.0
            self.last = (now, frac)

    def end(self, done: bool) -> None:
        """The analysis is over; `done`: to its end, so its speed is kept for the next one."""
        with self.lock:
            if done:
                self._ended(self.clock())
                try:
                    with whole(self.path) as new:
                        new.write_text(json.dumps({k: round(v, 4) for k, v in self.rates.items()}), encoding="utf-8")
                except OSError:
                    pass  # only an estimate: never a reason for an analysis to fail
            self.job = None

    def _ended(self, now: float) -> None:
        if self.stage and self.size and (self.fresh or self.stage == "render"):
            self.rates[self.stage] = (now - self.first[0]) / self.size

    def left(self, job: str) -> dict | None:
        """{"s": seconds left, "sure": whether every stage to come is known}; `s` is None when nothing can be said yet.
        None for a job that is not timed: a correction."""
        with self.lock:
            if job != self.job:
                return None
            if self.stage is None:
                return {"s": None, "sure": False}
            now, (t0, f0), (t1, f1) = self.clock(), self.first, self.last
            known = self.rates[self.stage] * self.size if self.stage in self.rates else None
            here = None if known is None else known - (now - t0)
            if self.stage != "track" and f1 - f0 >= ENOUGH:  # `track` does not go at one speed
                own = (t1 - t0) / (f1 - f0)
                here = own * (1 - f1) - (now - t1)
                if known and 1 / ALIKE < own / known < ALIKE:
                    # a stage does not go evenly: at its start the last analysis tells more than its own speed
                    before = (1 - f1) ** 2
                    here = (1 - before) * here + before * (known - (now - t0))
            after = [self.rates.get(k) for k in STAGES[STAGES.index(self.stage) + 1 :]]
            told = [max(0.0, here)] if here is not None else []
            told += [r * self.size for r in after if r is not None]
            if here is None and self.stage == "detect" or not told:
                return {"s": None, "sure": False}  # the longest stage is not known: a time without it would say nothing
            return {"s": round(sum(told)), "sure": here is not None and None not in after}
