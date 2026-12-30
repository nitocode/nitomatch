"""How long an analysis still takes, from the speed it really goes at on this computer. Shared by every sport: each
analysis shown to the user must give this time (docs/architecture.md, "The time left").

`Pace` is for the sports whose analysis is one run of stages (the job store of jobs.py: badminton, tennis, table
tennis, and any sport built on it). The stages follow one another, the last one drawing the video (`render`). Those to
come are taken from the last analysis made here, kept in `pace.json` as seconds per billion pixels of video: a longer
or a larger video takes longer. The one running is timed on what it has done so far, and near its start on the last
analysis too, unless their speeds are far apart. On a computer's first analysis the stages to come are not known, and
the time told is a least (`sure` is false).

`StepPace` is for the sports whose analysis is a list of steps, each a command (volleyball, the goalkeeper): the same
idea, with seconds per second of video for each kind of step.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

from nitobad.outputs import whole

STAGES = ("detect", "track", "render")  # the engine's own, when it does not say (jobs.Engine.stages)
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

    def __init__(
        self,
        path: Path,
        clock: Callable[[], float] = time.monotonic,
        stages: tuple[str, ...] = STAGES,
        uneven: tuple[str, ...] = ("track",),
    ) -> None:
        """`uneven`: the stages that do not go at one speed, timed on the last analysis only."""
        self.path, self.clock, self.stages, self.uneven = path, clock, stages, uneven
        self.lock = threading.Lock()
        self.job: str | None = None
        self.rates = _kept(path, stages)

    def begin(self, job: str, size: float) -> None:
        with self.lock:
            self.job, self.size = job, size
            self.stage: str | None = None
            self.read: set[str] = set()  # the stages that did their work, not taken from what an earlier run kept
            self.first = self.last = (self.clock(), 0.0)

    def told(self, stage: str, frac: float) -> None:
        """What the analysis says of itself (its `progress`)."""
        if stage not in self.stages:
            return
        now = self.clock()
        with self.lock:
            if stage != self.stage:
                self._ended(now)
                self.stage, self.first = stage, (now, frac)
            elif self.first[1] == 0.0 and stage == "detect" and 0.0 < frac < 1.0:
                self.first = (now, frac)  # the models are loaded and the part chosen is cut: the reading starts here
            if 0.0 < frac < 1.0:
                self.read.add(stage)
            self.last = (now, frac)

    def end(self, done: bool) -> None:
        """The analysis is over; `done`: to its end, so its speed is kept for the next one."""
        with self.lock:
            if done:
                self._ended(self.clock())
                _keep(self.path, self.rates)
            self.job = None

    def _ended(self, now: float) -> None:
        # `track` may say nothing on its way: it did its work when the video was read in the same run
        did = self.stage in self.read or self.stage == "render" or (self.stage == "track" and "detect" in self.read)
        if self.stage and self.size and did:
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
            if self.stage not in self.uneven and f1 - f0 >= ENOUGH:
                own = (t1 - t0) / (f1 - f0)
                here = own * (1 - f1) - (now - t1)
                if known and 1 / ALIKE < own / known < ALIKE:
                    # a stage does not go evenly: at its start the last analysis tells more than its own speed
                    before = (1 - f1) ** 2
                    here = (1 - before) * here + before * (known - (now - t0))
            after = [self.rates.get(k) for k in self.stages[self.stages.index(self.stage) + 1 :]]
            told = [max(0.0, here)] if here is not None else []
            told += [r * self.size for r in after if r is not None]
            if here is None and self.stage == "detect" or not told:
                return {"s": None, "sure": False}  # the longest stage is not known: a time without it would say nothing
            return {"s": round(sum(told)), "sure": here is not None and None not in after}


class StepPace:
    """The time a list of steps still takes (each with `kind`, `video_s`, `state`, `progress`, `duration_s`)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.rates = _kept(path, None)

    def learn(self, step) -> None:
        """A step that went well: its speed, for the next time."""
        if not step.kind or step.duration_s is None:
            return
        with self.lock:
            self.rates[step.kind] = step.duration_s / (step.video_s or 1.0)  # no video: the step's seconds
            _keep(self.path, self.rates)

    def left(self, steps: list) -> dict:
        """{"s": seconds left, "sure": whether every step to come is known}; `s` is None when nothing can be said yet."""
        seconds, sure, said = 0.0, True, False
        for step in steps:
            if step.state not in ("waiting", "running"):
                continue
            done = step.progress or 0.0
            rate = self.rates.get(step.kind)
            if step.state == "running" and done >= ENOUGH and step.duration_s:
                seconds += step.duration_s * (1 - done) / done
            elif rate is not None:
                planned = rate * (step.video_s or 1.0)
                spent = step.duration_s or 0.0 if step.state == "running" else 0.0
                seconds += max(0.0, planned - spent)
            else:
                sure = False
                if step.video_s:  # a long step not known: a time without it would say nothing
                    return {"s": None, "sure": False}
                continue
            said = True
        return {"s": round(seconds), "sure": sure} if said else {"s": None, "sure": False}


def _kept(path: Path, names: tuple[str, ...] | None) -> dict[str, float]:
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        return {k: float(v) for k, v in kept.items() if names is None or k in names}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _keep(path: Path, rates: dict[str, float]) -> None:
    try:
        with whole(path) as new:
            new.write_text(json.dumps({k: round(v, 6) for k, v in rates.items()}), encoding="utf-8")
    except OSError:
        pass  # only an estimate: never a reason for an analysis to fail
