"""Tennis analyses as jobs: the badminton store (nitobad/jobs.py: the folder per video, the queue of one GPU worker,
cancelling, corrections without a new analysis) with the tennis engine, in its own data folder."""

from __future__ import annotations

from pathlib import Path

from nitobad.jobs import Engine, JobStore

# what the owner may change once the analysis is done, without analysing the video again (analyse.build)
CORRECTABLE = ("point_overrides", "names", "score_start", "format", "near_at_start", "level", "hands", "hud")


class TennisEngine(Engine):
    def validate(self, settings: dict) -> None:
        from .analyse import TennisSettings

        TennisSettings.from_dict(settings)

    def run(self, video: Path, out_dir: Path, settings: dict, progress, render: bool = True) -> None:
        from .analyse import run

        run(Path(video) if not str(video).startswith("http") else video, out_dir, settings, progress, render=render)


class TennisStore(JobStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root, TennisEngine())

    def correct(self, job_id: str, changes: dict) -> dict:
        with self.lock:
            job = self.get(job_id)
            if job["status"] != "done" or not job.get("settings"):
                raise RuntimeError("the analysis is not finished: nothing to correct yet")
            unknown = sorted(set(changes) - set(CORRECTABLE))
            if unknown:
                raise ValueError(f"cannot be corrected without a new analysis: {', '.join(unknown)}")
            return self.enqueue(job_id, {**job["settings"], **changes}, render=False)
