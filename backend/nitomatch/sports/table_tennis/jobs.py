"""Table tennis analyses as jobs: the badminton store (nitobad/jobs.py: the folder per video, the queue of one GPU worker,
cancelling, corrections without a new analysis) with the table tennis engine, in its own data folder."""

from __future__ import annotations

from pathlib import Path

from nitobad.jobs import Engine, JobStore

# what the owner may change once the analysis is done, without analysing the video again (analyse.build)
CORRECTABLE = (
    "point_overrides", "game_scores", "names", "score_start", "games_to_win", "points", "end_at_start", "level", "hands",
    "hud",
)  # fmt: skip


class TableTennisEngine(Engine):
    def validate(self, settings: dict) -> None:
        from .analyse import TableTennisSettings

        TableTennisSettings.from_dict(settings)

    def run(self, video: Path, out_dir: Path, settings: dict, progress, render: bool = True) -> None:
        from .analyse import run

        run(Path(video) if not str(video).startswith("http") else video, out_dir, settings, progress, render=render)


class TableTennisStore(JobStore):
    def __init__(self, root: Path, video_folders: tuple[Path, ...] | list[Path] = ()) -> None:
        super().__init__(root, TableTennisEngine())
        # folders of other disks (NITOMATCH_VIDEOS): what an import names is read there, or in the data folder
        self.video_folders = [Path(folder).resolve() for folder in video_folders]

    def here(self, path: str, suffixes: set[str]) -> Path:
        """A file an import may name: in the data folder or a folder given with NITOMATCH_VIDEOS."""
        given = Path(path)
        full = (given if given.is_absolute() else self.root / path).resolve()
        allowed = [self.root.resolve(), *self.video_folders]
        if not path or full.suffix.lower() not in suffixes or not any(base in full.parents for base in allowed):
            raise ValueError(f"not a file NitoMatch may use: {path}")
        if not full.is_file():
            raise LookupError(f"no such file: {path}")
        return full

    def redraw(self, job_id: str, hud: dict | None = None) -> dict:
        """The video of a finished match drawn again, with this HUD from now on when one is given."""
        with self.lock:
            job = self.get(job_id)
            if hud is None or job["status"] != "done" or not job.get("settings"):
                return super().redraw(job_id)
            return self.enqueue(job_id, {**job["settings"], "hud": hud}, redraw=True)

    def correct(self, job_id: str, changes: dict) -> dict:
        with self.lock:
            job = self.get(job_id)
            if job["status"] != "done" or not job.get("settings"):
                raise RuntimeError("the analysis is not finished: nothing to correct yet")
            unknown = sorted(set(changes) - set(CORRECTABLE))
            if unknown:
                raise ValueError(f"cannot be corrected without a new analysis: {', '.join(unknown)}")
            return self.enqueue(job_id, {**job["settings"], **changes}, render=False)
