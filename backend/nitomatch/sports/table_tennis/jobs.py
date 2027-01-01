"""Table tennis analyses as jobs: the badminton store (nitobad/jobs.py: the folder per video, the queue of one GPU worker,
cancelling, corrections without a new analysis) with the table tennis engine, in its own data folder."""

from __future__ import annotations

import json
import time
from pathlib import Path

from nitobad import room
from nitobad.jobs import Engine, JobStore

# what the owner may change once the analysis is done, without analysing the video again (analyse.build)
CORRECTABLE = (
    "point_overrides", "game_scores", "names", "score_start", "games_to_win", "points", "end_at_start", "level", "hands",
    "hud",
)  # fmt: skip


class TableTennisEngine(Engine):
    stages = ("detect", "track", "render")
    uneven = ("track",)  # the board is read in one go

    def validate(self, settings: dict) -> None:
        from .analyse import TableTennisSettings

        TableTennisSettings.from_dict(settings)

    def run(self, video: Path, out_dir: Path, settings: dict, progress, render: bool = True) -> None:
        from .analyse import run

        run(Path(video) if not str(video).startswith("http") else video, out_dir, settings, progress, render=render)

    def condensed(self, video: Path, out_dir: Path, settings: dict, match: dict, progress) -> dict:
        from . import condensed
        from .analyse import TableTennisSettings, part_analysed

        part, _ = part_analysed(video, out_dir, TableTennisSettings.from_dict(settings), progress)
        return condensed.render(part, out_dir, match, settings.get("hud"), progress)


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

    def enqueue(
        self, job_id: str, settings: dict, render: bool = True, redraw: bool = False, only_condensed=False
    ) -> dict:
        with self.lock:
            super().enqueue(job_id, settings, render, redraw)
            return self.update(job_id, only_condensed=only_condensed)

    def draw_condensed(self, job_id: str) -> dict:
        """The condensed match (condensed.py), from the results as they stand; they and the whole video
        are left as they are."""
        from . import condensed

        with self.lock:
            job = self.get(job_id)
            if job["status"] != "done" or not job.get("settings"):
                raise RuntimeError("the analysis is not finished: no video to draw yet")
            match = self._match(job_id)
            if not match["points"]:
                raise ValueError("no point to show")
            room.check(self.root, room.analysis_bytes(job["meta"], None, condensed.seconds(match), False))
            return self.enqueue(job_id, job["settings"], render=False, only_condensed=True)

    def _match(self, job_id: str) -> dict:
        return json.loads((self.dir(job_id) / "match.json").read_text(encoding="utf-8"))

    def _run(self, job_id: str, settings: dict, progress, render: bool) -> None:
        job = self.get(job_id)
        if job.get("only_condensed"):
            made = self.engine.condensed(
                self.video_path(job_id), self.dir(job_id), settings, self._match(job_id), progress
            )
            self.update(job_id, condensed={**made, "made_at": time.time(), "stale": False})
            return
        super()._run(job_id, settings, progress, render)
        if job.get("condensed"):
            from .condensed import stamp

            kept = job["condensed"]
            stale = stamp(self._match(job_id)) != kept["stamp"]
            self.update(job_id, condensed={**kept, "stale": stale})
