"""The files of a result, put in place together.

A result is `stats.json`, `tracks.npz`, `scene.npz` (when the shuttle was tracked) and
`output.mp4`. A run writes them under temporary names and gives them their real names only
once the last one, the video, is complete. An analysis that is cancelled or fails while the
job already had a result leaves that result whole, instead of new statistics next to the
old video, or half a video.

A run that corrects the results without drawing the video again (`keep`) leaves the video of
the previous run where it is: the job then says that its video is older than its statistics.
"""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path

RESULT_FILES = ("stats.json", "tracks.npz", "scene.npz", "output.mp4")


@contextmanager
def whole(path: Path):
    """Write a file whole or not at all: `with whole(path) as new:` write at `new`, which takes the place of `path`
    when the block ends well. Half a cache left by a full disk would stop every later run."""
    new = path.with_name(f"{path.stem}.new{path.suffix}")
    try:
        yield new
        _replace(new, path)
    except BaseException:
        new.unlink(missing_ok=True)
        raise


class StagedResult:
    """`with StagedResult(out_dir) as staged:` write each file at `staged.path(name)`; they
    replace the previous result when the block ends, and are deleted when it is left by an
    exception (an error, or the analysis cancelled). `keep`: result files this run does not
    make, which stay as the previous run left them."""

    def __init__(self, out_dir: Path, keep: tuple[str, ...] = ()) -> None:
        self.out_dir = out_dir
        self.keep = tuple(keep)

    def path(self, name: str) -> Path:
        """Where to write `name` for now. The extension stays: ffmpeg and NumPy pick the
        format from it."""
        if name not in RESULT_FILES:
            raise ValueError(f"not a result file: {name}")
        p = self.out_dir / name
        return p.with_name(f"{p.stem}.new{p.suffix}")

    def commit(self) -> None:
        for name in RESULT_FILES:
            new, final = self.path(name), self.out_dir / name
            if name in self.keep:
                continue
            if new.exists():
                _replace(new, final)
            else:
                # not made by this run (no 3D scene without the shuttle): the one of the
                # previous run would not match the new statistics
                final.unlink(missing_ok=True)

    def discard(self) -> None:
        for name in RESULT_FILES:
            try:
                self.path(name).unlink(missing_ok=True)
            except OSError:
                pass  # still held by something: the next run writes over it

    def __enter__(self) -> "StagedResult":
        self.discard()  # left by a run that was killed with the server
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.commit()
        else:
            self.discard()


def _replace(new: Path, final: Path) -> None:
    try:
        new.replace(final)
    except PermissionError:
        # Windows: the file is being read (the previous video, playing in a browser tab),
        # which forbids replacing it but not writing into it
        shutil.copyfile(new, final)
        new.unlink()
