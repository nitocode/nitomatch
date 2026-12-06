"""Cancelling an analysis.

The job store makes a token for the job it analyses, and sets it when the user cancels.
Nothing is interrupted from outside: every long loop of the analysis calls `checkpoint()`
as it goes round, which raises `Cancelled` once the token is set. The analysis then ends
the ordinary way, through its `finally` blocks, so files are closed, ffmpeg is stopped
and the GPU memory is given back.

The token is not an argument of the pipeline's functions. The worker thread declares it
around the whole run (`with cancellable(token):`) and `checkpoint()` finds it there. The
longest step without a frame loop, the decoding of the score, sits many calls below the
pipeline (events.py, then scoring.py): the token reaches it without going through every
signature on the way. Outside such a block (command line, tools, a 3D scene rebuilt for
the API, the tests of those functions) `checkpoint()` does nothing.
"""

from __future__ import annotations

import subprocess
import threading
from contextlib import contextmanager

# how often a wait on something that cannot be asked (an ffmpeg process) looks at the token
POLL_S = 0.2


class Cancelled(Exception):
    """The user cancelled the analysis: not an error, nothing to report."""


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


# the token of the analysis each thread is running, if any
_running = threading.local()


@contextmanager
def cancellable(token: CancelToken):
    """For the time of the block, `checkpoint()` called from this thread asks `token`."""
    previous = getattr(_running, "token", None)
    _running.token = token
    try:
        yield token
    finally:
        _running.token = previous


def checkpoint() -> None:
    """A place where the analysis can stop: raises `Cancelled` if it was cancelled.
    Cheap enough for a loop over the frames of a video."""
    token = getattr(_running, "token", None)
    if token is not None and token.cancelled:
        raise Cancelled()


def run_process(cmd: list[str]) -> None:
    """Run a command to its end, as subprocess.run(check=True) does, but kill it as soon as
    the analysis is cancelled (an accurate cut of a long video takes ffmpeg minutes)."""
    proc = subprocess.Popen(cmd)
    try:
        while True:
            try:
                code = proc.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                checkpoint()
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    if code != 0:
        raise subprocess.CalledProcessError(code, cmd)
