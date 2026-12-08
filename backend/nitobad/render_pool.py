"""Drawing the HUD of a video on several processor cores.

Drawing the HUD is Python and NumPy work on the processor, 8 to 15 ms a 1080p frame: on its
own it is slower than decoding and encoding together, and threads do not help (they share
Python's lock). Here worker processes draw while this process decodes, hands out frames and
writes the finished ones to the encoder, in order.

The frames travel through one block of shared memory cut in slots: a frame is copied into a
free slot, a worker draws on it where it lies, and the slot is written to the encoder and
freed. Every worker builds its own `HudRenderer` from the analysis it is given once, at its
start: `HudRenderer.render` depends only on the analysis and the frame number, so the frames
can be drawn in any order and the video comes out the same as drawn by one process.

Workers are started with "spawn" on every system: the parent holds a graphics card context
and threads, which a forked child must not inherit.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
from collections import deque
from multiprocessing import shared_memory

import numpy as np

from .cancel import checkpoint

POLL_S = 0.2  # how often a wait for a frame looks at the cancel token
STUCK_S = 120.0  # no frame drawn in this long: a worker is gone (one frame takes milliseconds)

# filled in each worker by _start
_renderer = None
_memory: shared_memory.SharedMemory | None = None
_slots: np.ndarray | None = None


def usable_cpus() -> int:
    """Processor cores this process may run on (a container's limit included on Linux)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # Windows, macOS
        return os.cpu_count() or 1


def workers_for(wanted: int) -> int:
    """How many drawing processes: `wanted` when it is set (NITOMATCH_RENDER_WORKERS), else
    one per core left once the decoding and writing process has one, at most 4: on an
    8-core laptop (Ryzen 7 7840HS) the video of 92 s of 1080p at 60 frames per second took
    53 s with one process, 36 s with 3 or 4, and 6 were no faster than one, the cores then
    sharing their power and the memory. 1 means no pool."""
    if wanted > 0:
        return wanted
    return max(1, min(4, usable_cpus() - 1))


SHM_SHARE = 0.75  # of the shared memory left, what the frames may take (the recipe needs some too)


def shared_memory_room() -> int | None:
    """Bytes left for shared memory where the system gives it a fixed space: /dev/shm on
    Linux, 64 MB in a Docker container unless it is given more (`shm_size`, `--shm-size`).
    None elsewhere (Windows, macOS), where it comes out of the computer's memory."""
    try:
        st = os.statvfs("/dev/shm")
    except (AttributeError, OSError):
        return None
    return st.f_bavail * st.f_frsize


def fit_shared_memory(workers: int, frame_bytes: int, room: int | None) -> int:
    """No more drawing processes than their frames (3 each) fit in `room`, the shared memory
    left: past it, copying a frame in kills the whole server with a bus error (SIGBUS), which
    Python cannot catch. 1 means no pool: the HUD is then drawn here, more slowly."""
    if room is None or workers <= 1:
        return workers
    fit = int(room * SHM_SHARE) // (3 * frame_bytes)
    return max(1, min(workers, fit))


_failed: BaseException | None = None


def _start(recipe_name: str, recipe_size: int, memory_name: str, shape: tuple[int, ...], n_slots: int) -> None:
    # An error here is kept for the first frame, not raised: a Pool whose workers die while
    # starting starts new ones for ever, and the parent would wait for its frames for ever.
    global _renderer, _memory, _slots, _failed
    try:
        recipe = shared_memory.SharedMemory(name=recipe_name)
        try:
            make_renderer = pickle.loads(bytes(recipe.buf[:recipe_size]))
        finally:
            recipe.close()
        _renderer = make_renderer()
        _memory = shared_memory.SharedMemory(name=memory_name)
        _slots = np.ndarray((n_slots, *shape), np.uint8, buffer=_memory.buf)
    except BaseException as exc:
        _failed = exc


def _draw(slot: int, i: int) -> int:
    if _failed is not None:
        raise RuntimeError(f"a drawing process could not start: {_failed!r}") from _failed
    frame = _slots[slot]
    img = _renderer.render(frame, i)
    if img is not frame:  # drawn on a copy: put it where the parent reads it
        frame[...] = img
    return slot


class RenderPool:
    """`draw(frame, i)` hands a frame out; `finished()` yields the drawn frames in order.
    `make_renderer` builds, in each worker, what draws: an object with `render(frame, i)`
    (for the HUD, `functools.partial(HudRenderer, analysis, hud)`); it must pickle.

        with RenderPool(make_renderer, (H, W, 3), workers) as pool:
            for i, frame in enumerate(frames):
                for img in pool.draw(frame, i):   # frames that are ready, in order
                    writer.write(img)
            for img in pool.finished():
                writer.write(img)

    A drawn frame is a view of shared memory: write it out before asking for the next ones.
    """

    def __init__(self, make_renderer, shape: tuple[int, int, int], workers: int):
        self.n_slots = 3 * workers  # enough for every worker to have one frame ahead
        size = int(np.prod(shape))
        # The renderer's recipe (the analysis, megabytes) goes through shared memory, not with the
        # workers' start: a process being started gets its arguments through a pipe, which the
        # parent fills and the child empties only once it has imported its modules, so the
        # workers would start one after the other (4 s each with the engine imported).
        recipe = pickle.dumps(make_renderer, protocol=pickle.HIGHEST_PROTOCOL)
        self.recipe = shared_memory.SharedMemory(create=True, size=len(recipe))
        self.recipe.buf[: len(recipe)] = recipe
        self.memory = None
        try:
            self.memory = shared_memory.SharedMemory(create=True, size=self.n_slots * size)
            self.slots = np.ndarray((self.n_slots, *shape), np.uint8, buffer=self.memory.buf)
            self.free = deque(range(self.n_slots))
            self.pending: deque = deque()  # (slot, result) in frame order
            self.reusable = None  # the slot of the last frame given out, freed on the next call
            self.pool = mp.get_context("spawn").Pool(
                workers,
                initializer=_start,
                initargs=(self.recipe.name, len(recipe), self.memory.name, shape, self.n_slots),
            )
        except BaseException:
            self._release()
            raise

    def _oldest(self) -> np.ndarray:
        self._recycle()
        slot, result = self.pending.popleft()
        waited = 0.0
        # a worker killed while drawing (out of memory) is replaced, but its frame is never
        # given back: do not wait for it for ever, and let a cancel through meanwhile
        while not result.ready():
            result.wait(POLL_S)
            waited += POLL_S
            checkpoint()
            if waited > STUCK_S:
                raise RuntimeError(f"a drawing process gave no frame for {STUCK_S:.0f} s (killed?)")
        result.get()  # raises what the worker raised
        self.reusable = slot
        return self.slots[slot]

    def _recycle(self) -> None:
        if self.reusable is not None:
            self.free.append(self.reusable)
            self.reusable = None

    def draw(self, frame: np.ndarray, i: int):
        """Hand `frame` out; yields the frames that had to be finished to make room."""
        self._recycle()
        while not self.free:
            yield self._oldest()
            self._recycle()
        slot = self.free.popleft()
        self.slots[slot] = frame
        self.pending.append((slot, self.pool.apply_async(_draw, (slot, i))))
        # the oldest frames already drawn go out now, so that the encoder keeps busy
        while self.pending and self.pending[0][1].ready():
            yield self._oldest()
            self._recycle()

    def finished(self):
        while self.pending:
            yield self._oldest()
        self._recycle()

    def _release(self) -> None:
        self.slots = None
        for block in (self.memory, self.recipe):
            if block is not None:
                block.close()
                block.unlink()

    def close(self) -> None:
        """Stop the workers (at once: anything still being drawn is not wanted any more)."""
        self.pool.terminate()
        self.pool.join()
        self._release()

    def __enter__(self) -> "RenderPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
