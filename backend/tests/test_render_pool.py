"""Drawing frames on several processes (nitobad/render_pool.py): every frame comes out once, in
order, drawn, whatever order the workers finish in; an error in a worker reaches the caller."""
import time

import numpy as np
import pytest

from nitobad.render_pool import RenderPool, workers_for

SHAPE = (6, 8, 3)


class Stamp:
    """Writes the frame number on the frame; some frames take longer, so they finish out of order."""

    def render(self, frame, i):
        if i % 3 == 0:
            time.sleep(0.02)
        frame[0, 0, 0] = i % 256
        frame[0, 0, 1] = 7
        return frame


class Copying:
    """Draws on a new picture, as a renderer that does not draw in place."""

    def render(self, frame, i):
        out = frame.copy()
        out[1, 1] = (1, 2, 3)
        return out


class Broken:
    def render(self, frame, i):
        if i == 5:
            raise ValueError("cannot draw frame 5")
        return frame


def frames(n):
    for i in range(n):
        f = np.full(SHAPE, 100, np.uint8)
        f[2, 2, 2] = i % 256   # which frame it was
        yield f


def drawn(pool, n):
    out = []
    for i, frame in enumerate(frames(n)):
        for img in pool.draw(frame, i):
            out.append(img.copy())
    for img in pool.finished():
        out.append(img.copy())
    return out


def test_every_frame_comes_out_once_in_order_and_drawn():
    with RenderPool(Stamp, SHAPE, 3) as pool:
        out = drawn(pool, 40)
    assert len(out) == 40
    assert [int(f[2, 2, 2]) for f in out] == list(range(40))      # the right picture
    assert [int(f[0, 0, 0]) for f in out] == list(range(40))      # drawn as frame i
    assert all(f[0, 0, 1] == 7 for f in out)


def test_a_renderer_that_returns_a_new_picture_is_written_back():
    with RenderPool(Copying, SHAPE, 2) as pool:
        out = drawn(pool, 10)
    assert all(tuple(f[1, 1]) == (1, 2, 3) for f in out)
    assert [int(f[2, 2, 2]) for f in out] == list(range(10))


def test_an_error_while_drawing_reaches_the_caller():
    with pytest.raises(ValueError, match="frame 5"):
        with RenderPool(Broken, SHAPE, 2) as pool:
            drawn(pool, 20)


def cannot_start():
    raise ImportError("no fonts here")


def test_a_worker_that_cannot_start_fails_the_render_instead_of_hanging():
    with pytest.raises(RuntimeError, match="could not start"):
        with RenderPool(cannot_start, SHAPE, 2) as pool:
            drawn(pool, 5)


def test_how_many_workers():
    assert workers_for(5) == 5          # NITOMATCH_RENDER_WORKERS wins
    assert 1 <= workers_for(0) <= 4
