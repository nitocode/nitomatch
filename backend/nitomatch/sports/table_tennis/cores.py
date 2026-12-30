"""OpenCV on every core.

Importing Ultralytics turns OpenCV down to one core for the whole process (its training loads pictures from several
processes, which this app never does). Bringing a frame to another size then takes eight times longer: more than to
decode it. The pictures are the same either way.
"""

from __future__ import annotations

from contextlib import contextmanager

import cv2


@contextmanager
def every_core():
    """For the time of the block, OpenCV shares its work between the cores; the other sports find it as it was."""
    before = cv2.getNumThreads()
    cv2.setNumThreads(-1)  # as many as there are
    try:
        yield
    finally:
        cv2.setNumThreads(before if before > 1 else 0)
