"""The players' poses, in half precision on Apple's graphics cards.

There the network reads a picture two and a half times faster in half precision, and finds the same people: the joints
move by a fifth of a pixel. NitoMatch keeps full precision on these cards for all its networks (nitobad/device.py), as
a card may get some operations wrong: here the first people of each video are looked for both ways, and a card that does
not find the same ones goes on in full precision.
"""

from __future__ import annotations

import numpy as np

from nitobad.detect import Detection, PoseDetector

SAME_PX = 6.0  # a box may move by this much; it moves by one or two at most where half precision works


class Poses:
    """`nitobad.detect.PoseDetector`, as quick as the graphics card allows."""

    _half: PoseDetector | None = None  # kept from one match to the next

    def __init__(self):
        from nitobad.device import current

        self.full = PoseDetector.shared()
        self.half = None
        if current().kind == "mps" and not self.full.rfdetr:
            Poses._half = Poses._half or PoseDetector(half=True)
            self.half = Poses._half
        self.sure = False

    def detect(self, frames: list[np.ndarray], imgsz: int) -> list[list[Detection]]:
        if self.half is None:
            return self.full.detect(frames, imgsz)
        found = self.half.detect(frames, imgsz)
        if self.sure:
            return found
        wanted = self.full.detect(frames, imgsz)
        if not all(same(a, b) for a, b in zip(found, wanted)):
            print("[table tennis] half precision does not find the same people here: full precision instead")
            self.half = None
            return wanted
        self.sure = any(wanted)  # an empty picture proves nothing: the next ones will tell
        return found


def same(found: list[Detection], wanted: list[Detection]) -> bool:
    """Whether the people found are those wanted. One the network hardly sees may be missed by either."""
    return all(
        any(np.abs(a.bbox - b.bbox).max() < SAME_PX for b in others)
        for some, others in ((found, wanted), (wanted, found))
        for a in some
        if a.conf > 0.5 or not np.isfinite(a.conf)
    )
