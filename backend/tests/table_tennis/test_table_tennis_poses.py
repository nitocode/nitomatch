"""The poses in half precision on Apple's cards, once they are known to be the same."""

import numpy as np
import pytest

from nitobad import device
from nitobad.detect import Detection
from nitomatch.sports.table_tennis import poses


class Detector:
    """Finds the people it is told, moved by `off` pixels in half precision."""

    rfdetr = False
    off = 0.4

    def __init__(self, half=False):
        self.half, self.calls = half, 0

    def detect(self, frames, imgsz):
        self.calls += 1
        move = self.off if self.half else 0.0
        return [[Detection(np.array(b, float) + move, 0.9, np.zeros((17, 3))) for b in f] for f in frames]


@pytest.fixture
def make(monkeypatch):
    def go(kind, off=0.4):
        monkeypatch.setattr(Detector, "off", off)
        Detector.shared = staticmethod(lambda full=Detector(): full)
        monkeypatch.setattr(poses, "PoseDetector", Detector)
        monkeypatch.setattr(poses.Poses, "_half", None)
        monkeypatch.setattr(device, "current", lambda: device.Device(kind, kind))
        return poses.Poses()

    return go


ONE, NOBODY = [[(100, 100, 160, 300)]], [[]]


def test_other_cards_keep_their_own_precision(make):
    for kind in ("cpu", "cuda:0", "xpu"):
        assert make(kind).half is None


def test_both_are_compared_until_somebody_is_seen_then_half_goes_on_alone(make):
    p = make("mps")
    for pictures in (NOBODY, ONE, ONE, ONE):
        got = p.detect(pictures, 960)
    assert p.full.calls == 2 and p.half.calls == 4
    assert got[0][0].bbox[0] == 100.4


@pytest.mark.parametrize("off", [40.0, float("nan")])
def test_a_card_that_finds_something_else_keeps_full_precision(make, off):
    p = make("mps", off)
    assert p.detect(ONE, 960)[0][0].bbox[0] == 100
    assert p.half is None and p.detect(ONE, 960)[0][0].bbox[0] == 100


def test_the_model_is_kept_for_the_next_match(make):
    first = make("mps")
    assert poses.Poses().half is first.half and not poses.Poses().sure
