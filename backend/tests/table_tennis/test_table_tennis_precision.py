"""The ball's network in half precision on a Mac: the same ball, or full precision again."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nitobad import device, wasb_net  # noqa: E402
from nitomatch.sports.table_tennis import ball  # noqa: E402


@pytest.fixture
def detector(tmp_path, monkeypatch):
    """`detector(kind, half)`: one that takes the processor for a graphics card of this kind."""
    torch.manual_seed(1)
    weights = tmp_path / "model.pt"
    torch.save({"model_state_dict": wasb_net.build().state_dict()}, weights)

    def make(kind, half=False):
        monkeypatch.setattr(device, "current", lambda: SimpleNamespace(spec="cpu", kind=kind, half=half))
        return ball.BallDetector(weights)

    return make


def look(det):
    crops = list(np.random.default_rng(1).integers(0, 255, (3, 64, 64, 3), np.uint8))
    return det.find(crops, [(0, 1, 2)], [(0, 0)])[0]


def test_the_other_networks_of_a_mac_keep_full_precision():
    assert not device.Device("mps", "x").half


def test_a_mac_finds_the_same_in_half_precision(detector):
    det, full = detector("mps"), detector("cpu")
    assert det.half and not full.half
    a, b = look(det), look(full)
    assert det.half and det.full is None  # looked at once, then forgotten
    assert a == pytest.approx(b, abs=0.05)


@pytest.mark.parametrize("wrong", [float("nan"), 0.5])
def test_a_mac_that_gets_it_wrong_goes_back_to_full_precision(detector, monkeypatch, wrong):
    det, expected = detector("mps"), look(detector("cpu"))
    net = det.net
    det.net = lambda x: {0: net(x)[0] + wrong}
    for _ in range(2):
        assert np.array_equal(look(det), expected)
    assert not det.half and next(det.net.parameters()).dtype == torch.float32


def test_other_cards_are_left_as_they_were(detector):
    assert detector("cuda", half=True).half and detector("cuda", half=True).full is None
    assert not detector("xpu").half and not detector("cpu").half
