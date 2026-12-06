"""Ball tracker options: checkpoints and heatmap threshold (needs PyTorch, skipped without it)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nitobad import shuttle  # noqa: E402  (after the skip: the module imports torch)
from nitobad.shuttle import NET_H, NET_W, InpaintNet, ShuttleTracker, TrackNet, _heatmap_center  # noqa: E402


def _heatmap(blobs):
    """Empty 512x288 heatmap with square blobs: (x, y, half size in pixels, value)."""
    hm = np.zeros((NET_H, NET_W), np.float32)
    for x, y, r, v in blobs:
        hm[y - r : y + r + 1, x - r : x + r + 1] = v
    return hm


def test_default_threshold_is_tracknets():
    # a peak at 0.4 is not the shuttle for the original weights: badminton is unchanged
    assert shuttle.HEATMAP_THRESHOLD == 0.5
    assert _heatmap_center(_heatmap([(100, 50, 3, 0.4)])) is None
    assert _heatmap_center(_heatmap([(100, 50, 3, 0.6)])) == pytest.approx((100.5, 50.5))


def test_lower_threshold_keeps_weaker_peaks():
    assert _heatmap_center(_heatmap([(100, 50, 3, 0.4)]), threshold=0.3) == pytest.approx((100.5, 50.5))
    assert _heatmap_center(_heatmap([(100, 50, 3, 0.2)]), threshold=0.3) is None


def test_largest_blob_wins_above_the_threshold():
    hm = _heatmap([(100, 50, 2, 0.9), (300, 200, 6, 0.35)])
    assert _heatmap_center(hm) == pytest.approx((100.5, 50.5))
    # with a lower threshold the bigger, weaker blob counts too and is the larger one
    assert _heatmap_center(hm, threshold=0.3) == pytest.approx((300.5, 200.5))


def _save_checkpoints(tmp_path, seq_len):
    tracknet = tmp_path / "ball_tracknet.pt"
    inpaint = tmp_path / "ball_inpaint.pt"
    net = TrackNet((seq_len + 1) * 3, seq_len)
    torch.save({"param_dict": {"seq_len": seq_len, "bg_mode": "concat"}, "model": net.state_dict()}, tracknet)
    torch.save({"param_dict": {"seq_len": 16}, "model": InpaintNet().state_dict()}, inpaint)
    return tracknet, inpaint


def test_tracker_loads_the_given_checkpoints(tmp_path):
    tracknet, inpaint = _save_checkpoints(tmp_path, seq_len=4)
    assert ShuttleTracker.available(tracknet, inpaint)
    t = ShuttleTracker(tracknet, inpaint, threshold=0.3)
    assert t.seq_len == 4  # read from the given checkpoint, not the shuttle's (8)
    assert t.inpaint_len == 16
    assert t.threshold == 0.3


def test_missing_checkpoint_is_named(tmp_path):
    tracknet, _ = _save_checkpoints(tmp_path, seq_len=4)
    missing = tmp_path / "nowhere.pt"
    assert not ShuttleTracker.available(tracknet, missing)
    with pytest.raises(FileNotFoundError, match="nowhere.pt"):
        ShuttleTracker(tracknet, missing)
