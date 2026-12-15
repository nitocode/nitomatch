"""Choice of the compute device and of the video encoder (nitobad/device.py, encoders.py).

Pure logic: runs without PyTorch, a graphics card or ffmpeg."""

import pytest

from nitobad import encoders
from nitobad.device import Device, choose


def test_auto_takes_the_first_accelerator_then_the_cpu():
    assert choose("auto", ["cuda"]) == "cuda"
    assert choose(None, ["mps"]) == "mps"
    assert choose("", ["xpu"]) == "xpu"
    # a machine with two cards (laptop with an NVIDIA card next to Intel graphics)
    assert choose("auto", ["xpu", "cuda"]) == "cuda"
    assert choose("auto", []) == "cpu"


def test_a_forced_device_is_respected():
    assert choose("cpu", ["cuda"]) == "cpu"
    assert choose("CUDA:1", ["cuda"]) == "cuda:1"
    assert choose(" xpu ", ["cuda", "xpu"]) == "xpu"


@pytest.mark.parametrize("wanted", ["cuda", "mps", "xpu:0"])
def test_a_forced_device_that_is_missing_is_an_error_not_a_slow_run(wanted):
    with pytest.raises(ValueError, match="NITOMATCH_DEVICE"):
        choose(wanted, [])


@pytest.mark.parametrize("wanted", ["gpu", "directml", "cuda:x", "cpu:1", "mps:0", "0"])
def test_an_unknown_device_is_refused(wanted):
    with pytest.raises(ValueError, match="expected auto"):
        choose(wanted, ["cuda", "xpu", "mps"])


def test_each_device_in_the_spelling_ultralytics_expects():
    from nitobad.detectors.yolo import device_name

    assert device_name(Device("cuda", "x")) == 0
    assert device_name(Device("cuda:1", "x")) == 1
    assert device_name(Device("xpu", "x")) == "xpu:0"
    assert device_name(Device("mps", "x")) == "mps"
    assert device_name(Device("cpu", "x")) == "cpu"


def test_half_precision_only_where_it_is_proven():
    assert Device("cuda:0", "x").half and Device("cuda:0", "x").accelerated
    assert not Device("mps", "x").half and Device("mps", "x").accelerated
    assert not Device("xpu", "x").half
    assert not Device("cpu", "x").half and not Device("cpu", "x").accelerated


def test_encoder_candidates_per_system():
    assert encoders.candidates("win32") == ["h264_nvenc", "h264_amf", "h264_qsv"]
    assert encoders.candidates("linux") == ["h264_nvenc", "h264_qsv"]
    assert encoders.candidates("darwin") == ["h264_videotoolbox"]


@pytest.mark.parametrize("encoder", ["libx264", "h264_nvenc", "h264_amf", "h264_qsv", "h264_videotoolbox"])
def test_every_encoder_gets_its_own_quality_arguments(encoder):
    args = encoders.quality_args(encoder, 20)
    assert args[:2] == ["-c:v", encoder]
    # a quality setting, never a fixed bitrate (the HUD video can be 720p or 4K)
    assert any(flag in args for flag in ("-crf", "-cq", "-qp_i", "-global_quality", "-q:v"))


def test_a_forced_encoder_that_does_not_work_is_an_error(monkeypatch):
    monkeypatch.setattr(encoders, "works", lambda *a, **k: False)
    encoders.pick.cache_clear()
    with pytest.raises(RuntimeError, match="NITOMATCH_ENCODER"):
        encoders.pick("ffmpeg", "h264_amf")
    # the CPU encoder is never probed: it is the fall-back
    assert encoders.pick("ffmpeg", "libx264") == "libx264"
    encoders.pick.cache_clear()
