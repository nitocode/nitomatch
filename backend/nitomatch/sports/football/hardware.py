"""Which machine are we on, and how hard can it work: picks detection settings from the graphics card.

The compute device is the one every sport of NitoMatch uses (`nitobad.device`: any card the installed PyTorch
can drive, or the CPU; NITOMATCH_DEVICE forces one). `--profile auto` chooses the settings below from it, so the
same command works on a PC without a usable card (quick tests on short clips) and on one with 8 GB.
"""

import dataclasses
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    name: str
    device: str | int  # as Ultralytics spells it; "cpu" until `resolve` puts this machine's accelerator
    model: str  # detection weights (YOLO) or model name (rfdetr-*)
    imgsz: int  # detection input size (pixels: YOLO's long side, RF-DETR's square)
    stride: int  # analyse 1 frame out of `stride`
    half: bool  # half precision (set by `resolve`: only where the accelerator is proven with it)
    expected_fps: float  # video frames handled per second, rough, to estimate run times
    note: str


PROFILES = {
    "cpu": Profile(
        "cpu", "cpu", "yolo11n.pt", 960, 2, False, 6.0, "no usable graphics card: quick tests on short clips"
    ),
    "gpu-small": Profile(
        "gpu-small", "cpu", "yolo11s.pt", 1280, 1, False, 12.0, "graphics card with less than 6 GB of memory"
    ),
    # measured on a laptop card with 8 GB: ~50 frames/s on 720p clips (5 min of video in 2.5 min)
    "gpu": Profile("gpu", "cpu", "yolo11m.pt", 1280, 1, False, 45.0, "graphics card with 6 GB of memory or more"),
}


# NITOMATCH_DETECTOR=rfdetr: RF-DETR (Apache-2.0). Large at 1280 px finds the players a crowd hides better than
# YOLO11m (68 % against 56 % on SportsMOT, half the flicker) and the ball about as often (38 % of the frames of the
# B14 test against 36 %); at 704 px it loses the ball. On a laptop RTX 4060 (8 GB), PyTorch, half precision, batches
# of 8: 18 to 20 frames a second at 1280 px against YOLO11m's 19 (1080p and 1440p clips of the B14 test).
# On a full-size pitch each picture is looked at in tiles, at the size the model was trained at (formats.py says
# the tiles, nitobad/detectors/rfdetr.py why): `imgsz` is then not used.
RFDETR_PROFILES = {
    "cpu": Profile(
        "cpu", "cpu", "rfdetr-nano", 384, 2, False, 4.0, "no usable graphics card: quick tests on short clips"
    ),
    "gpu-small": Profile(
        "gpu-small", "cpu", "rfdetr-medium", 704, 1, False, 12.0, "graphics card with less than 6 GB of memory"
    ),
    "gpu": Profile("gpu", "cpu", "rfdetr-large", 1280, 1, False, 18.0, "graphics card with 6 GB of memory or more"),
}


def profiles() -> dict[str, Profile]:
    """The profiles of the detector family chosen (NITOMATCH_DETECTOR)."""
    from nitobad.detectors import chosen

    return RFDETR_PROFILES if chosen() == "rfdetr" else PROFILES


def pick_profile(accelerated: bool, vram_gb: float | None) -> Profile:
    found = profiles()
    if not accelerated:
        return found["cpu"]
    if vram_gb is not None and vram_gb < 6:
        return found["gpu-small"]
    return found["gpu"]


def _ffmpeg() -> str | None:
    from .video import ffmpeg_exe

    return ffmpeg_exe()


def _memory_gb(chosen) -> float | None:
    """The card's memory, where PyTorch can tell (None: unknown, the profile of a large card is used)."""
    try:
        import torch

        if chosen.kind == "cuda":
            return round(torch.cuda.get_device_properties(chosen.index).total_memory / 1024**3, 1)
        if chosen.kind == "xpu":
            return round(torch.xpu.get_device_properties(chosen.index).total_memory / 1024**3, 1)
    except Exception:
        pass
    return None


def system_info() -> dict:
    """Python, ffmpeg, PyTorch and graphics card facts. Works without PyTorch installed."""
    info = {
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "cpu_threads": os.cpu_count(),
        "ffmpeg": _ffmpeg(),
        "torch": None,
        "accelerated": False,
        "device": "cpu",
        "half": False,
        "gpu": None,
        "vram_gb": None,
    }
    try:
        import torch
    except ImportError:
        return info
    info["torch"] = torch.__version__
    from nitobad import device  # the device every sport runs on (decided once per process)
    from nitobad.detectors.yolo import device_name  # the spelling the profiles keep (RF-DETR reads nitobad.device)

    chosen = device.current()
    if chosen.accelerated:
        info.update(
            accelerated=True, device=device_name(chosen), half=chosen.half, gpu=chosen.name, vram_gb=_memory_gb(chosen)
        )
    return info


def resolve(name: str = "auto") -> Profile:
    """The profile to use, with this machine's device in it."""
    info = system_info()
    if name == "auto":
        profile = pick_profile(info["accelerated"], info["vram_gb"])
    elif name in profiles():
        profile = profiles()[name]
    else:
        raise SystemExit(f"unknown profile {name!r}: auto, {', '.join(profiles())}")
    if profile.name == "cpu":
        return profile
    return dataclasses.replace(profile, device=info["device"], half=info["half"])


def weights(model: str) -> str:
    """Where the detection weights are: NitoMatch's models folder (Ultralytics downloads them there on first use),
    or the path given when it is one."""
    if Path(model).parent != Path("."):
        return model
    from nitobad.config import MODELS_DIR

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return str(MODELS_DIR / model)
