"""Which processor runs the neural networks (pose and shuttle).

NitoMatch uses whatever accelerator the installed PyTorch can drive:

- ``cuda``: NVIDIA cards, and AMD cards with a ROCm build of PyTorch (ROCm answers through
  PyTorch's CUDA interface, so both look the same from here);
- ``xpu``: Intel Arc cards and recent Intel integrated graphics;
- ``mps``: Apple silicon;
- ``cpu``: everything else. It works, several times slower.

The first one available is used, in that order. ``NITOMATCH_DEVICE`` forces a choice
(``cuda``, ``cuda:1``, ``xpu``, ``mps``, ``cpu``); ``auto`` is the default.

`choose` is pure so that it can be tested without PyTorch; everything else imports it
only when called.
"""

from __future__ import annotations

import functools
import platform
from collections.abc import Collection
from dataclasses import dataclass

from .config import env_raw

# accelerators in order of preference
ACCELERATORS = ("cuda", "xpu", "mps")
KINDS = ACCELERATORS + ("cpu",)


def choose(wanted: str | None, available: Collection[str]) -> str:
    """The device to use, as a PyTorch device string, given what was asked for and which
    accelerators PyTorch can see. Raises ValueError for a request that cannot be met: a
    silent fall-back to the CPU would hide a broken install behind a ten times slower run.
    """
    wanted = (wanted or "auto").strip().lower()
    if wanted == "auto":
        return next((kind for kind in ACCELERATORS if kind in available), "cpu")
    kind, _, index = wanted.partition(":")
    if kind not in KINDS or (index and not index.isdigit()) or (index and kind in ("cpu", "mps")):
        raise ValueError(f"NITOMATCH_DEVICE={wanted!r}: expected auto, cpu, mps, cuda[:n] or xpu[:n]")
    if kind != "cpu" and kind not in available:
        seen = ", ".join(sorted(available)) or "none"
        raise ValueError(
            f"NITOMATCH_DEVICE={wanted!r}, but this PyTorch build cannot use it (accelerators found: {seen}). "
            "Install the PyTorch build of your graphics card (docs/install.md), or set NITOMATCH_DEVICE=auto."
        )
    return wanted


def available() -> list[str]:
    """Accelerators the installed PyTorch can use on this machine."""
    import torch

    found = []
    if torch.cuda.is_available():
        found.append("cuda")
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        found.append("xpu")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        found.append("mps")
    return found


@dataclass(frozen=True)
class Device:
    spec: str  # PyTorch device string: "cuda:0", "xpu", "mps", "cpu"
    name: str  # for people: "NVIDIA GeForce RTX 4060", "Apple GPU (Metal)", "CPU"

    @property
    def kind(self) -> str:
        return self.spec.partition(":")[0]

    @property
    def index(self) -> int:
        return int(self.spec.partition(":")[2] or 0)

    @property
    def accelerated(self) -> bool:
        return self.kind != "cpu"

    @property
    def half(self) -> bool:
        """Half precision and mixed precision: twice the speed on CUDA and ROCm, where
        they are proven. Left off elsewhere: not every operator has a half kernel on the
        other back-ends, and a wrong pose is worse than a slower one."""
        return self.kind == "cuda"

    @property
    def torch(self):
        import torch

        return torch.device(self.spec)

    @property
    def ultralytics(self) -> int | str:
        """The same device in the spelling Ultralytics expects: an index for CUDA, a
        string for the others."""
        if self.kind == "cuda":
            return self.index
        return f"xpu:{self.index}" if self.kind == "xpu" else self.spec


def _name(spec: str) -> str:
    import torch

    kind, _, index = spec.partition(":")
    try:
        if kind == "cuda":
            return torch.cuda.get_device_name(int(index or 0))
        if kind == "xpu":
            return torch.xpu.get_device_name(int(index or 0))
    except Exception:
        return kind.upper()
    if kind == "mps":
        return "Apple GPU (Metal)"
    return platform.processor() or "CPU"


@functools.lru_cache(maxsize=1)
def current() -> Device:
    """The device every model of this process runs on (decided once)."""
    spec = choose(env_raw("DEVICE"), available())
    return Device(spec, _name(spec))


def empty_cache() -> None:
    """Give the memory PyTorch keeps in its cache back to the driver."""
    import torch

    kind = current().kind
    if kind == "cuda":
        torch.cuda.empty_cache()
    elif kind == "xpu":
        torch.xpu.empty_cache()
    elif kind == "mps":
        torch.mps.empty_cache()
