"""Install the PyTorch build that matches this machine's graphics card.

Called by setup.ps1 and setup.sh with the Python of the virtual environment:

    python scripts/install_torch.py                  # look at the graphics cards and choose
    python scripts/install_torch.py --variant cpu    # or choose yourself
    python scripts/install_torch.py --dry-run        # only say what would be installed

Variants:
    cuda   NVIDIA cards
    rocm   AMD cards on Linux
    xpu    Intel Arc cards and Intel Core Ultra graphics
    mps    Apple silicon (the standard macOS build)
    cpu    no graphics card: everything works, several times slower
    skip   leave PyTorch alone (you installed a build yourself, see docs/install.md)

AMD cards on Windows have no build on PyTorch's own index: AMD publishes one for its
recent cards (see AMD_WINDOWS_GUIDE). The CPU build is installed meanwhile, so that
NitoMatch works; follow AMD's guide, then run the setup again with the variant "skip".

Standard library only: it runs before anything else is installed.
"""

from __future__ import annotations

import argparse
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

INDEX = "https://download.pytorch.org/whl/"
# The CUDA and ROCm versions of the wheels. Older ones leave PyTorch's index with time:
# when pip finds nothing, pick the current names on https://pytorch.org/get-started/locally/
CUDA = "cu126"
ROCM = "rocm7.2"
AMD_WINDOWS_GUIDE = (
    "https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html"
)
VARIANTS = ("auto", "cuda", "rocm", "xpu", "mps", "cpu", "skip")
PACKAGES = ["torch", "torchvision"]


@dataclass(frozen=True)
class Plan:
    variant: str
    # arguments after "pip install"; None = install nothing
    pip: list[str] | None
    note: str = ""


def plan(system: str, machine: str, cards: list[str], variant: str = "auto") -> Plan:
    """What to install on a system ("Windows", "Linux", "Darwin") with these graphics
    cards (their names, as the system reports them)."""
    names = " | ".join(cards).lower()
    nvidia = "nvidia" in names
    amd = bool(re.search(r"\bamd\b|radeon|advanced micro devices", names))
    # only the Intel graphics PyTorch supports: Arc cards and the Arc graphics of Core Ultra
    intel = "intel" in names and "arc" in names

    if variant == "auto":
        if system == "Darwin":
            variant = "mps" if machine == "arm64" else "cpu"
        elif nvidia:
            variant = "cuda"
        elif amd and system == "Linux":
            variant = "rocm"
        elif intel:
            variant = "xpu"
        elif amd:
            return Plan(
                "cpu",
                _indexed("cpu"),
                (
                    "AMD graphics card on Windows: PyTorch's index has no build for it, so the CPU build is "
                    f"installed for now. AMD publishes a build for its recent cards: {AMD_WINDOWS_GUIDE}\n"
                    'Install it in backend/.venv, then run the setup again with the PyTorch variant "skip".'
                ),
            )
        else:
            variant = "cpu"

    if variant == "skip":
        return Plan("skip", None, "PyTorch left as it is.")
    if variant == "mps" or system == "Darwin":
        # macOS has one build: it drives Apple silicon by itself
        return Plan("mps" if machine == "arm64" else "cpu", list(PACKAGES))
    if variant == "cuda":
        return Plan("cuda", _indexed(CUDA))
    if variant == "rocm":
        if system != "Linux":
            raise ValueError(f"the ROCm build on PyTorch's index is for Linux; on Windows see {AMD_WINDOWS_GUIDE}")
        return Plan(
            "rocm",
            _indexed(ROCM),
            (
                "AMD ROCm needs the amdgpu driver on the host and your user in the render/video group, "
                "so PyTorch can open the card (see docs/install.md)."
            ),
        )
    if variant == "xpu":
        return Plan("xpu", _indexed("xpu"))
    if variant == "cpu":
        return Plan("cpu", _indexed("cpu"))
    raise ValueError(f"unknown PyTorch variant {variant!r}: expected one of {', '.join(VARIANTS)}")


def _indexed(name: str) -> list[str]:
    return [*PACKAGES, "--index-url", INDEX + name]


def graphics_cards(system: str) -> list[str]:
    """Names of the graphics cards of this machine, best effort (an empty list when the
    system does not say)."""
    try:
        if system == "Windows":
            out = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"])
            return [line.strip() for line in out.splitlines() if line.strip()]
        if system == "Linux":
            cards = []
            if shutil.which("nvidia-smi") and _run(["nvidia-smi", "-L"]).strip():
                cards.append("NVIDIA")
            if shutil.which("lspci"):
                cards += [
                    line.split(": ", 1)[-1]
                    for line in _run(["lspci"]).splitlines()
                    if re.search(r"VGA|3D controller|Display controller", line)
                ]
            else:
                # PCI vendor ids of the display devices: no card name, enough to tell the maker
                makers = {"0x10de": "NVIDIA", "0x1002": "AMD Radeon", "0x8086": "Intel"}
                for vendor in Path("/sys/class/drm").glob("card*/device/vendor"):
                    cards.append(makers.get(vendor.read_text().strip(), ""))
            return [card for card in cards if card]
    except Exception:
        pass
    return []


def _run(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", choices=VARIANTS, default="auto")
    parser.add_argument("--dry-run", action="store_true", help="only say what would be installed")
    args = parser.parse_args()

    system, machine = platform.system(), platform.machine().lower()
    cards = graphics_cards(system) if args.variant == "auto" else []
    try:
        chosen = plan(system, machine, cards, args.variant)
    except ValueError as exc:
        print(f"install_torch: {exc}", file=sys.stderr)
        return 2
    if cards:
        print("Graphics cards found: " + ", ".join(cards))
    print(f"PyTorch build: {chosen.variant}")
    if chosen.note:
        print(chosen.note)
    if chosen.pip is None:
        return 0
    command = [sys.executable, "-m", "pip", "install", *chosen.pip]
    if args.dry_run:
        print("Would run: " + " ".join(command))
        return 0
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main())
