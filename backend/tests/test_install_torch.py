"""Which PyTorch build the setup installs for which machine (scripts/install_torch.py)."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "install_torch.py"
spec = importlib.util.spec_from_file_location("install_torch", SCRIPT)
install_torch = importlib.util.module_from_spec(spec)
sys.modules["install_torch"] = install_torch  # dataclasses look their module up by name
spec.loader.exec_module(install_torch)
plan = install_torch.plan

NVIDIA = "NVIDIA GeForce RTX 4060 Laptop GPU"
RADEON = "AMD Radeon RX 7800 XT"
ARC = "Intel(R) Arc(TM) A750 Graphics"
OLD_INTEL = "Intel(R) UHD Graphics 630"


def index(p):
    return p.pip[p.pip.index("--index-url") + 1].rsplit("/", 1)[-1] if "--index-url" in p.pip else None


@pytest.mark.parametrize(
    ("system", "machine", "cards", "variant", "wheels"),
    [
        ("Windows", "amd64", [NVIDIA], "cuda", install_torch.CUDA),
        ("Linux", "x86_64", [NVIDIA], "cuda", install_torch.CUDA),
        # a laptop with two cards: the NVIDIA one does the work
        ("Windows", "amd64", ["AMD Radeon(TM) 780M", NVIDIA], "cuda", install_torch.CUDA),
        ("Linux", "x86_64", ["Advanced Micro Devices, Inc. [AMD/ATI] Navi 32"], "rocm", install_torch.ROCM),
        ("Windows", "amd64", [ARC], "xpu", "xpu"),
        ("Linux", "x86_64", [ARC], "xpu", "xpu"),
        # Intel graphics that PyTorch does not drive: the CPU build, not a useless big one
        ("Windows", "amd64", [OLD_INTEL], "cpu", "cpu"),
        ("Linux", "x86_64", [], "cpu", "cpu"),
        ("Darwin", "arm64", [], "mps", None),
        ("Darwin", "x86_64", [], "cpu", None),
    ],
)
def test_auto(system, machine, cards, variant, wheels):
    p = plan(system, machine, cards)
    assert p.variant == variant
    assert p.pip[:2] == ["torch", "torchvision"]
    assert index(p) == wheels


def test_amd_on_windows_gets_the_cpu_build_and_the_way_to_amd_s_own():
    p = plan("Windows", "amd64", [RADEON])
    assert p.variant == "cpu" and index(p) == "cpu"
    assert install_torch.AMD_WINDOWS_GUIDE in p.note and "skip" in p.note


def test_a_forced_variant_wins_over_what_is_found():
    assert plan("Windows", "amd64", [NVIDIA], "cpu").variant == "cpu"
    assert index(plan("Linux", "x86_64", [], "xpu")) == "xpu"
    skipped = plan("Windows", "amd64", [NVIDIA], "skip")
    assert skipped.pip is None


def test_impossible_requests_are_refused():
    with pytest.raises(ValueError, match="Linux"):
        plan("Windows", "amd64", [RADEON], "rocm")
    with pytest.raises(ValueError, match="unknown"):
        plan("Linux", "x86_64", [], "directml")
