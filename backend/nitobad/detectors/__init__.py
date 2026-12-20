"""The object detectors NitoMatch can run: Ultralytics YOLO (AGPL-3.0) or RF-DETR (Apache-2.0).

The family is told by the model's name: `rfdetr-large`, `rfdetr-keypoint`... run RF-DETR (rfdetr.py), anything else
(`yolo11m.pt`, a path to YOLO weights) runs Ultralytics (yolo.py). `NITOMATCH_DETECTOR` (`yolo` by default, or
`rfdetr`) picks the models every sport uses when none is named. Each library is imported only by the family that
uses it: a machine with RF-DETR alone never loads Ultralytics.
"""

from __future__ import annotations

from pathlib import Path

FAMILIES = ("yolo", "rfdetr")

# The 80 classes YOLO counts 0..79 are COCO's category ids 1..90 with gaps: RF-DETR returns the ids, the sports use
# YOLO's numbering (person 0, sports ball 32).
COCO_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)  # fmt: skip
PERSON, BALL = 0, 32  # in YOLO's numbering


def family(model: str) -> str:
    """`rfdetr` for an RF-DETR model name, `yolo` for anything else."""
    name = Path(str(model)).name.lower()
    return "rfdetr" if name.startswith(("rfdetr", "rf-detr")) else "yolo"


def chosen() -> str:
    """The family set by NITOMATCH_DETECTOR (`yolo` when unset)."""
    from ..config import settings

    name = (settings.detector or "yolo").strip().lower()
    if name not in FAMILIES:
        raise SystemExit(f"NITOMATCH_DETECTOR={settings.detector!r}: use one of {', '.join(FAMILIES)}")
    return name


def fetch(model: str) -> Path:
    """The weights of `model` in NitoMatch's models folder, downloaded first when they are missing: by Ultralytics
    for YOLO, from RF-DETR's own list (checked against its MD5) for RF-DETR. A path to YOLO weights is kept as is."""
    from ..config import MODELS_DIR

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if family(model) == "rfdetr":
        from rfdetr.assets.model_weights import download_pretrain_weights

        from .rfdetr import MODELS

        path = MODELS_DIR / MODELS[model][1]
        download_pretrain_weights(str(path))
        return path
    from ultralytics.utils.downloads import attempt_download_asset

    return Path(attempt_download_asset(model if Path(model).parent != Path(".") else MODELS_DIR / model))
