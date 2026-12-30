"""Paths and tunable settings (override with NITOMATCH_* environment variables)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import data_folder

ENV_PREFIX = "NITOMATCH_"


def env_raw(name: str) -> str | None:
    """Value of the environment variable NITOMATCH_<name>, or None when it is not set."""
    return os.environ.get(ENV_PREFIX + name) or None


BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
# where the videos sent and the analyses go, and who said it: "environment", "chosen" (.env) or "default"
DATA_DIR, DATA_SOURCE = data_folder.current()
JOBS_DIR = DATA_DIR / "jobs"
MODELS_DIR = Path(env_raw("MODELS_DIR") or BACKEND_DIR / "models")
KNOWLEDGE_DIR = ROOT_DIR / "knowledge"


def _env(name: str, default):
    raw = env_raw(name)
    if raw is None:
        return default
    return type(default)(raw)


def _installed_detector() -> str:
    """The family when NITOMATCH_DETECTOR is not set: yolo, unless only RF-DETR is installed (requirements-rfdetr.txt).
    Looked up without importing either library."""
    from importlib.util import find_spec

    return "rfdetr" if find_spec("ultralytics") is None and find_spec("rfdetr") is not None else "yolo"


# the detector family: "yolo" (Ultralytics, AGPL-3.0) or "rfdetr" (RF-DETR, Apache-2.0); see nitobad/detectors
_DETECTOR = (env_raw("DETECTOR") or _installed_detector()).strip().lower()
# the badminton players' poses with each family when NITOMATCH_POSE_* are not set: (model, input size, lowest score)
POSE_DEFAULTS = {
    "yolo": ("yolo11m-pose.pt", 1280, 0.25),
    "rfdetr": ("rfdetr-keypoint", 576, 0.15),  # its scores run lower: 0.15 holds the badminton truth jobs
}
_POSE = POSE_DEFAULTS.get(_DETECTOR, POSE_DEFAULTS["yolo"])


@dataclass
class Settings:
    detector: str = _DETECTOR
    pose_model: str = _env("POSE_MODEL", _POSE[0])
    pose_imgsz: int = _env("POSE_IMGSZ", _POSE[1])
    pose_conf: float = _env("POSE_CONF", _POSE[2])
    batch_size: int = _env("BATCH_SIZE", 8)
    # video encoder: "auto" picks the graphics card's one when it works (encoders.py), else libx264
    encoder: str = _env("ENCODER", "auto")
    crf: int = _env("CRF", 20)
    # processes drawing the HUD of the video (render_pool.py): 0 = one per free core, at most 4
    render_workers: int = _env("RENDER_WORKERS", 0)


settings = Settings()
