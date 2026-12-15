"""Paths and tunable settings (override with NITOMATCH_* environment variables)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_PREFIX = "NITOMATCH_"


def env_raw(name: str) -> str | None:
    """Value of the environment variable NITOMATCH_<name>, or None when it is not set."""
    return os.environ.get(ENV_PREFIX + name) or None


BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
DATA_DIR = Path(env_raw("DATA_DIR") or ROOT_DIR / "data")
JOBS_DIR = DATA_DIR / "jobs"
MODELS_DIR = Path(env_raw("MODELS_DIR") or BACKEND_DIR / "models")
KNOWLEDGE_DIR = ROOT_DIR / "knowledge"


def _env(name: str, default):
    raw = env_raw(name)
    if raw is None:
        return default
    return type(default)(raw)


@dataclass
class Settings:
    # the detector family: "yolo" (Ultralytics, AGPL-3.0) or "rfdetr" (RF-DETR, Apache-2.0); see nitobad/detectors
    detector: str = _env("DETECTOR", "yolo")
    pose_model: str = _env("POSE_MODEL", "yolo11m-pose.pt")
    pose_imgsz: int = _env("POSE_IMGSZ", 1280)
    pose_conf: float = _env("POSE_CONF", 0.25)
    batch_size: int = _env("BATCH_SIZE", 8)
    # video encoder: "auto" picks the graphics card's one when it works (encoders.py), else libx264
    encoder: str = _env("ENCODER", "auto")
    crf: int = _env("CRF", 20)
    # processes drawing the HUD of the video (render_pool.py): 0 = one per free core, at most 4
    render_workers: int = _env("RENDER_WORKERS", 0)


settings = Settings()
