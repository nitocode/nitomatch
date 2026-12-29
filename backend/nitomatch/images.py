"""Let Python open image files. OpenCV can lose non-ASCII filenames on Windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_image(path: Path) -> np.ndarray | None:
    """Read a BGR image. An unreadable or empty cache is a cache miss."""
    import cv2

    try:
        data = path.read_bytes()
    except OSError:
        return None
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def write_image(path: Path, image: np.ndarray, *, quality: int | None = None) -> bool:
    """Keep imwrite's success flag so optional previews and caches can fail gracefully."""
    import cv2

    params = [] if quality is None else [cv2.IMWRITE_JPEG_QUALITY, quality]
    ok, data = cv2.imencode(path.suffix, image, params)
    if not ok:
        return False
    try:
        path.write_bytes(data.tobytes())
    except OSError:
        return False
    return True
