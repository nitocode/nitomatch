"""Download the model weights NitoMatch needs (used by setup.ps1, setup.sh and Docker).

- TrackNetV3 + InpaintNet (shuttle tracking, MIT licence, Chen et al. 2024), from the
  official link of https://github.com/qaz812345/TrackNetV3 -> backend/models/tracknetv3/
- YOLO11 pose weights are downloaded by Ultralytics on first use (backend/models/).

Standard library only. Run with any Python 3.10+:  python scripts/download_models.py
"""

from __future__ import annotations

import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("NITOMATCH_MODELS_DIR") or ROOT / "backend" / "models")
TRACKNET_URL = (
    "https://drive.usercontent.google.com/download?id=1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA&export=download&confirm=t"
)
FILES = ("TrackNet_best.pt", "InpaintNet_best.pt")


def tracknet() -> bool:
    dest = MODELS / "tracknetv3"
    if all((dest / f).exists() for f in FILES):
        print(f"TrackNetV3: already in {dest}")
        return True
    dest.mkdir(parents=True, exist_ok=True)
    print("TrackNetV3: downloading checkpoints (~130 MB)...", flush=True)
    try:
        req = urllib.request.Request(TRACKNET_URL, headers={"User-Agent": "nitomatch-setup"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in FILES:
                entry = next(n for n in z.namelist() if n.endswith(name))
                (dest / name).write_bytes(z.read(entry))
    except Exception as e:  # network, Google Drive quota, unexpected archive
        print(
            f"TrackNetV3: download failed ({e}).\n"
            f"  Get TrackNetV3_ckpts.zip from https://github.com/qaz812345/TrackNetV3 and put\n"
            f"  {', '.join(FILES)} in {dest}. Without them the analysis runs without the shuttle.",
            file=sys.stderr,
        )
        return False
    print(f"TrackNetV3: ok ({dest})")
    return True


if __name__ == "__main__":
    ok = tracknet()
    sys.exit(0 if ok or "--optional" in sys.argv else 1)
