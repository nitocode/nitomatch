"""Download the model weights NitoMatch needs (used by setup.ps1, setup.sh and Docker).

- TrackNetV3 + InpaintNet (shuttle tracking, MIT licence, Chen et al. 2024), from the
  official link of https://github.com/qaz812345/TrackNetV3 -> backend/models/tracknetv3/
- YOLO11 pose weights are downloaded by Ultralytics on first use (backend/models/).
- With --beach-volleyball: TrackNetV3 fine-tuned on beach volleyball (MIT, from
  https://huggingface.co/deadfast/beach-volley-vision-models, at a fixed revision and
  checked against its SHA-256) -> backend/models/tracknetv3-beach-volleyball/. Volleyball vA
  uses it; it ships no InpaintNet of its own (the shuttle one was not retrained).
- With --indoor-volleyball: the same network taught further on indoor volleyball (12 venues,
  Creative Commons BY videos; MIT, from a release of the bokc/nitomatch fork, checked
  against its SHA-256) -> backend/models/tracknetv3-indoor-volleyball/. Volleyball vA uses it for indoor
  courts when it is there.
- WASB-SBDT's tennis ball model (MIT, Tarashima et al. 2023, from the official link of
  https://github.com/nttcom/WASB-SBDT, checked against its SHA-256) -> backend/models/wasb-tennis/.
- The same network taught on table tennis (GPL-3.0, Kienzle et al., University of Augsburg, from the official
  link of https://github.com/KieDani/UpliftingTableTennis, checked against its SHA-256): the one file needed
  is read out of their archive -> backend/models/wasb-table-tennis/.
- The reader of the umpire's board (AGPL-3.0, taught for NitoMatch on drawn numbers only, by
  backend/nitomatch/sports/table_tennis/board_train.py; from a release of the yluom/nitomatch fork, checked against
  its SHA-256) -> backend/models/table-tennis-board/. Table tennis works without it: the score then comes from the
  rallies alone.

Standard library only. Run with any Python 3.10+:  python scripts/download_models.py
"""

from __future__ import annotations

import hashlib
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
BEACH_REVISION = "b03107eddc5bc32d2f89f70b225e3b67da9c34e7"
BEACH_URL = f"https://huggingface.co/deadfast/beach-volley-vision-models/resolve/{BEACH_REVISION}/tracknet_best.pt"
BEACH_SHA256 = "95f52d4c4e9c30c987f82a97cf1a869549db9916a8eb82d335b57e99d11739eb"
INDOOR_URL = "https://github.com/bokc/nitomatch/releases/download/tracknet-indoor-volleyball-v2/tracknet_indoor.pt"
INDOOR_SHA256 = "daf19f1d6c863a0b0742a77e95d94f07caf6116ac41b6338d877e7c810c011a5"
# the first version, replaced when it is found
INDOOR_V1_SHA256 = "7a60bce17ea743f6417d9b0ae18f766252196f77e2af8bff476a77a19a87ae2f"

BOARD_URL = "https://github.com/yluom/nitomatch/releases/download/table-tennis-board-v1/board.npz"
BOARD_SHA256 = "1d9bd92def2c986ed9774799f8b34883368c337b84fcccd23d617295c67ee768"
# the weights that find the table, taught further by backend/nitomatch/sports/table_tennis/find_table_train.py
TABLE_URL = "https://github.com/yluom/nitomatch/releases/download/table-tennis-table-v1/table.pt"
TABLE_SHA256 = "03df65bb8a0dbd89b4d83b70139bb1c29b4049340b2889751ab3940b3962078f"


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


WASB_TENNIS_URL = (
    "https://drive.usercontent.google.com/download?id=14AeyIOCQ2UaQmbZLNQJa1H_eSwxUXk7z&export=download&confirm=t"
)
WASB_TENNIS_SHA256 = "9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb"


def tennis() -> bool:
    dest = MODELS / "wasb-tennis" / "wasb_tennis_best.pth.tar"
    if dest.exists():
        print(f"WASB tennis: already in {dest.parent}")
        return True
    print("WASB tennis: downloading the ball model (~6 MB)...", flush=True)
    try:
        req = urllib.request.Request(WASB_TENNIS_URL, headers={"User-Agent": "nitomatch-setup"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != WASB_TENNIS_SHA256:
            raise ValueError("the file is not the expected one (SHA-256 differs)")
    except Exception as e:  # network, Google Drive quota, changed file
        print(
            f"WASB tennis: download failed ({e}).\n"
            f"  Get wasb_tennis_best.pth.tar from the MODEL_ZOO of https://github.com/nttcom/WASB-SBDT\n"
            f"  and put it in {dest.parent}. Without it tennis cannot be analysed.",
            file=sys.stderr,
        )
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"WASB tennis: ok ({dest.parent})")
    return True


TABLE_TENNIS_URL = "https://mediastore.rz.uni-augsburg.de/get/TL7oQRStHG/"
TABLE_TENNIS_ENTRY = "weights/inference_balldetection/wasb/model.pt"
TABLE_TENNIS_SHA256 = "73bfe091d22dcca40f2ab19671370bb0f4236b451041dcbe72e8feefdb8539a0"


class _Remote(io.RawIOBase):
    """A file on a server that serves parts of it: reading one entry of a 1.2 GB archive takes 7 MB."""

    def __init__(self, url: str):
        with urllib.request.urlopen(self._ask(url, method="HEAD"), timeout=60) as r:
            self.url, self.size = r.geturl(), int(r.headers["Content-Length"])
        self.at = 0

    @staticmethod
    def _ask(url: str, method: str = "GET", **headers: str) -> urllib.request.Request:
        return urllib.request.Request(url, headers={"User-Agent": "nitomatch-setup", **headers}, method=method)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self.size - self.at)
        if n <= 0:
            return 0
        part = self._ask(self.url, Range=f"bytes={self.at}-{self.at + n - 1}")
        with urllib.request.urlopen(part, timeout=120) as r:
            if r.status != 206:
                raise OSError("the server does not serve parts of the archive")
            data = r.read()
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def table_tennis() -> bool:
    dest = MODELS / "wasb-table-tennis" / "model.pt"
    if dest.exists():
        print(f"WASB table tennis: already in {dest.parent}")
        return True
    print("WASB table tennis: downloading the ball model (~6 MB)...", flush=True)
    try:
        with zipfile.ZipFile(io.BufferedReader(_Remote(TABLE_TENNIS_URL), 1 << 20)) as z:
            data = z.read(TABLE_TENNIS_ENTRY)
        if hashlib.sha256(data).hexdigest() != TABLE_TENNIS_SHA256:
            raise ValueError("the file is not the expected one (SHA-256 differs)")
    except Exception as e:  # network, changed file
        print(
            f"WASB table tennis: download failed ({e}).\n"
            f"  Get weights.zip from the link of https://github.com/KieDani/UpliftingTableTennis and put its\n"
            f"  {TABLE_TENNIS_ENTRY} in {dest.parent}. Without it table tennis cannot be analysed.",
            file=sys.stderr,
        )
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"WASB table tennis: ok ({dest.parent})")
    return True


def _checked(name: str, url: str, sha256: str, dest: Path, size: str, older: tuple[str, ...] = ()) -> bool:
    """One checkpoint from a fixed revision, kept only when its SHA-256 is the expected one. A file already there
    stays, except a version of `older` (their SHA-256): it is replaced once the new one is downloaded."""
    if dest.exists():
        if not older or hashlib.sha256(dest.read_bytes()).hexdigest() not in older:
            print(f"{name}: already in {dest.parent}")
            return True
        print(f"{name}: an older version is in {dest.parent}")
    print(f"{name}: downloading the checkpoint ({size})...", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nitomatch-setup"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("the file is not the expected one (SHA-256 differs)")
    except Exception as e:  # network, Hugging Face down, changed file
        print(
            f"{name}: download failed ({e}).\n  Get it from {url.split('/resolve/')[0]}\n"
            f"  and put it in {dest.parent} as {dest.name}.",
            file=sys.stderr,
        )
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"{name}: ok ({dest.parent})")
    return True


def beach_volleyball() -> bool:
    dest = MODELS / "tracknetv3-beach-volleyball" / "TrackNet_best.pt"
    return _checked("TrackNetV3 beach volleyball", BEACH_URL, BEACH_SHA256, dest, "~136 MB")


def indoor_volleyball() -> bool:
    dest = MODELS / "tracknetv3-indoor-volleyball" / "TrackNet_best.pt"
    return _checked("TrackNetV3 indoor volleyball", INDOOR_URL, INDOOR_SHA256, dest, "~45 MB", (INDOOR_V1_SHA256,))


def table_tennis_board() -> bool:
    dest = MODELS / "table-tennis-board" / "board.npz"
    return _checked("Table tennis score board", BOARD_URL, BOARD_SHA256, dest, "~140 kB")


def table_tennis_table() -> bool:
    dest = MODELS / "wasb-table-tennis" / "table.pt"
    return _checked("Table tennis table finder", TABLE_URL, TABLE_SHA256, dest, "~6 MB")


if __name__ == "__main__":
    ok = tracknet()
    ok = tennis() and ok
    ok = table_tennis() and ok
    table_tennis_board()  # helps only: the analysis does without them
    table_tennis_table()
    if "--beach-volleyball" in sys.argv:
        ok = beach_volleyball() and ok
    if "--indoor-volleyball" in sys.argv:
        ok = indoor_volleyball() and ok
    sys.exit(0 if ok or "--optional" in sys.argv else 1)
