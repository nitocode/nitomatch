"""How often the table is found by itself (find_table.py), and how well, on photos where its corners were placed by hand.

    python -m nitomatch.sports.table_tennis.find_table_check [--weights table.pt] [--set control] [--indoors]

The photos are free ones, of halls, clubs, homes and parks: table_photos.json lists them, with their author, licence and
corners (shares of the picture, going round the table; `hidden`: those placed by eye, behind someone or something). They
are downloaded on the first run and are not part of NitoMatch. Those of `settings` taught the network; those of
`checked` were a first control, whose mistakes helped to set how a table is chosen; nothing was set on those of
`control` (outdoors) nor of `indoors`.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from nitobad.config import DATA_DIR

LISTED = json.loads(Path(__file__).with_name("table_photos.json").read_text(encoding="utf-8"))
FOLDER = DATA_DIR / "table-photos"
SETS = ("settings", "checked", "control", "indoors")
RIGHT = 0.05  # of the table's longest side: a corner further off than this is wrong


def fetch(kind: str, folder: Path = FOLDER) -> dict[str, np.ndarray]:
    """{id: picture} of the "photos" or the "backgrounds" listed; those that can no longer be had are left out."""
    out = {}
    for p in LISTED[kind]:
        to = folder / f"{p['id']}.jpg"
        if not to.exists():
            url = p.get("url") or f"https://commons.wikimedia.org/wiki/Special:FilePath/{quote(p['file'])}?width=1280"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "table-photos/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
            except OSError as e:
                print(f"{p['page']}: not downloaded ({e})")
                continue
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_bytes(data)
            time.sleep(1.5)  # the sites that lend them ask for it
        img = cv2.imread(str(to))
        if img is not None:
            out[p["id"]] = img
    return out


def off_by(corners, truth, hidden=()) -> float:
    """The worst corner's distance, as a share of the table's longest side, whatever corner comes first. One that was
    placed by eye counts for half."""
    q, t = np.asarray(corners, float), np.asarray(truth, float)
    side = np.linalg.norm(np.roll(t, -1, axis=0) - t, axis=1).max()
    ease = np.array([0.5 if k + 1 in hidden else 1.0 for k in range(4)])
    turns = (np.roll(q[::way], r, axis=0) for way in (1, -1) for r in range(4))
    return float(min((np.linalg.norm(c - t, axis=1) * ease).max() for c in turns) / side)


def main() -> None:
    from . import find_table

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--weights", type=Path, default=find_table.WEIGHTS)
    a.add_argument("--set", choices=SETS)
    a.add_argument("--indoors", action="store_true", help="only the photos taken indoors")
    a.add_argument("--photos", type=Path, default=FOLDER)
    o = a.parse_args()
    finder, images = find_table.TableFinder(o.weights), fetch("photos", o.photos)
    for part in [o.set] if o.set else SETS:
        told: dict[str, list[float]] = {"high": [], "medium": []}
        photos = [
            p for p in LISTED["photos"] if p["set"] == part and p["id"] in images and (p["indoors"] or not o.indoors)
        ]
        for p in photos:
            img = images[p["id"]]
            got = find_table.proposed(img, finder)
            if got is None:
                print(f"{p['id']}: nothing proposed")
                continue
            off = off_by(got["corners"], np.array(p["corners"]) * img.shape[1::-1], p["hidden"])
            told[got["confidence"]].append(off)
            print(f"{p['id']}: {got['confidence']} confidence, {off:.1%} off")
        for level, offs in told.items():
            right = [e for e in offs if e < RIGHT]
            print(f"{part}, {level} confidence: {len(right)} right of {len(offs)} proposed, on {len(photos)} photos")


if __name__ == "__main__":
    main()
