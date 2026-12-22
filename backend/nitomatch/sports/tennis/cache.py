"""The points read from a video, kept in events.pkl: what a correction needs to compute the results again without the
video. The file travels in a match's bundle (bundle.py), so it may come from another computer: only the plain objects
of the tennis engine and numpy arrays are read from it, nothing else can be made or called."""

from __future__ import annotations

import importlib
import pickle
from dataclasses import is_dataclass
from pathlib import Path

NAME = "events.pkl"
# how numpy says its arrays and numbers (the module was renamed with numpy 2)
NUMPY = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    *((f"numpy.{core}.multiarray", name) for core in ("core", "_core") for name in ("_reconstruct", "scalar")),
    *((f"numpy.{core}.numeric", "_frombuffer") for core in ("core", "_core")),
}
OURS = "nitomatch.sports.tennis."


class _Reader(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in NUMPY:
            return super().find_class(module, name)
        if module.startswith(OURS) and "." not in name:
            found = getattr(importlib.import_module(module), name, None)
            if isinstance(found, type) and is_dataclass(found):
                return found
        raise pickle.UnpicklingError(f"not something {NAME} may hold: {module}.{name}")


def load(folder: Path) -> dict | None:
    """What was kept in the job's folder, or None: nothing, or a file this version cannot read."""
    try:
        with open(folder / NAME, "rb") as fh:
            got = _Reader(fh).load()
    except Exception:
        return None
    return got if isinstance(got, dict) and isinstance(got.get("key"), dict) else None


def save(folder: Path, got: dict) -> None:
    path = folder / NAME
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(got, fh)
    tmp.replace(path)
