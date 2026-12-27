"""The overlays saved by name (a club's colours, its logo), to use again on other videos: one file in the sport's data
folder, as badminton's."""

from __future__ import annotations

import json
import threading
from pathlib import Path


class Looks:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()

    def all(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _keep(self, looks: list[dict]) -> list[dict]:
        looks.sort(key=lambda look: look["name"].lower())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_suffix(".tmp")
        new.write_text(json.dumps(looks, ensure_ascii=False, indent=1), encoding="utf-8")
        new.replace(self.path)
        return looks

    def save(self, name: str, hud: dict) -> list[dict]:
        """Saves `hud` under `name`, in place of the one that had it, and returns them all."""
        with self.lock:
            return self._keep([look for look in self.all() if look["name"] != name] + [{"name": name, "hud": hud}])

    def delete(self, name: str) -> list[dict]:
        with self.lock:
            return self._keep([look for look in self.all() if look["name"] != name])
