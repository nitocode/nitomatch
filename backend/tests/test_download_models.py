"""scripts/download_models.py: a checkpoint already there stays, an older version of it is replaced."""

import hashlib
import importlib.util
import io
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "download_models.py"


@pytest.fixture
def models():
    spec = importlib.util.spec_from_file_location("download_models", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get(models, monkeypatch, dest, served: bytes, older=()):
    asked = []
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: asked.append(1) or io.BytesIO(served))
    return models._checked("ball", "https://example.org/ball.pt", _sha(b"new"), dest, "~3 B", older), bool(asked)


def test_a_file_already_there_stays(models, tmp_path, monkeypatch):
    dest = tmp_path / "ball.pt"
    for kept in (b"new", b"one's own"):
        dest.write_bytes(kept)
        assert _get(models, monkeypatch, dest, b"new", (_sha(b"old"),)) == (True, False)
        assert dest.read_bytes() == kept


def test_an_older_version_is_replaced(models, tmp_path, monkeypatch):
    dest = tmp_path / "ball.pt"
    dest.write_bytes(b"old")
    assert _get(models, monkeypatch, dest, b"new", (_sha(b"old"),)) == (True, True)
    assert dest.read_bytes() == b"new"


def test_an_older_version_stays_when_the_download_is_not_the_expected_file(models, tmp_path, monkeypatch):
    dest = tmp_path / "ball.pt"
    dest.write_bytes(b"old")
    assert _get(models, monkeypatch, dest, b"broken", (_sha(b"old"),)) == (False, True)
    assert dest.read_bytes() == b"old"
