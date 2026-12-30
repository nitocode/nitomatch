"""The umpire's board is read while the graphics card finds the ball and the players."""

import threading

import pytest
from table_tennis_rally import BEHIND

from nitobad.cancel import Cancelled, checkpoint
from nitomatch.sports.table_tennis import analyse


@pytest.fixture
def board(monkeypatch, tmp_path):
    """The board's reading stands in for the real one: it tells when it began, and goes on until `free` or cancelled."""
    began, free, ended = threading.Event(), threading.Event(), []
    weights = tmp_path / "board.npz"
    weights.touch()

    def looks(_video):
        began.set()
        try:
            while not free.wait(0.01):
                checkpoint()
            return "read"
        except Cancelled:
            ended.append("cancelled")
            raise

    monkeypatch.setattr(analyse.board, "WEIGHTS", weights)
    monkeypatch.setattr(analyse.board, "looks", looks)
    return began, free, ended


def test_the_board_is_read_during_the_detection(board, monkeypatch, tmp_path):
    began, free, _ = board

    def rallies(*_):
        assert began.wait(5)  # it did not wait for the rallies
        free.set()
        return {"rallies": []}

    monkeypatch.setattr(analyse, "_rallies", rallies)
    job = analyse.TableTennisSettings(corners=BEHIND)
    got = analyse.read_video("match.mp4", tmp_path, job)
    assert got == {"rallies": [], "board": "read"}


def test_a_detection_that_fails_stops_the_board(board, monkeypatch, tmp_path):
    began, _, ended = board

    def rallies(*_):
        assert began.wait(5)
        raise ValueError("no such video")

    monkeypatch.setattr(analyse, "_rallies", rallies)
    with pytest.raises(ValueError):
        analyse.read_video("match.mp4", tmp_path, analyse.TableTennisSettings(corners=BEHIND))
    assert ended == ["cancelled"]
