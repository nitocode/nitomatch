"""frames.py: the frames of a video, read by PyAV, are OpenCV's, with the same numbers."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nitomatch.sports.football import frames as fr

av = pytest.importorskip("av")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """A short video of 25 different frames (a moving square on a gradient)."""
    path = tmp_path_factory.mktemp("frames") / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 96))
    ramp = np.tile(np.linspace(0, 255, 160, dtype=np.uint8), (96, 1))
    for k in range(25):
        image = cv2.merge([ramp, np.roll(ramp, 7 * k, axis=1), np.full_like(ramp, 10 * k)])
        cv2.rectangle(image, (5 * k, 20), (5 * k + 20, 50), (255, 255, 255), -1)
        writer.write(image)
    writer.release()
    return path


def test_the_same_pictures_as_opencv(clip):
    mine = list(fr.frames(clip, engine="pyav"))
    theirs = list(fr.frames(clip, engine="opencv"))
    assert [n for n, _ in mine] == [n for n, _ in theirs] == list(range(25))
    for (_, a), (_, b) in zip(mine, theirs):
        assert a.shape == b.shape == (96, 160, 3)
        assert np.array_equal(a, b)


def test_only_the_frames_wanted(clip):
    for engine in ("pyav", "opencv"):
        assert [n for n, _ in fr.frames(clip, [3, 11, 4, 30], engine=engine)] == [3, 4, 11]
        assert [n for n, _ in fr.frames(clip, range(0, 25, 4), stop=10, engine=engine)] == [0, 4, 8]
        assert list(fr.frames(clip, [], engine=engine)) == []


def test_far_frames_are_jumped_to(clip):
    for engine in ("pyav", "opencv"):
        straight = dict(fr.frames(clip, [1, 20, 23], engine=engine))
        jumped = dict(fr.frames(clip, [1, 20, 23], seek=5, engine=engine))
        assert list(jumped) == [1, 20, 23]
        for n in jumped:
            assert np.abs(jumped[n].astype(int) - straight[n].astype(int)).mean() < 1.0


def test_one_grid_of_frames_for_every_track():
    # 25 frames a second; two tracks over frames 0 to 30 and 10 to 40: the first frame of each quarter of a second
    rows = {
        1: np.array([[f, f / 25, 0, 0, 10, 20] for f in range(0, 31)], float),
        2: np.array([[f, f / 25, 0, 0, 10, 20] for f in range(10, 41)], float),
    }
    assert fr.grid(rows) == {0, 7, 13, 19, 25, 32, 38}
    assert fr.grid({}) == set()
    # tracks found on 1 frame out of 2 (detect's stride): the grid is made of their frames
    assert fr.grid({1: np.array([[f, f / 50, 0, 0, 1, 1] for f in range(0, 60, 2)], float)}) == {0, 14, 26, 38, 50}


def test_small_grey_pictures(clip):
    mine = dict(fr.frames(clip, [2, 9], grey=(80, 48), engine="pyav"))
    theirs = dict(fr.frames(clip, [2, 9], grey=(80, 48), engine="opencv"))
    for n in (2, 9):
        assert mine[n].shape == theirs[n].shape == (48, 80)
        # the same picture, to a grey level or two (FFmpeg makes it small and grey in one go)
        assert np.abs(mine[n].astype(int) - theirs[n].astype(int)).mean() < 2.0


def test_size(clip):
    width, height, fps, count = fr.size(clip)
    assert (width, height, round(fps), count) == (160, 96, 25, 25)


def test_high_dynamic_range_is_brought_back_as_opencv_does():
    # an iPhone's HLG video (ARIB STD-B67), BT.2020 colours: OpenCV gives it in ordinary colours (BT.709)
    assert fr.needs_sdr(SimpleNamespace(color_trc=18, color_primaries=9))
    assert fr.needs_sdr(SimpleNamespace(color_trc=16, color_primaries=1))
    assert not fr.needs_sdr(SimpleNamespace(color_trc=1, color_primaries=1))
    assert not fr.needs_sdr(SimpleNamespace())


def test_without_pyav_opencv_reads(clip, monkeypatch):
    monkeypatch.setattr(fr, "_av", lambda: None)
    assert [n for n, _ in fr.frames(clip, [0, 10, 20])] == [0, 10, 20]
    with pytest.raises(RuntimeError):
        list(fr.frames(clip, engine="pyav"))


def test_a_track_the_grid_misses_is_looked_at_on_its_own_frames():
    from nitomatch.sports.football import identify, numbers, teams

    def track(first, last):
        return np.array([[f, f / 60, 100.0, 100.0, 160.0, 300.0] for f in range(first, last + 1)])

    rows = {1: track(0, 400), 2: track(301, 305)}  # 2: shorter than the grid's step, between two of its frames
    frames = {f: [list(r[2:6])] for t in rows.values() for f, r in zip(t[:, 0].astype(int), t)}
    on = fr.grid(rows)
    assert not on & set(range(301, 306))
    plan = teams.plan_samples(rows, frames, {1, 2}, on)
    assert {f for f, crops in plan.items() if any(t == 1 for t, _ in crops)} <= on
    assert [f for f, crops in plan.items() if any(t == 2 for t, _ in crops)] == [301]
    for views in (identify.clear_views, numbers.views):
        assert set(views(rows[1], frames, 1920, 1080, on)[:, 0].astype(int)) <= on
        assert views(rows[2], frames, 1920, 1080, on)[:, 0].tolist() == [301]


def test_only_a_full_size_pitch_filmed_by_a_camera_that_follows_play_has_the_grid():
    from nitomatch.sports.football.formats import FULL, PITCHES, REDUCED, SMALL

    rows = {1: np.array([[f, f / 25, 0, 0, 10, 20] for f in range(0, 31)], float)}
    follows = SimpleNamespace(drift=SimpleNamespace(follows=True))
    assert fr.shared(rows, follows, PITCHES[FULL]) == fr.grid(rows)
    for pitch in (SMALL, REDUCED):
        assert fr.shared(rows, follows, PITCHES[pitch]) is None
    for fixed in (
        SimpleNamespace(),
        SimpleNamespace(drift=None),
        SimpleNamespace(drift=SimpleNamespace(follows=False)),
    ):
        assert fr.shared(rows, fixed, PITCHES[FULL]) is None


@pytest.mark.parametrize("follows, players", [(True, 11), (False, 11), (True, 5), (False, 5)])
def test_looks_and_numbers_are_read_on_the_grid_only_there(tmp_path, monkeypatch, follows, players):
    from nitomatch.sports.football import identify, numbers, teams

    class Read(Exception):
        pass

    rows, given = {1: np.array([[f, f / 25, 0, 0, 10, 20] for f in range(0, 31)], float)}, []

    def read_numbers(*_, on, **__):
        given.append(on)
        raise Read

    monkeypatch.setattr(teams, "load_people", lambda path: (rows, {}))
    monkeypatch.setattr(identify, "load_pieces", lambda *_, on, **__: given.append(on) or [])
    monkeypatch.setattr(numbers, "run", read_numbers)
    (tmp_path / "teams.csv").touch()
    calibration = SimpleNamespace(
        drift=SimpleNamespace(follows=follows), goal_width_m=None, model=SimpleNamespace(width=1920, height=1080)
    )
    with pytest.raises(Read):
        identify.run(tmp_path / "tracks.csv", calibration, SimpleNamespace(players_per_side=players, teams=[]), "cam1")
    assert given == [fr.grid(rows) if follows and players == 11 else None] * 2


@pytest.mark.parametrize("follows, players", [(True, 11), (False, 11), (True, 5), (False, 5)])
def test_colours_are_read_on_the_grid_only_there(tmp_path, monkeypatch, follows, players):
    from nitomatch.sports.football import formats, ground, teams

    class Read(Exception):
        pass

    rows, given = {1: np.array([[f, f / 25, 0, 0, 10, 20] for f in range(0, 31)], float)}, []

    def plan(*_):
        given.append(_[-1])
        raise Read

    monkeypatch.setattr(teams, "load_people", lambda path: (rows, {}))
    monkeypatch.setattr(teams, "plan_samples", plan)
    monkeypatch.setattr(ground, "place", lambda calibration, seconds, boxes: (np.full((len(boxes), 2), 9.0), None))
    calibration = SimpleNamespace(
        drift=SimpleNamespace(follows=follows),
        goal_width_m=None,
        length_m=40.0,
        width_m=20.0,
        model=SimpleNamespace(width=1920, height=1080),
    )
    game = formats.of(SimpleNamespace(players_per_side=players))
    with pytest.raises(Read):
        teams.run(tmp_path / "tracks.csv", tmp_path / "video.mp4", calibration, [], game=game)
    assert given == [fr.grid(rows) if follows and players == 11 else None]
