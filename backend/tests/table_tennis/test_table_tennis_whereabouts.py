"""Where the ball is shown: never on something else, and worked out from its flight, but not as seen, when hidden."""

import numpy as np
import pytest
from table_tennis_rally import FPS, SIZE, T0, camera, film

from nitomatch.sports.table_tennis import analyse, ball, events
from nitomatch.sports.table_tennis.reading import Eye
from nitomatch.sports.table_tennis.table import NET_Y, WIDTH
from nitomatch.sports.table_tennis.whereabouts import (
    Whereabouts,
    _another_way,
    _one_ball,
    falling,
    join,
    leaps,
    toss,
    whereabouts,
)

NONE = np.zeros((0, 3), np.float32)
HIDDEN = range(int((T0 + 0.2 + 0.42 + 0.3) * FPS) + 8, int((T0 + 0.2 + 0.42 + 0.3) * FPS) + 14)  # in a flight


@pytest.fixture(scope="module")
def cam():
    return camera()


def shown(cam, cands, players):
    eye, reach = Eye(cam), events.reach_px(cam, FPS)
    draft = ball.link(ball.drop_static(cands, FPS), FPS, reach)
    stretches = [events.Stretch(0, len(cands), draft)]
    zone = events.elsewhere(stretches, cam, SIZE, FPS, reach)
    rallies = events.rallies(stretches, zone, cands, players, cam, FPS, reach)
    metre = eye.scale(np.array([WIDTH / 2, NET_Y, 0.0]))
    return whereabouts(stretches, rallies, cands, eye, FPS, metre), draft, metre


def test_a_hidden_ball_is_worked_out_and_not_told_as_seen(cam):
    cands, players, _ = film(cam)
    true = np.array([cands[f][0, :2] for f in HIDDEN])
    got, _, metre = shown(cam, [NONE if f in HIDDEN else c for f, c in enumerate(cands)], players)
    assert got.guessed[HIDDEN].all() and not got.seen[HIDDEN].any()
    assert np.linalg.norm(got.xy[HIDDEN] - true, axis=1).max() < 0.15 * metre


def test_something_else_seen_while_the_ball_is_hidden_is_not_the_ball(cam):
    cands, players, _ = film(cam)
    other = cands[HIDDEN[0]][0, :2] + [70.0, -45.0]
    cands = [np.array([[*other, 0.95]], np.float32) if f in HIDDEN else c for f, c in enumerate(cands)]
    got, draft, metre = shown(cam, cands, players)
    assert np.linalg.norm(draft.xy[HIDDEN] - other, axis=1).min() < 1  # what the video used to show
    assert not got.seen[HIDDEN].any()
    assert np.linalg.norm(got.xy[HIDDEN] - other, axis=1).min() > 0.25 * metre


def test_a_ball_seen_all_along_is_left_as_it_is(cam):
    cands, players, _ = film(cam)
    got, draft, _ = shown(cam, cands, players)
    assert (got.seen == draft.seen).all() and not got.guessed.any()
    assert np.allclose(got.xy[got.seen], draft.xy[draft.seen], atol=0.01)


def test_a_fast_ball_with_a_candidate_at_each_end_of_its_streak_does_not_go_back_and_forth(cam):
    cands, players, _ = film(cam)
    streaks = []
    for f, c in enumerate(cands):  # a paler one behind it, sometimes nearer to the flight read
        back = (
            cands[f - 1][:1] * [0.4, 0.4, 0.0] + c[:1] * [0.6, 0.6, 0.6] if f and len(c) and len(cands[f - 1]) else NONE
        )
        streaks.append(np.concatenate([c, back]).astype(np.float32))
    got, draft, _ = shown(cam, streaks, players)
    both = got.seen & draft.seen
    assert both.sum() > 50 and np.allclose(got.xy[both], draft.xy[both], atol=0.01)


def test_a_stroke_is_no_leap_and_a_jump_is():
    f = np.arange(8)
    slow, fast = np.array([-12.0, 0.0]), np.array([90.0, -5.0])
    hit = np.cumsum([[600, 300], slow, slow, slow, 0.4 * slow + 0.6 * fast, fast, fast, fast], axis=0)
    assert not leaps(f, hit, 180.0).any()
    jump = np.cumsum([[600, 300], slow, slow, slow, [200, 0], slow, slow, slow], axis=0)
    assert leaps(f, jump, 180.0).tolist() == [False] * 3 + [True] + [False] * 3


def test_a_ball_that_comes_out_from_behind_a_hand_is_still_the_ball():
    into, out = np.array([-14.0, 2.0]), np.array([20.0, -6.0])
    fa, fb = np.arange(8), np.arange(9, 16)
    a = np.array([600.0, 300.0]) + into * fa[:, None]
    b = a[6] + out * (fb - 6)[:, None]  # struck at frame 6
    assert join(fa, a, fb, b, FPS, 180.0) == (0, 0)
    a[6:] += [-60.0, 40.0]  # the last two places are on the arm that hides it
    assert join(fa, a, fb, b, FPS, 180.0) == (2, 0)
    assert join(fa, a, fb, b + [250.0, -90.0], FPS, 180.0) is None  # the next table's ball


def test_a_ball_seen_all_along_beside_a_flight_says_the_flight_was_read_wrong():
    ball_seen = np.array([600.0, 300.0]) + np.array([-12.0, 3.0]) * np.arange(10)[:, None]
    aside = np.zeros(10, bool)
    aside[3:8] = True
    assert _another_way(ball_seen, aside, 180.0)
    assert not _another_way(ball_seen, aside & (np.arange(10) < 6), 180.0)  # three pictures: a hand, a racket
    head = np.array([700.0, 200.0]) + np.array([1.0, 0.0]) * np.arange(10)[:, None]
    assert not _another_way(head, aside, 180.0)


def _toss(n=15, fps=30.0, metre=180.0):
    t = np.arange(n) / fps
    return np.c_[620 - 60 * t, 520 - 2.4 * metre * t + 0.5 * 9.81 * metre * t**2]


def test_a_toss_falls_as_a_ball_does_and_a_hand_does_not():
    f, toss = np.arange(100, 115), _toss()
    assert list(falling(f, toss, 30.0, 180.0)) == list(f)
    assert not len(falling(f[:7], toss[:7], 30.0, 180.0))  # too short to tell
    hand = np.c_[620 + 6.0 * np.arange(15), np.full(15, 520.0)]  # goes straight, as nothing in the air does
    assert not len(falling(f, hand, 30.0, 180.0))
    assert not len(falling(f, np.tile([620.0, 520.0], (15, 1)), 30.0, 180.0))


def test_a_toss_is_shown_even_when_the_ball_is_hidden_for_the_stroke_and_the_bounce():
    n = 60
    out = Whereabouts(np.full((n, 2), np.nan), np.zeros(n, bool), np.zeros(n, bool))
    told = np.zeros(n, bool)
    out.xy[5:20] = _toss()
    out.xy[24:50] = np.array([900.0, 480.0]) + np.array([14.0, -2.0]) * np.arange(26)[:, None]
    out.seen[5:20] = out.seen[24:50] = told[24:50] = True
    _one_ball(out, told, 0, n, 30.0, 180.0)
    assert out.seen[5:20].all() and out.seen[24:50].all()
    out.xy[5:20] = np.c_[620 + 6.0 * np.arange(15), np.full(15, 520.0)]  # a hand in the same place
    _one_ball(out, told, 0, n, 30.0, 180.0)
    assert not out.seen[5:20].any() and out.seen[24:50].all()


def test_an_analysis_that_kept_the_draft_is_placed_again(tmp_path):
    assert not analyse._placed(tmp_path)
    np.savez(tmp_path / "tracks.npz", ball_xy=np.zeros((1, 2)))
    assert not analyse._placed(tmp_path)
    np.savez(tmp_path / "tracks.npz", ball_xy=np.zeros((1, 2)), ball_guessed=np.zeros(1, bool))
    assert analyse._placed(tmp_path)


class _ReadAgain(Exception):
    pass


@pytest.mark.parametrize("detections", [False, True])
def test_an_older_match_brought_from_a_bundle_is_corrected_without_its_video(tmp_path, monkeypatch, detections):
    """Its detections are not in the bundle: placing its ball again would read the whole video."""

    def again(*_):
        raise _ReadAgain

    monkeypatch.setattr(analyse, "_rallies", again)
    monkeypatch.setattr(analyse.board, "WEIGHTS", tmp_path / "none.npz")
    job = analyse.TableTennisSettings(corners=[[0, 0], [1, 0], [1, 1], [0, 1]])
    kept = {"key": analyse._events_key(job), "rallies": []}
    analyse.cache.save(tmp_path, kept)
    np.savez(tmp_path / "tracks.npz", ball_xy=np.zeros((1, 2)))  # the draft
    if detections:
        (tmp_path / "ball.npz").touch()
        (tmp_path / "people.pkl").touch()
        with pytest.raises(_ReadAgain):
            analyse.read_video(tmp_path / "match.mp4", tmp_path, job)
    else:
        assert analyse.read_video(tmp_path / "match.mp4", tmp_path, job) == kept


def tossed(struck=30, n=40):
    """A toss (metres of the picture, y down) that is struck at the frame `struck` and then leaves in a line."""
    t = (np.arange(n) - struck) / FPS
    fall = np.c_[0.2 * t, 2.0 * t + 0.5 * 9.81 * t * t]
    away = np.c_[6.0 * t, 0.5 * t]
    return np.where((t < 0)[:, None], fall, away)


@pytest.mark.parametrize("late", [0, 3])  # the stroke is hidden too, and read when the ball is seen again
def test_a_toss_that_ends_behind_the_server_is_worked_out_up_to_the_stroke(late):
    true, seen = tossed(), np.ones(40, bool)
    seen[24 : 30 + late] = False
    frames, path = toss(30.0 + late, true[30 + late], seen, np.where(seen[:, None], true, np.nan), FPS)
    assert set(range(24, 30 + late)) <= set(frames)
    assert np.linalg.norm(path - true[frames], axis=1).max() < 0.1


def test_what_does_not_fall_to_the_stroke_is_no_toss():
    true, seen = tossed(), np.ones(40, bool)
    seen[24:30] = False
    still = np.where((np.arange(40) < 24)[:, None], [0.3, -0.4], true)
    assert toss(30.0, true[30], seen, still, FPS) is None
    away = np.where((np.arange(40) < 24)[:, None], true + [0.8, 0.0], true)  # it falls, but not there
    assert toss(30.0, true[30], seen, away, FPS) is None


def test_a_toss_seen_too_briefly_or_too_long_ago_is_not_worked_out():
    true, seen = tossed(), np.ones(40, bool)
    seen[24:30] = False
    brief = seen.copy()
    brief[:20] = False
    assert toss(30.0, true[30], brief, true, FPS) is None
    ago = seen.copy()
    ago[13:30] = False
    assert toss(30.0, true[30], ago, true, FPS) is None
