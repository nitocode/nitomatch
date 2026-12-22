"""A camera that follows play on a full-size pitch (11-a-side): the map of each of its frames, its calibration
from marks clicked on several frames, the tracks carried along with its movement, the marks of a full-size pitch,
and two teams in colours of about the same hue. Synthetic cameras at one place, turned and zoomed by known
amounts."""

import json
import os
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from nitomatch.sports.football import pitch as marks
from nitomatch.sports.football.ball import directions, still
from nitomatch.sports.football.calibrate import level
from nitomatch.sports.football.drift import FILE, Drift, apply, follow, measure_following, normalised
from nitomatch.sports.football.fuse import load_balls
from nitomatch.sports.football.lens import CameraModel, KnownPoint, LinePoints, fit_sights, look_at
from nitomatch.sports.football.pitch import Calibration
from nitomatch.sports.football.teams import HIST_SIZE, Shown, close_hues, lab_of, on_sideline, palette, same_hue
from nitomatch.sports.football.track import carry

LENGTH, WIDTH, GOAL = 105.0, 68.0, 7.32
PLACE = [50.0, 72.0, 5.0]  # on a stand at the halfway line, 4 m behind the near touchline


def looking(target, focal: float) -> CameraModel:
    """The camera of the stand looking at a place of the pitch, zoomed by `focal`."""
    rotation, translation = look_at(PLACE, [*target, 0.0])
    return CameraModel(1920, 1080, focal, 0.0, 0.0, rotation, translation)


def lens(model: CameraModel) -> np.ndarray:
    return np.array(
        [
            [model.focal * model.scale, 0.0, model.width / 2],
            [0.0, model.focal * model.scale, model.height / 2],
            [0.0, 0.0, 1.0],
        ]
    )


def onto(model: CameraModel, first: CameraModel) -> np.ndarray:
    """The map that sends the picture of `model` onto the picture of `first`: two cameras at the same place."""
    return lens(first) @ first.rotation @ model.rotation.T @ np.linalg.inv(lens(model))


def in_picture(pixels: np.ndarray, margin: float = 20.0) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return (
            (pixels[:, 0] > margin)
            & (pixels[:, 0] < 1920 - margin)
            & (pixels[:, 1] > margin)
            & (pixels[:, 1] < 1080 - margin)
        )


VIEWS = [looking((52.0, 30.0), 2.0), looking((95.0, 38.0), 1.2), looking((12.0, 30.0), 2.4)]  # frames 0, 1, 2


def test_the_marks_of_a_full_size_pitch_follow_the_laws_of_the_game():
    found = marks.landmarks(LENGTH, WIDTH, GOAL, full=True)
    assert found["left penalty spot"] == pytest.approx((11.0, 34.0))
    assert found["right penalty area, top corner"] == pytest.approx((105.0 - 16.5, 34.0 - 3.66 - 16.5))
    assert found["left goal area, bottom end"] == pytest.approx((0.0, 34.0 + 3.66 + 5.5))
    assert found["centre circle, left"] == pytest.approx((52.5 - 9.15, 34.0))
    assert np.hypot(
        found["right penalty arc, top end"][0] - found["right penalty spot"][0],
        found["right penalty arc, top end"][1] - 34.0,
    ) == pytest.approx(9.15)
    assert marks.lines(LENGTH, WIDTH, GOAL, full=True)["right goal area line"] == ("x", pytest.approx(99.5))
    assert "left penalty spot" not in marks.landmarks(30.0, 18.0, 3.0)  # a small pitch has none of them
    assert marks.full_size(7.32) and not marks.full_size(6.0) and not marks.full_size(None)


def test_a_spot_of_a_camera_that_follows_play_is_a_direction_not_a_place_in_its_picture():
    """Three minutes of a camera that turns from one goal to the other and back, twice. The ball stays near the middle
    of its picture, as somebody filming keeps it, and rolls over a penalty spot now and then; the penalty spots are
    "seen" as weak balls. By places in the picture, the ball is what does not move; by directions, the spots are."""
    times = np.arange(0.0, 180.0, 0.1)
    # it never comes back to quite the same place, as somebody filming does not
    views = [looking((52.0 + (45.0 - t / 12) * np.sin(2 * np.pi * t / 90.0), 32.0 + t / 30), 1.6) for t in times]
    maps = normalised(np.array([onto(view, views[0]) for view in views]))
    drift = Drift(times, np.zeros((len(times), 3)), maps=maps, size=(1920, 1080))
    calibration = Calibration("cam1", LENGTH, WIDTH, views[0], goal_width_m=GOAL)
    spots = np.array([[11.0, 34.0], [94.0, 34.0]])

    rows, ball = [], []
    for k, (t, view) in enumerate(zip(times, views)):
        shown = view.to_image(spots)
        shown = shown[in_picture(shown)]
        over = len(shown) and k % 100 < 5  # for half a second every ten, the ball is on the spot in the picture
        at = shown[0] if over else np.array([960.0 + 8 * np.sin(k), 540.0 + 8 * np.cos(k)])
        rows.append([k, t, 0.7, *(at - 7), *(at + 7)])
        ball.append(True)
        for spot in shown if k % 5 == 0 else ():
            rows.append([k, t, 0.15, *(spot - 5), *(spot + 5)])
            ball.append(False)
    boxes, ball = np.array(rows), np.array(ball)

    assert still(boxes)[ball].mean() > 0.5
    fixed = still(boxes, directions(boxes, replace(calibration, drift=drift)))
    assert fixed[~ball].mean() > 0.9 and not fixed[ball].any()
    # a camera that does not follow play: by places in the picture, as ever
    turned = Drift(np.zeros(1), np.zeros((1, 3)))
    assert directions(boxes, None) is None and directions(boxes, calibration) is None
    assert directions(boxes, replace(calibration, drift=turned)) is None


def test_the_ball_file_of_a_camera_that_follows_play_is_made_again_when_its_movement_is(tmp_path):
    first, later = VIEWS[0], VIEWS[1]
    lines = ["frame,time,kind,conf,x1,y1,x2,y2"]
    lines += [f"{k},{k / 50:.3f},ball,0.6,{900 + k},500,{914 + k},514" for k in range(50)]
    (tmp_path / "detections.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    drift = Drift(
        np.array([0.0, 1.0]), np.zeros((2, 3)), maps=normalised([np.eye(3), onto(later, first)]), size=(1920, 1080)
    )
    drift.save(tmp_path / FILE)
    calibration = Calibration("cam1", LENGTH, WIDTH, first, goal_width_m=GOAL)
    assert len(load_balls(tmp_path, calibration, 0.0))
    ball, now = tmp_path / "ball.csv", time.time() + 100
    for made, again in ((now, False), (now - 50, True)):
        ball.write_text("frame,time,conf,x1,y1,x2,y2\n", encoding="utf-8")  # emptied: found again only if made again
        os.utime(ball, (made, made))
        os.utime(tmp_path / FILE, (now - 20, now - 20))
        assert bool(len(load_balls(tmp_path, calibration, 0.0))) is again


def test_a_frame_goes_back_to_the_first_one_through_its_map():
    first, later = VIEWS[0], VIEWS[1]
    drift = Drift(np.array([0.0, 10.0]), np.zeros((2, 3)), maps=normalised([np.eye(3), onto(later, first)]))
    ground = np.array([[70.0, 40.0], [80.0, 50.0], [75.0, 30.0]])
    seen = later.to_image(ground)
    assert np.allclose(drift.still(None, np.full(3, 10.0), seen), first.to_image(ground), atol=1e-6)
    assert np.allclose(drift.moved(None, np.full(3, 10.0), first.to_image(ground)), seen, atol=1e-6)
    assert drift.follows and not Drift(np.zeros(1), np.zeros((1, 3))).follows


def test_the_level_camera_shows_what_stands_upright(tmp_path):
    """The calibration of a camera that follows play is a camera at the same place looking level: a player seen
    by a frame tilted down and turned aside gets a box with his feet where he stands, and his own height."""
    flat, reference = level(VIEWS[0], (LENGTH / 2, WIDTH / 2))
    assert np.allclose(flat.position(), PLACE, atol=1e-6)
    feet = np.array([[20.0, 25.0], [40.0, 50.0], [80.0, 20.0]])
    assert np.allclose(apply(reference, VIEWS[0].to_image(feet[1:2])), flat.to_image(feet[1:2]), atol=1e-6)
    low, high = flat.to_image(np.c_[feet, np.zeros(3)]), flat.to_image(np.c_[feet, np.full(3, 1.8)])
    assert np.allclose(low[:, 0], high[:, 0], atol=1e-6)  # upright wherever he stands

    later = looking((25.0, 30.0), 1.6)
    found = Drift(
        np.array([0.0, 20.0]),
        np.zeros((2, 3)),
        kept=[0, 0],
        left_px=[0.0, 0.0],
        maps=normalised([np.eye(3), onto(later, VIEWS[0])]),
        size=(1920, 1080),
    )
    found.save(tmp_path / FILE)
    assert json.loads((tmp_path / FILE).read_text(encoding="utf-8"))["follows"] is True
    calibration = follow(
        Calibration("cam1", LENGTH, WIDTH, flat, goal_width_m=GOAL, reference=reference.tolist()), tmp_path
    )
    player = np.array([[20.0, 25.0]])
    foot, head = later.to_image(np.c_[player, [[0.0]]])[0], later.to_image(np.c_[player, [[1.8]]])[0]
    half = abs(head[1] - foot[1]) / 6
    box = np.array([[min(foot[0], head[0]) - half, head[1], max(foot[0], head[0]) + half, foot[1]]])
    still = calibration.still(np.array([20.0]), box)
    stands = flat.to_ground(np.c_[(still[:, 0] + still[:, 2]) / 2, still[:, 3]])
    assert np.allclose(stands, player, atol=0.3)
    tall = np.linalg.norm(flat.to_image(np.c_[player, [[1.8]]]) - flat.to_image(np.c_[player, [[0.0]]]))
    assert still[0, 3] - still[0, 1] == pytest.approx(tall, rel=0.03)
    assert np.allclose(calibration.to_pitch(np.array([foot]), np.array([20.0])), player, atol=0.05)


def test_the_camera_is_found_from_marks_clicked_on_several_frames():
    """No frame shows more than a part of the pitch: the right goal on one, the left goal on another, zoomed, the
    centre circle on a third. Each click becomes a line of sight in the first frame, and one camera fits them all."""
    places = marks.landmarks(LENGTH, WIDTH, GOAL, full=True)
    rng = np.random.default_rng(4)
    points, sights, where = [], [], []
    for view in VIEWS:
        to_first = np.array([[1.0, 0.0, -960.0], [0.0, 1.0, -540.0], [0.0, 0.0, 1.0]]) @ onto(view, VIEWS[0])
        for name, place in places.items():
            pixel = view.to_image(np.array([place]))[0]
            if not in_picture(pixel[None])[0] or name in where:
                continue
            pixel = pixel + rng.normal(scale=0.7, size=2)
            seen = to_first @ np.array([*pixel, 1.0])
            points.append(KnownPoint(name, place, tuple(pixel)))
            sights.append([seen[0] / VIEWS[0].scale, seen[1] / VIEWS[0].scale, seen[2]])
            where.append(name)
    assert len(points) >= 12 and "left penalty spot" in where and "right penalty spot" in where
    line = VIEWS[0].to_image(np.array([[52.5, y] for y in (10.0, 25.0, 45.0, 60.0)]))
    halfway = LinePoints("halfway line", "x", 52.5, [tuple(p) for p in line])
    result = fit_sights(
        points,
        [halfway],
        np.array(sights),
        [np.c_[(line - [960.0, 540.0]) / VIEWS[0].scale, np.ones(len(line))]],
        1920,
        1080,
    )
    assert np.allclose(np.abs(result.model.position()), PLACE, atol=0.4)
    assert result.model.focal == pytest.approx(2.0, rel=0.03)
    assert result.rms_px < 3.0
    again = np.array([[30.0, 20.0], [52.5, 34.0], [70.0, 50.0]])
    assert np.allclose(result.model.to_ground(VIEWS[0].to_image(again)), again, atol=0.3)


def test_the_tracks_go_where_the_camera_moves_the_picture():
    """Between two frames the camera panned and zoomed: the place, the height and the speed of every track follow."""
    mean = np.array([400.0, 300.0, 0.4, 100.0, 5.0, -2.0, 0.0, 1.0])
    held = SimpleNamespace(mean=mean.copy(), covariance=np.diag([4.0, 4.0, 0.01, 9.0, 1.0, 1.0, 0.001, 1.0]))
    waiting = SimpleNamespace(mean=mean + [500.0, 0, 0, 0, 0, 0, 0, 0], covariance=np.eye(8))
    new = SimpleNamespace(mean=None, covariance=None)  # not started yet: left alone
    tracker = SimpleNamespace(tracked_stracks=[held, new], lost_stracks=[waiting])
    carry(tracker, np.array([[1.1, 0.0, 30.0], [0.0, 1.1, -12.0], [0.0, 0.0, 1.0]]))
    assert np.allclose(held.mean, [470.0, 318.0, 0.4, 110.0, 5.5, -2.2, 0.0, 1.1])
    assert np.allclose(np.diag(held.covariance), [4.84, 4.84, 0.01, 10.89, 1.21, 1.21, 0.001, 1.21])
    assert np.allclose(waiting.mean[:2], [1020.0, 318.0])
    assert new.mean is None


def panning_video(path, frames: int = 24, fps: float = 12.0):
    """A video of a wall of marks seen by a camera that pans and zooms in, and the true map of each frame onto
    the first one."""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(5)
    width, height = 960, 540
    wall = np.full((height + 400, width + 700, 3), 90, np.uint8)
    for _ in range(900):
        x, y = int(rng.integers(10, wall.shape[1] - 10)), int(rng.integers(10, wall.shape[0] - 10))
        cv2.rectangle(wall, (x - 7, y - 5), (x + 7, y + 5), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    wall = cv2.GaussianBlur(wall, (3, 3), 0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    shown = []  # wall -> frame
    for n in range(frames):
        zoom, dx, dy = 1.0 + 0.012 * n, 150.0 + 14.0 * n, 120.0 + 3.0 * n
        to_frame = np.array([[zoom, 0.0, -zoom * dx], [0.0, zoom, -zoom * dy], [0.0, 0.0, 1.0]])
        writer.write(cv2.warpPerspective(wall, to_frame, (width, height)))
        shown.append(to_frame)
    writer.release()
    return [shown[0] @ np.linalg.inv(m) for m in shown]


def test_the_map_of_each_frame_is_measured_on_the_video(tmp_path):
    truth = panning_video(tmp_path / "follows.avi")
    found = measure_following(tmp_path / "follows.avi")
    assert found.follows and len(found.times) == len(truth) and found.size == (960, 540)
    grid = np.array([[x, y] for x in (100.0, 480.0, 860.0) for y in (80.0, 270.0, 460.0)])
    for n in (5, 12, 23):  # by the last frame the picture moved by a third of its width and grew by a quarter
        assert np.abs(apply(found.maps[n], grid) - apply(truth[n], grid)).max() < 2.5


def crops(centre, count: int, hue_bin: int, seed: int):
    """Median colours around `centre` (Lab) and their histograms: mostly pixels of one hue, some dark ones."""
    rng = np.random.default_rng(seed)
    hist = np.zeros((count, HIST_SIZE))
    hist[:, 2 * hue_bin + 1], hist[:, 2 * hue_bin], hist[:, 24] = 0.4, 0.2, 0.4
    return np.asarray(centre, float) + rng.normal(scale=[3.0, 2.0, 2.0], size=(count, 3)), hist


def test_two_teams_in_colours_of_the_same_hue_are_told_apart_by_their_hue():
    """Blue against purple: the camera sees both dark and washed out, far from the colours of their names and
    close to each other; their hues still fall in two groups."""
    blue, blue_hist = crops([18.0, 8.0, -28.0], 300, 7, 1)
    purple, purple_hist = crops([19.0, 14.0, -19.0], 300, 8, 2)
    public, public_hist = crops([20.0, 3.0, 6.0], 200, 1, 3)  # dark clothes in front of bare ground
    samples, hists = np.vstack([blue, purple, public]), np.vstack([blue_hist, purple_hist, public_hist])
    found = close_hues(samples, hists, [("A", lab_of("blue")), ("B", lab_of("purple"))])
    assert set(found) == {"A", "B"}
    assert len(found["A"]["lab"]) > 150 and len(found["B"]["lab"]) > 150
    assert np.linalg.norm(np.median(found["A"]["lab"], axis=0) - [18.0, 8.0, -28.0]) < 3
    assert np.linalg.norm(np.median(found["B"]["lab"], axis=0) - [19.0, 14.0, -19.0]) < 3
    # the other way round in the match file: each team still gets its own colour
    swapped = close_hues(samples, hists, [("A", lab_of("purple")), ("B", lab_of("blue"))])
    assert np.linalg.norm(np.median(swapped["A"]["lab"], axis=0) - [19.0, 14.0, -19.0]) < 3
    # only the crops showing the teams' hues are told apart: the public keeps the colour the palette finds for it
    shown = Shown(found, None, ("A", "B"))
    assert shown.ready
    wears = shown.wears(hists)
    assert wears[:600].all() and not wears[600:].any()
    assert shown.classify(blue_hist[:5])[0] == ["A"] * 5 and shown.classify(purple_hist[:5])[0] == ["B"] * 5


def test_one_group_of_hues_or_colours_that_differ_otherwise_are_left_to_the_palette():
    blue, blue_hist = crops([18.0, 8.0, -28.0], 400, 7, 1)
    assert close_hues(blue, blue_hist, [("A", lab_of("blue")), ("B", lab_of("purple"))]) == {}  # one team seen
    purple, purple_hist = crops([19.0, 14.0, -19.0], 400, 8, 2)
    both, hists = np.vstack([blue, purple]), np.vstack([blue_hist, purple_hist])
    assert close_hues(both, hists, [("A", lab_of("blue")), ("B", lab_of("white"))]) == {}
    assert close_hues(both, hists, [("A", lab_of("red")), ("B", lab_of("blue"))]) == {}
    assert close_hues(both, hists, [("A", lab_of("blue")), ("B", None)]) == {}


def test_the_public_behind_a_goal_line_is_not_a_player():
    times = np.arange(0.0, 6.0, 0.5)
    sitting = np.c_[np.full(len(times), 0.3), np.full(len(times), 61.0)]  # near a corner, on the goal line
    assert on_sideline(sitting, times, WIDTH, LENGTH, GOAL)
    assert not on_sideline(sitting, times, WIDTH)  # a small pitch has walls there, and its players
    keeper = np.c_[np.full(len(times), 0.5), np.full(len(times), 35.0)]
    assert not on_sideline(keeper, times, WIDTH, LENGTH, GOAL)
    winger = np.c_[np.linspace(0.5, 30.0, len(times)), np.full(len(times), 61.0)]
    assert not on_sideline(winger, times, WIDTH, LENGTH, GOAL)


def test_a_colour_of_the_match_file_keeps_its_hue():
    """A goalkeeper in red, seen on few crops, and assistant referees in yellow, seen on many: the yellow is not
    taken for the goalkeeper's colour, and no team's colour is spoilt by it."""
    rng = np.random.default_rng(6)

    def cloud(centre, count):
        return np.asarray(centre, float) + rng.normal(scale=2.0, size=(count, 3))

    samples = np.vstack(
        [
            cloud([14.0, 18.0, -35.0], 300),
            cloud([10.0, 0.0, 0.0], 300),
            cloud([60.0, 5.0, 60.0], 200),
            cloud([25.0, 16.0, 16.0], 60),
        ]
    )
    found = palette(
        samples, [("A", lab_of("navy")), ("B", lab_of("black"))], [("A", "goalkeeper", "A-goalkeeper", lab_of("red"))]
    )
    groups = [group for *_, group in found.names]
    keeper = found.centres[groups.index("A-goalkeeper")]
    assert same_hue(keeper, lab_of("red")) and np.linalg.norm(keeper - [25.0, 16.0, 16.0]) < 4
    other = [k for k, group in enumerate(groups) if group.startswith("other-")]
    assert len(other) == 1 and np.linalg.norm(found.centres[other[0]] - [60.0, 5.0, 60.0]) < 4
    assert np.linalg.norm(found.centres[groups.index("A")] - [14.0, 18.0, -35.0]) < 3
