"""A camera that turns during the match (a ball in its net): a synthetic camera turned by known angles, synthetic
boxes, and a small synthetic video whose picture moves the way a turning camera moves it."""

import json

import numpy as np
import pytest

from nitomatch.sports.football.drift import Drift, follow, rotation_between, rotation_vector, run
from nitomatch.sports.football.ground import place
from nitomatch.sports.football.lens import CameraModel, look_at, rodrigues
from nitomatch.sports.football.pitch import Calibration


def camera(width=1920, height=1080, k1=-0.2):
    """A camera 2.5 m high at a corner of a 30 x 18 m pitch, as on the 23 Nov match."""
    rotation, translation = look_at([31.0, 20.0, 2.5], [12.0, 6.0, 0.0])
    return CameraModel(width, height, 0.75, k1, 0.0, rotation, translation)


def turned_camera(model: CameraModel, turn) -> CameraModel:
    """The same camera at the same place, turned by the rotation vector `turn` (radians, in its own frame)."""
    matrix = rodrigues(np.asarray(turn, float))
    return CameraModel(
        model.width, model.height, model.focal, model.k1, model.k2, matrix @ model.rotation, matrix @ model.translation
    )


def boxes_of(model, feet, height=1.8, width_m=0.5):
    low = model.to_image(np.c_[feet, np.zeros(len(feet))])
    high = model.to_image(np.c_[feet, np.full(len(feet), height)])
    half = np.abs(high[:, 1] - low[:, 1]) * width_m / height / 2
    return np.c_[
        low[:, 0] - half, np.minimum(low[:, 1], high[:, 1]), low[:, 0] + half, np.maximum(low[:, 1], high[:, 1])
    ]


TILT = np.radians([1.7, -0.7, 0.4])  # what the camera of the 23 Nov match had turned by at the end


def test_the_rotation_is_found_whatever_walks_away():
    """Directions seen before and after the camera turned; a fifth of them are players who walked off meanwhile."""
    rng = np.random.default_rng(0)
    before = rng.normal(size=(300, 3)) * [0.6, 0.35, 0.0] + [0.0, 0.0, 1.0]
    before /= np.linalg.norm(before, axis=1, keepdims=True)
    after = before @ rodrigues(TILT).T
    walked = rng.choice(300, 60, replace=False)
    after[walked] += rng.normal(scale=0.03, size=(60, 3))
    after /= np.linalg.norm(after, axis=1, keepdims=True)
    matrix, keep = rotation_between(before, after)
    assert np.allclose(rotation_vector(matrix), TILT, atol=1e-4)
    assert keep.sum() >= 235 and keep[walked].mean() < 0.2


def test_pixels_go_back_where_the_calibration_frame_showed_them():
    model = camera()
    drift = Drift(np.array([0.0, 100.0, 110.0]), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], TILT]))
    points = np.array([[3.0, 4.0], [15.0, 9.0], [28.0, 16.0], [1.0, 17.0]])
    home, there = model.to_image(points), turned_camera(model, TILT).to_image(points)
    assert np.abs(there - home).max() > 15  # the picture moved by tens of pixels
    assert np.allclose(drift.still(model, np.full(4, 110.0), there), home, atol=0.05)
    assert np.allclose(drift.moved(model, np.full(4, 110.0), home), there, atol=0.05)
    assert np.allclose(drift.still(model, np.full(4, 50.0), home), home, atol=1e-6)  # before it turned: as it is
    # half way through the turn, half the turn
    half = turned_camera(model, TILT / 2).to_image(points)
    assert np.allclose(drift.moved(model, np.full(4, 105.0), home), half, atol=0.5)
    # boxes: both corners
    boxes = np.c_[there, there + [30.0, 60.0]]
    assert np.allclose(drift.still(model, np.full(4, 110.0), boxes)[:, :2], home, atol=0.05)


def test_a_player_far_away_stays_where_he_is_when_the_camera_tilts():
    """A camera 2.5 m high sees the far half at a few degrees: 1.7 degrees more and the player standing 25 m away
    is placed metres from where he is, unless the calibration follows the camera."""
    model = camera()
    feet = np.array([[6.0, 5.0], [10.0, 12.0], [20.0, 9.0]])
    times = np.array([200.0, 200.0, 200.0])
    seen = boxes_of(turned_camera(model, TILT), feet)
    fixed = Calibration("cam1", 30.0, 18.0, model)
    following = Calibration(
        "cam1",
        30.0,
        18.0,
        model,
        drift=Drift(np.array([0.0, 150.0, 151.0, 300.0]), np.array([[0, 0, 0], [0, 0, 0], TILT, TILT])),
    )
    wrong = np.vstack([place(fixed, times[k : k + 1], seen[k : k + 1])[0] for k in range(3)])
    right = np.vstack([place(following, times[k : k + 1], seen[k : k + 1])[0] for k in range(3)])
    assert np.linalg.norm(wrong[:2] - feet[:2], axis=1).min() > 3.0  # the far ones: metres off
    assert np.linalg.norm(right - feet, axis=1).max() < 0.1


def test_a_shake_is_not_a_turn():
    """The picture swings for a second and comes back (a ball in the net the camera hangs behind), later the
    camera settles somewhere else: one shake, one turn."""
    model = camera()
    times = np.array([0, 5, 10, 10.6, 10.7, 10.8, 10.9, 11.0, 11.6, 15, 20, 25, 27.5, 27.6, 28.8, 30, 35], float)
    swing = np.radians([0.6, 0.3, 0.0])
    turns = np.zeros((len(times), 3))
    turns[4], turns[5], turns[6] = swing, -swing / 2, swing / 4
    turns[13:] = TILT / 2
    found = Drift(times, turns, every_s=5.0).summary(model)
    assert found["moved"] and len(found["turns"]) == 1 and len(found["shakes"]) == 1
    assert found["shakes"][0]["t"] == 10.7 and found["shakes"][0]["swing_px"] > 5 and found["shakes"][0]["px"] < 1
    assert found["turns"][0]["t"] == 27.6 and found["turns"][0]["px"] > 5
    assert found["max_px"] == found["end_px"] == found["turns"][0]["px"]  # the shake does not count
    still = Drift(times[:3], np.zeros((3, 3))).summary(model)
    assert not still["moved"] and still["turns"] == [] and still["shakes"] == []


def test_the_file_is_read_again_and_the_calibration_follows(tmp_path):
    model = camera()
    drift = Drift(
        np.array([0.0, 5.0, 10.0]),
        np.array([[0, 0, 0], TILT / 4, TILT]),
        at_s=5.0,
        camera="cam1",
        kept=[900, 800, 700],
        left_px=[0.1, 0.3, 0.5],
    )
    drift.save(tmp_path / "drift.json", model)
    again = Drift.load(tmp_path / "drift.json")
    assert np.allclose(again.times, drift.times) and np.allclose(again.turns, drift.turns, atol=1e-6)
    assert again.kept == [900, 800, 700] and again.at_s == 5.0
    assert json.loads((tmp_path / "drift.json").read_text(encoding="utf-8"))["summary"]["moved"]
    calibration = Calibration("cam1", 30.0, 18.0, model)
    assert follow(calibration, tmp_path / "nowhere") is calibration  # not measured: as it is
    followed = follow(calibration, tmp_path)
    pixel = model.to_image(np.array([[12.0, 8.0]]))
    assert np.allclose(calibration.to_pitch(pixel, [10.0]), calibration.to_pitch(pixel))  # no drift: no change
    assert np.linalg.norm(followed.to_pitch(pixel, [10.0]) - calibration.to_pitch(pixel)) > 1.0
    assert np.allclose(followed.to_pitch(pixel, [0.0]), calibration.to_pitch(pixel), atol=1e-6)


def moving_picture(path, model, turn_of, seconds=8.0, fps=10.0):
    """A video of a wall of marks, seen by a camera that turns by turn_of(t) (a rotation vector), with a "player"
    walking across (he does not follow the picture)."""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(3)
    wall = np.full((model.height + 120, model.width + 120, 3), 90, np.uint8)
    for _ in range(260):
        x, y = int(rng.integers(10, wall.shape[1] - 10)), int(rng.integers(10, wall.shape[0] - 10))
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.rectangle(wall, (x - 6, y - 4), (x + 6, y + 4), colour, -1)
    wall = cv2.GaussianBlur(wall, (3, 3), 0)
    ys, xs = np.mgrid[0 : model.height, 0 : model.width]
    pixels = np.c_[xs.ravel(), ys.ravel()].astype(float)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (model.width, model.height))
    for n in range(int(seconds * fps)):
        t = n / fps
        home = Drift(np.array([0.0]), np.array([turn_of(t)])).still(model, np.zeros(len(pixels)), pixels) + 60
        frame = cv2.remap(
            wall,
            home[:, 0].reshape(ys.shape).astype(np.float32),
            home[:, 1].reshape(ys.shape).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        cv2.rectangle(frame, (int(20 + 30 * t), 100), (int(50 + 30 * t), 190), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_the_turn_of_the_camera_is_measured_on_the_video(tmp_path):
    """The picture of a fixed scene, moved as a camera turning by 1 degree at 4 s moves it: `drift` finds the turn,
    when it happened, and sends the pixels back."""
    pytest.importorskip("cv2")
    model = camera(480, 270)
    turn = np.radians([1.0, -0.5, 0.3])
    video = moving_picture(tmp_path / "a.avi", model, lambda t: turn if t >= 4.0 else np.zeros(3))
    calibration = Calibration("cam1", 30.0, 18.0, model, at_s=0.5)
    done = run(video, calibration, tmp_path / "cam1" / "drift.json", every_s=1.0)
    drift = done["drift"]
    assert done["note"] is None and done["moved"] and done["at_s"] == 0.5
    assert np.allclose(np.degrees(drift.turn([6.0])[0]), np.degrees(turn), atol=0.06)
    assert np.abs(np.degrees(drift.turn([2.0])[0])).max() < 0.03
    assert len(done["turns"]) == 1 and 3.8 <= done["turns"][0]["t"] <= 4.2 and not done["shakes"]
    # between the looks before and after the turn, more looks were taken: the moment is known to 0.1 s
    around = drift.times[(drift.times > 3.0) & (drift.times < 5.0)]
    assert len(around) >= 4 and np.diff(around).min() <= 0.15
    followed = follow(calibration, tmp_path / "cam1")
    point = np.array([[12.0, 8.0]])
    seen = turned_camera(model, turn).to_image(point)
    assert np.linalg.norm(followed.to_pitch(seen, [6.0]) - point) < 0.25
    assert np.linalg.norm(calibration.to_pitch(seen) - point) > 0.5


def test_a_video_with_nothing_to_follow_leaves_the_calibration_as_it_is(tmp_path):
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "plain.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 180))
    for _ in range(30):
        writer.write(np.full((180, 320, 3), (40, 140, 40), np.uint8))
    writer.release()
    calibration = Calibration("cam1", 30.0, 18.0, camera(320, 180))
    done = run(video, calibration, tmp_path / "drift.json")
    assert done["note"] and not done["moved"] and len(done["drift"].times) == 0
    assert follow(calibration, tmp_path) is calibration


def test_the_movement_measured_during_the_detection_is_taken_once(tmp_path, monkeypatch):
    """`detect --movement` measured it: `drift` takes it when it is of this video as it is now, then removes it."""
    import os
    from dataclasses import replace

    from nitomatch.sports.football import drift as dr
    from nitomatch.sports.football import frames

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not read here")
    monkeypatch.setattr(frames, "size", lambda _: (640, 360, 25.0, 3))
    measured = dr.Drift(np.arange(3) / 25.0, np.zeros((3, 3)), 0.0, maps=np.tile(np.eye(3), (3, 1, 1)), size=(640, 360))
    measured.save(tmp_path / dr.AHEAD)
    found = dr.ahead(video, tmp_path)
    assert found is not None and found.follows and len(found.times) == 3
    assert not (tmp_path / dr.AHEAD).exists() and dr.ahead(video, tmp_path) is None  # taken once
    # measured on another picture size, or before the video was put there again: measured again
    for size, stamp in (((1920, 1080), None), ((640, 360), video.stat().st_mtime + 10)):
        replace(measured, size=size).save(tmp_path / dr.AHEAD)
        if stamp:
            os.utime(video, (stamp, stamp))
        assert dr.ahead(video, tmp_path) is None and not (tmp_path / dr.AHEAD).exists()
