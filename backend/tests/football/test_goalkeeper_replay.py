"""The 3D replay of a goalkeeper's moment: the body and the ball put back in metres in front of the marked goal."""

import numpy as np
import pytest

from nitomatch.sports.football.goalkeeper import camera, replay
from nitomatch.sports.football.goalkeeper.goal import GOALS
from nitomatch.sports.football.goalkeeper.measure import View
from nitomatch.sports.football.lens import CameraModel, look_at

SIZE = (1280, 720)
GOAL = GOALS["five"]


def view_from(position, target) -> View:
    rotation, translation = look_at(position, target)
    return View(CameraModel(SIZE[0], SIZE[1], 0.62, camera.LENSES["action"][1], 0.0, rotation, translation), GOAL)


def standing_body(x: float, y: float, eye) -> np.ndarray:
    """17 points of someone standing at (x, y), drawn in the upright plane that faces the camera at `eye`."""
    facing = np.array([eye[0] - x, eye[1] - y, 0.0])
    facing /= np.linalg.norm(facing)
    across = np.cross([0.0, 0.0, 1.0], facing)
    heights = [1.7, 1.72, 1.72, 1.7, 1.7, 1.45, 1.45, 1.15, 1.15, 0.9, 0.9, 0.95, 0.95, 0.5, 0.5, 0.07, 0.07]
    sides = [0, -0.04, 0.04, -0.08, 0.08, -0.2, 0.2, -0.3, 0.3, -0.35, 0.35, -0.12, 0.12, -0.12, 0.12, -0.12, 0.12]
    return np.array([[x, y, 0.0] + s * across + [0, 0, h] for s, h in zip(sides, heights)])


def test_a_standing_goalkeeper_is_put_back_where_they_were():
    view = view_from([0.4, -1.5, 1.1], [0.0, 6.0, 0.9])
    eye = view.model.position()
    truth = standing_body(0.8, 1.2, eye)
    pixels = view.model.to_image(truth)
    frames = 10
    points = np.repeat(pixels[None], frames, axis=0)
    box = np.r_[pixels.min(axis=0), pixels.max(axis=0)]
    rows = {
        "frame": np.arange(frames),
        "box": np.repeat(box[None], frames, axis=0),
        "points": points,
        "state": np.ones(frames, int),
        "ball": np.full((frames, 3), np.nan),
    }
    found = replay.scene(view, rows, 25.0, 0.0, 0.4, [], 1.8)
    joints = np.array(found["joints"][5], float)
    assert np.allclose(joints, truth, atol=0.05)
    assert found["place"][5] == pytest.approx([0.8, 1.2], abs=0.05)
    assert found["camera"]["position"] == pytest.approx([0.4, -1.5, 1.1], abs=1e-3)
    assert found["quality"]["keeper_pct"] == 100.0


def test_a_ball_is_placed_by_its_width():
    view = view_from([0.4, -1.5, 1.1], [0.0, 6.0, 0.9])
    ball = np.array([[-0.5, 5.0, 0.6], [1.0, 9.0, 1.4]])
    eye, rays = camera.sights(view.model, view.model.to_image(ball))
    middle = view.model.to_image(ball)
    # the width the ball takes in the picture: the angle 22 cm make at its distance, across the line of sight
    far = np.linalg.norm(ball - eye, axis=1)
    across = np.cross(rays, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across, axis=1)[:, None]
    edge = view.model.to_image(ball + across * GOAL.ball_m / 2)
    width = 2 * np.linalg.norm(edge - middle, axis=1)
    found = replay.ball_3d(view, np.c_[middle, width])
    assert np.allclose(found, ball, atol=0.03 * far.max())
    # too small to be placed, or unseen
    assert np.isnan(replay.ball_3d(view, [[600.0, 300.0, 3.0], [np.nan, np.nan, np.nan]])).all()
