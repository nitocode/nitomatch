"""Court corners out of the frame (nitobad/court.py, camera.py, court_detect.py).

A camera close to the court does not see every corner: the setup page lets the user place such a
corner by eye in a margin around the picture, so its pixel is negative or beyond the width / height.
It must reach the engine as it is: kept in the saved settings, never clamped to the picture, and the
homography, the 3D camera and the snap to the lines must all work with it.
"""

import json

import cv2
import numpy as np
import pytest

from nitobad.camera import Camera
from nitobad.court import COURT_CORNERS, COURT_LENGTH, COURT_WIDTH, Court, court_lines
from nitobad.court_detect import snap_corners

from test_replay import look_at

W, H, F = 1920, 1080, 900.0

# behind baseline A, low and close: the two side-A corners are below the picture, left and right of it
BEHIND = look_at(np.array([3.05, -1.0, 3.5]), [3.05, 6.0, 0.0], f=F, w=W, h=H)
# beside the net: the corners of the near sideline are left and right of the picture
BESIDE = look_at(np.array([-1.5, 6.7, 4.0]), [4.0, 6.7, 0.0], f=F, w=W, h=H)


def clicked(cam: Camera) -> list[list[float]]:
    """The 4 corners as the page sends them: where they really are, to 0.1 px, inside the picture or not."""
    px = cam.project(np.c_[COURT_CORNERS, np.zeros(4)])
    return np.round(px, 1).tolist()


def outside(px) -> np.ndarray:
    px = np.asarray(px, float)
    return (px[:, 0] < 0) | (px[:, 0] > W) | (px[:, 1] < 0) | (px[:, 1] > H)


def visible_floor(cam: Camera, n: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Court points (metres) the camera sees, and their pixels."""
    gx, gy = np.meshgrid(np.linspace(0, COURT_WIDTH, n), np.linspace(0, COURT_LENGTH, 2 * n))
    ground = np.c_[gx.ravel(), gy.ravel()]
    px = cam.project(np.c_[ground, np.zeros(len(ground))])
    seen = ~outside(px)
    return ground[seen], px[seen]


@pytest.mark.parametrize("cam", [BEHIND, BESIDE], ids=["behind", "beside"])
def test_corners_outside_the_picture_are_kept_and_make_the_court(cam):
    corners = clicked(cam)
    assert outside(corners).sum() == 2
    # saved with the job settings (job.json) and the browser draft: plain JSON, nothing clamped
    saved = json.loads(json.dumps({"corners": corners}))["corners"]
    assert saved == corners
    court = Court(np.array(saved))
    assert not court.mirrored
    assert np.allclose(court.image_corners, corners)  # as clicked, outside the picture too
    assert np.allclose(court.to_image(COURT_CORNERS), corners, atol=1e-6)
    ground, px = visible_floor(cam)
    assert len(ground) > 20
    assert np.abs(court.to_court(px) - ground).max() < 0.02  # metres, 0.1 px rounding included
    # the court the analysis writes out (Court.to_json) gives the same homography back
    again = Court(np.array(court.to_json()))
    assert np.allclose(again.to_court(px), court.to_court(px))


@pytest.mark.parametrize("cam", [BEHIND, BESIDE], ids=["behind", "beside"])
def test_the_3d_camera_from_corners_outside_the_picture(cam):
    court = Court(np.array(clicked(cam)))
    f = Camera.focal_from_homography(court, W, H)
    assert f == pytest.approx(F, rel=0.02)
    found = Camera.from_focal(court, W, H, F)
    assert found.corner_error < 0.5
    assert np.linalg.norm(found.center - cam.center) < 0.05


def test_snap_to_the_lines_keeps_corners_outside_the_picture():
    """The snap fine-tunes the corners on the painted lines; it never pulls one back into the picture."""
    corners = clicked(BEHIND)
    frame = np.full((H, W, 3), 60, np.uint8)
    for a, b in court_lines():
        ends = BEHIND.project(np.array([[*a, 0.0], [*b, 0.0]]))
        cv2.line(frame, tuple(int(v) for v in ends[0]), tuple(int(v) for v in ends[1]), (235, 235, 235), 5)
    found = np.array(snap_corners(frame, corners)["corners"])
    assert outside(found).tolist() == outside(corners).tolist()
    assert np.abs(found - corners).max() <= 0.035 * W + 1  # a fine-tuning at most (max_shift)
