"""The marks of a camera that follows play found without clicks (autocalib.py), on a synthetic camera: one place
on a stand, turned from one goal to the other and zoomed by known amounts, the painted lines of a full-size pitch
drawn on each of its frames as the line masks of a video would show them."""

import cv2
import numpy as np
import pytest

from nitomatch.sports.football import autocalib
from nitomatch.sports.football.calibrate import PitchSize
from nitomatch.sports.football.drift import Drift, normalised
from nitomatch.sports.football.formats import PITCHES
from nitomatch.sports.football.lens import CameraModel, look_at
from nitomatch.sports.football.pitch import lines as pitch_lines

LENGTH, WIDTH, GOAL = 105.0, 68.0, 7.32
PLACE = [50.0, 80.0, -8.0]  # on a stand at the halfway line, 12 m behind the near touchline, 8 m up (z down)
SCALE = 0.5  # the frames are looked at half as big


def looking(target, focal: float) -> CameraModel:
    rotation, translation = look_at(PLACE, [*target, 0.0], up=(0.0, 0.0, -1.0))
    return CameraModel(1920, 1080, focal, 0.0, 0.0, rotation, translation)


def lens(model: CameraModel) -> np.ndarray:
    f = model.focal * model.scale
    return np.array([[f, 0.0, model.width / 2], [0.0, f, model.height / 2], [0.0, 0.0, 1.0]])


def onto(model: CameraModel, first: CameraModel) -> np.ndarray:
    """The map that sends the picture of `model` onto the picture of `first` (the same place)."""
    return lens(first) @ first.rotation @ model.rotation.T @ np.linalg.inv(lens(model))


# from the left goal to the right one and back to the middle, zooming in and out: 14 frames, one a second
TARGETS = [(8, 30), (16, 32), (24, 36), (34, 30), (44, 38), (52, 34), (60, 30), (70, 36), (80, 32), (90, 34)]
TARGETS += [(98, 30), (84, 40), (66, 28), (52, 34)]
FOCALS = [1.9, 1.7, 1.5, 1.4, 1.3, 1.2, 1.3, 1.4, 1.5, 1.7, 1.9, 1.6, 1.4, 1.2]
VIEWS = [looking(t, f) for t, f in zip(TARGETS, FOCALS)]
TIMES = np.arange(len(VIEWS), dtype=float)
MOTION = Drift(TIMES, np.zeros((len(VIEWS), 3)), maps=normalised([onto(v, VIEWS[0]) for v in VIEWS]), size=(1920, 1080))
KIND = PITCHES["full"]


def masks() -> np.ndarray:
    """The painted lines each frame shows, two pixels wide at the scale looked at."""
    out = []
    for view in VIEWS:
        mask = np.zeros((540, 960), np.uint8)
        for line in autocalib.drawing(KIND, LENGTH, WIDTH, GOAL):
            dense = autocalib._along([line], 0.25)
            seen = view.to_image(dense) * SCALE
            for piece in np.split(seen, np.where(~np.isfinite(seen).all(1))[0]):
                piece = piece[np.isfinite(piece).all(1)]
                if len(piece) > 1 and np.abs(piece).max() < 1e5:
                    cv2.polylines(mask, [np.round(piece).astype(np.int32)], False, 1, 2)
        out.append(mask)
    return np.array(out)


MASKS = masks()


def test_the_first_frame_s_focal_length_shows_in_the_movement_alone():
    found = autocalib.first_focal(MOTION)
    assert found == pytest.approx(VIEWS[0].focal * VIEWS[0].scale, rel=0.01)


def test_a_camera_that_does_not_turn_tells_nothing_of_its_focal_length():
    still = Drift(TIMES, np.zeros((len(VIEWS), 3)), maps=normalised([np.eye(3)] * len(VIEWS)), size=(1920, 1080))
    assert autocalib.first_focal(still) is None


def test_the_ground_is_square_to_the_two_ways_the_lines_run():
    axes, _ = autocalib.ground_axes(MOTION, VIEWS[0].focal * VIEWS[0].scale, TIMES, MASKS, SCALE)
    truth = VIEWS[0].rotation  # pitch -> first camera: its columns are the pitch's x, y and z (down)
    assert axes[0] @ truth[:, 0] == pytest.approx(1.0, abs=1e-4)  # along the length, to the right
    assert axes[1] @ truth[:, 1] == pytest.approx(1.0, abs=1e-4)  # across, towards the camera
    assert axes[2] @ truth[:, 2] == pytest.approx(-1.0, abs=1e-4)  # up


def test_upright_lines_beyond_the_pitch_do_not_stand_the_ground_on_its_side():
    # the columns of a stand behind the far touchline, many and tall: more line length than the lines across the
    # pitch, and square to those along it; free of the camera's tilt, they and the lines along the length would
    # make the best pair, the ground standing on its side
    with_columns = MASKS.copy()
    for mask, view in zip(with_columns, VIEWS):
        for x in np.arange(-10.0, LENGTH + 10.0, 2.0):
            ends = view.to_image(np.array([[x, -6.0, 0.0], [x, -6.0, -25.0]])) * SCALE
            if np.isfinite(ends).all() and np.abs(ends).max() < 1e5:
                cv2.line(mask, *[tuple(int(v) for v in np.round(e)) for e in ends], 1, 2)
    axes, _ = autocalib.ground_axes(MOTION, VIEWS[0].focal * VIEWS[0].scale, TIMES, with_columns, SCALE)
    truth = VIEWS[0].rotation
    assert axes[2] @ truth[:, 2] == pytest.approx(-1.0, abs=1e-3)  # up, still
    assert axes[0] @ truth[:, 0] == pytest.approx(1.0, abs=1e-3)


def test_the_lines_are_named_as_the_clicks_name_them():
    named = autocalib.named_lines(KIND, LENGTH, WIDTH, GOAL)
    known = pitch_lines(LENGTH, WIDTH, GOAL, full="full")
    assert set(named) == set(known)
    for name, (axis, value, (low, high)) in named.items():
        assert (axis, value) == (known[name][0], pytest.approx(known[name][1]))
        assert low < high
    assert named["left penalty area, top side"][2] == pytest.approx((0.0, 16.5))
    assert named["right goal area line"][2] == pytest.approx((34.0 - 3.66 - 5.5, 34.0 + 3.66 + 5.5))


def test_the_marks_are_found_and_the_camera_fitted_without_a_click():
    found = autocalib.find_in("cam1", "synthetic.mp4", MOTION, PitchSize(None, None, GOAL, "full"), TIMES, MASKS, SCALE)
    fit = found.fit
    assert fit.rms_px < 3.0
    assert fit.size[0] == pytest.approx(LENGTH, abs=1.0)
    assert fit.size[1] == pytest.approx(WIDTH, abs=1.0)
    assert np.linalg.norm(fit.model.position() - PLACE) < 1.0
    names = {ln.name for ln in found.clicks.lines}
    assert {"top touchline", "halfway line", "left penalty area line", "right penalty area line"} <= names
    assert len({ln.at_s for ln in found.clicks.lines}) >= 5  # on several frames
    assert found.clicks.points  # and marks where two of them cross
    for p in found.clicks.points:  # where the true camera of that frame sees them
        seen = VIEWS[int(p.at_s)].to_image([autocalib_mark(p.name)])[0]
        assert np.hypot(*(seen - p.pixel)) < 10.0


def autocalib_mark(name):
    from nitomatch.sports.football.pitch import landmarks

    return landmarks(LENGTH, WIDTH, GOAL, full="full")[name]


def test_the_white_lines_of_the_turf_are_kept_not_the_people_on_it():
    frame = np.zeros((540, 960, 3), np.uint8)
    frame[:] = (40, 120, 60)  # turf (BGR)
    frame += np.random.default_rng(0).integers(0, 12, frame.shape, dtype=np.uint8)  # its grain
    cv2.line(frame, (100, 300), (860, 260), (235, 240, 235), 3)  # a painted line
    cv2.rectangle(frame, (400, 100), (430, 180), (240, 240, 240), -1)  # a white shirt
    mask, _ = autocalib.line_mask(frame, 1.0, people=[(395.0, 95.0, 435.0, 185.0)])
    assert mask[275:290, 300:700].sum() > 300  # the line, along its length
    assert mask[90:190, 390:440].sum() == 0  # nothing of the player
    assert mask[:250].sum() + mask[320:].sum() < 50  # nor of the grain


def test_the_people_of_the_next_frame_are_taken_out_of_the_lines(tmp_path, monkeypatch):
    """The detector looked at 1 frame out of 2: on a frame it did not look at, the people it found on the frame next
    to it are taken out of the lines (none were before, and the players stayed in the lines). The frames read are
    the same as when it looked at every frame."""
    detections = tmp_path / "detections.csv"
    rows = ["frame,time,kind,x1,y1,x2,y2"] + [f"{n},{n / 50:.4f},person,10,10,20,40" for n in range(0, 500, 2)]
    detections.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert autocalib.detected_frames(detections).tolist() == list(range(0, 500, 2))
    assert autocalib.detected_frames(tmp_path / "none.csv").size == 0
    assert autocalib.people_at(detections, [0.02, 0.04, 20.0], 50.0) == {
        0: [(10.0, 10.0, 20.0, 40.0)],
        1: [(10.0, 10.0, 20.0, 40.0)],
        2: [],  # nothing detected near it
    }

    class Capture:
        def __init__(self, _):
            self.at = 0

        def get(self, what):
            return {cv2.CAP_PROP_FPS: 50.0, cv2.CAP_PROP_FRAME_COUNT: 500, cv2.CAP_PROP_FRAME_WIDTH: 640}[what]

        def set(self, _, value):
            self.at = int(value)

        def read(self):
            return True, np.zeros((360, 640, 3), np.uint8)

        def release(self):
            pass

    seen = {}
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(autocalib, "line_mask", lambda frame, scale, people: (seen.setdefault(len(seen), people), 0))
    motion = Drift(np.arange(500) / 50.0, np.zeros((500, 3)), maps=np.tile(np.eye(3), (500, 1, 1)), size=(640, 360))
    times, _, _ = autocalib.sample(tmp_path / "clip.mp4", motion, frames=7, detections=detections)
    assert any(round(t * 50) % 2 for t in times)  # frames the detector did not look at...
    assert all(people for people in seen.values())  # ...with people all the same
