"""The goalkeeper's goal: its sizes, the angle a shot leaves, the camera fitted on the posts and the bar, and what
a marked goal places in metres (feet on the ground, or the apparent size when the camera lies on the ground)."""

import math

import numpy as np
import pytest

from nitomatch.sports.football.goalkeeper import camera, measure
from nitomatch.sports.football.goalkeeper.goal import GOALS, bisector, cover, goal_of, zone
from nitomatch.sports.football.lens import CameraModel, look_at

SIZE = (1280, 720)


def model_at(position, target, k1: float = -0.25) -> CameraModel:
    rotation, translation = look_at(position, target)
    return CameraModel(SIZE[0], SIZE[1], 0.62, k1, 0.0, rotation, translation)


FRAME = ("left_foot", "right_foot", "left_top", "right_top")


def clicks_of(model: CameraModel, goal, side: str = "behind", lens: str = "action", names=FRAME) -> dict:
    """What an owner would click on the picture of `model`: the feet and tops of the posts (and the marks of
    the ground in `names`), points along the bar and the posts."""
    marks = {name: model.to_image(np.array([xyz]))[0].tolist() for name, xyz in goal.marks().items() if name in names}
    lines = {}
    for name in ("bar", "left_post", "right_post"):
        a, b = goal.lines()[name]
        lines[name] = model.to_image(np.linspace(a, b, 6)).tolist()
    return {"lens": lens, "side": side, "marks": marks, "lines": lines}


def test_goal_formats():
    assert goal_of({"format": "futsal"}).width == 3.0
    assert goal_of({"format": "futsal"}).hold_s == 4.0
    assert goal_of(None).width == 7.32
    assert goal_of({"format": "custom", "width_m": 5, "height_m": 2}).height == 2.0
    # what a saved view keeps of its goal reads back as the same goal
    for goal in (GOALS["five"], goal_of({"format": "custom", "width_m": 5, "height_m": 2})):
        assert goal_of(goal.to_json()).width == goal.width
    with pytest.raises(ValueError):
        goal_of({"format": "custom", "width_m": 40, "height_m": 2})


def test_zone_of_the_goal():
    goal = GOALS["eleven"]
    assert zone(goal, -3.0, 0.3) == {"column": "left", "row": "low", "on_target": True}
    assert zone(goal, 0.0, 2.2) == {"column": "centre", "row": "high", "on_target": True}
    assert zone(goal, 4.2, 1.0)["on_target"] is False


def test_bisector_and_angle():
    goal = GOALS["eleven"]
    (x, _), angle = bisector(goal, (0.0, 11.0))
    assert x == pytest.approx(0.0)
    assert angle == pytest.approx(2 * math.degrees(math.atan(goal.half / 11.0)), abs=0.01)
    # from the goalkeeper's right, the bisector meets the line nearer the right post, and the angle is smaller
    (x, _), wide = bisector(goal, (9.0, 9.0))
    assert 0.0 < x < goal.half
    assert 0.0 < wide < angle
    # whatever the place of the ball, an angle a goal can fill
    for ball in ((-15.0, 2.0), (0.3, 5.8), (6.0, 7.5), (0.0, 30.0)):
        assert 0.0 <= bisector(goal, ball)[1] < 180.0


def test_cover_on_and_off_the_bisector():
    goal = GOALS["eleven"]
    on = cover(goal, (0.0, 12.0), (0.0, 2.0), 1.0)
    assert on["off_line_m"] == pytest.approx(0.0, abs=1e-6)
    assert on["open_left_m"] == pytest.approx(on["open_right_m"], abs=1e-6)
    off = cover(goal, (0.0, 12.0), (1.0, 2.0), 1.0)
    assert off["off_line_m"] == pytest.approx(1.0, abs=1e-6)
    assert off["open_left_m"] > off["open_right_m"]
    # coming off the line closes the angle
    assert cover(goal, (0.0, 12.0), (0.0, 4.0), 1.0)["open_left_m"] < on["open_left_m"]


def test_camera_fitted_from_behind_the_goal():
    goal = GOALS["five"]
    # an action camera on a small tripod behind the net: the bar and the near post are long enough in the
    # picture to tell how its lens bends
    true = model_at([0.8, -2.0, 1.2], [0.0, 6.0, 1.0])
    fitted = camera.from_clicks(goal, clicks_of(true, goal), *SIZE)
    assert fitted.lens_fitted
    assert fitted.rms_px < 2.0
    # the goal alone is one flat thing: how far behind it the camera is trades against its focal length, so
    # the camera is placed to half a metre, and what stands near the goal plane to much less
    assert np.allclose(fitted.position, [0.8, -2.0, 1.2], atol=0.6)
    saved = camera.to_json(fitted, goal)
    view = measure.View.load(saved)
    assert view.side == "behind"
    assert view.goal.width == goal.width
    hand = true.to_image(np.array([[1.2, 0.8, 1.5]]))
    assert np.allclose(view.across(hand, 0.8)[0], [1.2, 1.5], atol=0.15)


def test_camera_fitted_on_posts_out_of_the_picture():
    goal = GOALS["five"]
    # a camera close behind the net sees neither post whole: the owner clicks them where they would be, in the
    # margin around the picture, and their pixels are negative or beyond the width / height
    true = model_at([0.6, -1.0, 1.2], [0.6, 6.0, 1.4], k1=camera.LENSES["action"][1])
    clicks = clicks_of(true, goal)
    out = [n for n, (u, v) in clicks["marks"].items() if u < 0 or v < 0 or u > SIZE[0] or v > SIZE[1]]
    assert {"left_foot", "right_foot"} <= set(out)
    fitted = camera.from_clicks(goal, clicks, *SIZE)
    assert fitted.rms_px < 2.0
    assert np.allclose(fitted.position, [0.6, -1.0, 1.2], atol=0.6)


def test_marks_on_the_ground_place_the_camera_better():
    goal = GOALS["eleven"]
    true = model_at([1.0, -4.0, 1.5], [0.0, 6.0, 1.0], k1=camera.LENSES["action"][1])
    names = (*FRAME, "spot", "area_left", "area_right")
    fitted = camera.from_clicks(goal, clicks_of(true, goal, names=names), *SIZE)
    assert fitted.rms_px < 2.0
    assert np.allclose(fitted.position, [1.0, -4.0, 1.5], atol=0.25)
    assert fitted.model.focal == pytest.approx(0.62, abs=0.04)


def test_camera_fitted_in_front_of_the_goal():
    goal = GOALS["five"]
    # a phone on the pitch, nine metres out: the goal is too small in the picture to tell the lens, which is
    # taken as the kind of camera said
    true = model_at([1.5, 9.0, 1.6], [0.0, 0.0, 1.0], k1=0.0)
    fitted = camera.from_clicks(goal, clicks_of(true, goal, "front", "wide"), *SIZE)
    assert not fitted.lens_fitted
    assert fitted.rms_px < 2.0
    assert np.allclose(fitted.position, [1.5, 9.0, 1.6], atol=0.4)
    assert measure.View(fitted.model, goal).side == "front"


def test_too_few_clicks_are_refused():
    goal = GOALS["eleven"]
    with pytest.raises(ValueError):
        camera.from_clicks(goal, {"marks": {"left_foot": [100, 500]}, "lines": {}}, *SIZE)


def test_ground_trusted_from_a_high_camera_only():
    high = model_at([1.0, -2.5, 1.4], [0.0, 6.0, 1.0])
    low = model_at([3.0, -1.8, 0.16], [0.0, 6.0, 1.0])
    assert camera.ground_trust(high, 5.0) == 1.0
    assert camera.ground_trust(low, 5.0) == 0.0
    view = measure.View(high, GOALS["eleven"])
    pixel = high.to_image(np.array([[1.0, 4.0, 0.0]]))
    assert np.allclose(view.ground(pixel)[0], [1.0, 4.0], atol=0.05)
    assert not np.isfinite(measure.View(low, GOALS["eleven"]).ground(low.to_image(np.array([[1.0, 4.0, 0.0]])))).any()


def test_placed_by_size_when_the_camera_lies_on_the_ground():
    low = model_at([3.0, -1.8, 0.16], [0.0, 6.0, 1.0])
    view = measure.View(low, GOALS["eleven"])
    # somebody standing three metres off the line: the middle of their body, and half a metre of it in pixels
    middle, low_end, high_end = low.to_image(np.array([[0.5, 3.0, 1.2], [0.5, 3.0, 0.95], [0.5, 3.0, 1.45]]))
    px_per_m = np.linalg.norm(high_end - low_end) / 0.5
    found = view.by_size([middle], [px_per_m], upright=True)[0]
    assert np.allclose(found, [0.5, 3.0], atol=0.2)
    assert not np.isfinite(view.by_size([[np.nan, np.nan]], [px_per_m])).any()


def test_origin_of_a_shot_by_the_ground_or_the_ball_size():
    goal = GOALS["eleven"]
    ball_at = np.array([[2.0, 8.0, goal.ball_m / 2]])
    for model, expected in (
        (model_at([1.0, -2.5, 1.4], [0.0, 6.0, 1.0]), "ground"),
        (model_at([3.0, -1.8, 0.16], [0.0, 6.0, 1.0]), "size"),
    ):
        view = measure.View(model, goal)
        centre = model.to_image(ball_at)[0]
        edges = model.to_image(ball_at + [[0.0, 0.0, goal.ball_m / 2], [0.0, 0.0, -goal.ball_m / 2]])
        width = float(np.linalg.norm(edges[0] - edges[1]))
        found, read = measure.origin(view, centre, width, goal.ball_m)
        assert read == expected
        assert np.allclose(found, [2.0, 8.0], atol=0.6 if expected == "ground" else 1.5)
    # a ball of a few pixels says nothing of its distance
    assert measure.origin(view, centre, 3.0, goal.ball_m) == (None, None)


def test_position_never_behind_the_line_and_rounded():
    view = measure.View(model_at([1.0, -2.5, 1.4], [0.0, 6.0, 1.0]), GOALS["eleven"])
    told = measure.position(view, np.array([0.4, -0.3]), np.array([0.69, 5.78]), 1.0)
    assert told["depth_m"] == 0.0
    assert told["angle_deg"] == pytest.approx(64.2, abs=0.5)
    assert told["from"] == {"x_m": 0.69, "y_m": 5.78}
    assert all(v is None or v == round(v, 2) for k, v in told.items() if k.endswith("_m"))
    # a place too far behind the line is somebody else
    places = np.array([[0.0, -2.0], [0.0, 1.0]])
    times = np.array([0.0, 0.1])
    assert measure.last_place(places, 0, times) is None
    assert measure.last_place(places, 1, times) == 1


def _ball_seen(model, goal, places):
    """The middle and the width in pixels of a ball at each of `places` (x, y, z)."""
    places = np.asarray(places, float)
    centres = model.to_image(places)
    up = model.to_image(places + [0.0, 0.0, goal.ball_m / 2])
    down = model.to_image(places - [0.0, 0.0, goal.ball_m / 2])
    return centres, np.linalg.norm(up - down, axis=1)


def test_a_ball_behind_the_line_is_in_the_goal_or_past_a_post():
    goal = GOALS["futsal"]
    model = model_at([0.0, -2.2, 1.0], [0.0, 6.0, 0.8])  # a camera behind the net
    view = measure.View(model, goal)
    # in the net, a little behind the line, between the posts
    centres, widths = _ball_seen(model, goal, [[0.6, -0.4, 0.3], [0.7, -0.6, 0.2], [0.75, -0.7, 0.12]])
    assert measure.in_goal(view, centres, widths, goal.ball_m) == "in"
    # parried past the right post, as near the camera
    centres, widths = _ball_seen(model, goal, [[2.2, -0.3, 0.3], [2.5, -0.5, 0.2], [2.8, -0.7, 0.12]])
    assert measure.in_goal(view, centres, widths, goal.ball_m) == "out"
    # tipped over the bar
    centres, widths = _ball_seen(model, goal, [[0.2, -0.2, 2.6], [0.2, -0.5, 2.7]])
    assert measure.in_goal(view, centres, widths, goal.ball_m) == "out"
    # a ball of a few pixels, or unseen, says nothing
    assert measure.in_goal(view, centres, [3.0, 3.0], goal.ball_m) is None
    assert measure.in_goal(view, [[np.nan, np.nan]], [np.nan], goal.ball_m) is None
