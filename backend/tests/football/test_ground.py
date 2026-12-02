"""Where a followed person stands when their legs are hidden: a synthetic camera and synthetic boxes."""
import numpy as np

from nitomatch.sports.football.ground import stand, whole
from nitomatch.sports.football.lens import CameraModel, look_at
from nitomatch.sports.football.stats import on_pitch


def camera():
    """A camera 2.5 m high at a corner of a 30 x 18 m pitch, as on the 23 Nov match."""
    rotation, translation = look_at([31.0, 20.0, 2.5], [12.0, 6.0, 0.0])
    return CameraModel(1920, 1080, 0.75, 0.0, 0.0, rotation, translation)


def boxes_of(model, feet, height=1.8, width_m=0.5):
    """The boxes of a person standing at `feet` (N, 2): from the head to the feet, as the camera sees them."""
    low = model.to_image(np.c_[feet, np.zeros(len(feet))])
    high = model.to_image(np.c_[feet, np.full(len(feet), height)])
    half = np.abs(high[:, 1] - low[:, 1]) * width_m / height / 2
    return np.c_[low[:, 0] - half, np.minimum(low[:, 1], high[:, 1]), low[:, 0] + half,
                 np.maximum(low[:, 1], high[:, 1])]


def test_hidden_legs_keep_the_distance_of_the_boxes_around():
    """A player walks across the far side; for a second he is behind someone and his box stops at the waist: the
    bottom of that box is metres further away, where he stands is not."""
    model = camera()
    times = np.arange(0, 6, 0.1)
    feet = np.c_[5 + 1.5 * times, np.full(len(times), 6.0)]
    boxes = boxes_of(model, feet)
    hidden = (times >= 2.0) & (times < 3.0)
    boxes[hidden, 3] = boxes[hidden, 1] + 0.5 * (boxes[hidden, 3] - boxes[hidden, 1])
    naive = model.to_ground(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    found, seen = stand(model, times, boxes)
    assert list(seen) == list(~hidden) == list(whole(model, boxes))
    assert np.linalg.norm(naive[hidden] - feet[hidden], axis=1).min() > 3.0     # the bottom of the box: far off
    assert np.linalg.norm(found[hidden] - feet[hidden], axis=1).max() < 0.6     # where he must be
    assert np.allclose(found[~hidden], feet[~hidden], atol=0.05)


def test_a_track_never_seen_whole_keeps_the_bottom_of_its_boxes():
    model = camera()
    times = np.arange(0, 2, 0.1)
    boxes = boxes_of(model, np.c_[np.full(len(times), 12.0), np.full(len(times), 8.0)])
    found, seen = stand(model, times, boxes)
    assert seen.all() and np.allclose(found, [12.0, 8.0], atol=0.05)
    cut = boxes.copy()
    cut[:, 3] = 1080.0   # every box cut by the bottom of the image: nothing better to go by
    found, seen = stand(model, times, cut)
    assert not seen.any() and np.isfinite(found).all()


def test_a_goalkeeper_in_his_goal_is_on_the_pitch():
    metres = np.array([[-2.0, 9.0], [-2.0, 2.0], [31.5, 9.5], [15.0, -0.5], [-4.0, 9.0]])
    assert list(on_pitch(metres, 30.0, 18.0)) == [False, False, False, True, False]
    assert list(on_pitch(metres, 30.0, 18.0, goal_width_m=3.0)) == [True, False, True, True, False]


def test_nobody_stands_behind_a_goal_line_but_in_the_goal():
    """The far goalkeeper's feet are hidden on every box of his track (the foot of the boards): the bottom of his
    boxes lands 10 m behind the goal line. Seen through the goal mouth, he is in the goal. A player by the far
    corner flag, feet hidden too, is on the goal line where he is seen. Someone beyond a touchline (a neighbouring
    pitch) stays where the boxes say: off the pitch."""
    from nitomatch.sports.football.ground import place
    from nitomatch.sports.football.pitch import Calibration
    calib = Calibration("cam1", 30.0, 18.0, camera(), goal_width_m=3.0)
    times = np.arange(0, 2, 0.1)

    def hidden_legs(x, y):
        boxes = boxes_of(calib.model, np.c_[np.full(len(times), x), np.full(len(times), y)])
        boxes[:, 3] = boxes[:, 1] + 0.7 * (boxes[:, 3] - boxes[:, 1])
        return boxes
    keeper = hidden_legs(0.2, 9.2)
    naive = calib.to_pitch(np.c_[(keeper[:, 0] + keeper[:, 2]) / 2, keeper[:, 3]])
    found, _ = place(calib, times, keeper)
    assert naive[:, 0].max() < -5 and np.allclose(found[:, 0], -0.4) and np.abs(found[:, 1] - 9.2).max() < 0.6
    assert on_pitch(found, 30.0, 18.0, goal_width_m=3.0).all()
    found, _ = place(calib, times, hidden_legs(0.5, 3.0))
    assert np.allclose(found[:, 0], 0.0) and np.abs(found[:, 1] - 3.0).max() < 0.8 and on_pitch(found, 30.0, 18.0).all()
    beside = boxes_of(calib.model, np.c_[np.full(len(times), 10.0), np.full(len(times), -5.0)])
    found, _ = place(calib, times, beside)
    assert np.allclose(found, [10.0, -5.0], atol=0.05) and not on_pitch(found, 30.0, 18.0, goal_width_m=3.0).any()
