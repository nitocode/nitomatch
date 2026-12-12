"""The ball followed through the boxes of a video: synthetic boxes only (no video, no GPU)."""

import numpy as np

from nitomatch.sports.football.ball import follow, follow_file, read, still

FPS = 50.0


def box(frame, x, y, conf=0.5, size=14.0):
    return [frame, frame / FPS, conf, x - size / 2, y - size / 2, x + size / 2, y + size / 2]


def test_the_ball_is_a_path_not_the_best_box_of_each_frame():
    """The ball rolls across the image, seen weakly and missed one frame out of seven; a white shoe far from it is
    "seen" as a ball, with a high score, on a few frames: the path keeps the ball."""
    rows = []
    for f in range(100):
        if f % 7 != 3:
            rows.append(box(f, 100 + 6 * f, 300 + f, conf=0.2))
        if f in (20, 21, 22, 60):
            rows.append(box(f, 900, 80, conf=0.9))
    boxes = np.array(sorted(rows))
    kept = boxes[follow(boxes, FPS)]
    assert len(kept) == sum(1 for f in range(100) if f % 7 != 3) and (kept[:, 2] == 0.2).all()
    assert len(np.unique(kept[:, 0])) == len(kept)  # one box a frame at most


def test_unseen_for_long_the_path_starts_again_but_not_for_a_lone_weak_box():
    rows = [box(f, 100 + 4 * f, 300) for f in range(41)]  # seen for 0.8 s...
    rows.append(box(120, 700, 90, conf=0.15))  # ...a lone weak box far away...
    rows += [box(f, 1200 - 3 * (f - 200), 500) for f in range(200, 261)]  # ...and the ball again 3 s later, elsewhere
    boxes = np.array(rows)
    kept = boxes[follow(boxes, FPS)]
    assert sorted(kept[:, 0].astype(int)) == list(range(41)) + list(range(200, 261))


def test_a_ball_cannot_cross_the_image_between_two_frames():
    """Two balls on the pitch (a second one lying by the boards): the path stays on the one it follows, it does not
    hop between them as each is seen better."""
    rows = []
    for f in range(100):
        rows.append(box(f, 200 + 5 * f, 400, conf=0.3 if f % 2 else 0.6))
        rows.append(box(f, 1500, 150, conf=0.5))
    boxes = np.array(rows)
    kept = boxes[follow(boxes, FPS)]
    assert len(kept) == 100 and len({round(float(x)) for x in (kept[:, 3] + kept[:, 5]) / 2}) in (1, 100)


def test_a_spot_seen_all_match_long_is_not_the_ball():
    """A mark on the pitch "seen" as a ball now and then for three minutes; the real ball rolls around."""
    rows = [box(f, 500, 400, conf=0.15) for f in range(0, 9000, 100)]
    rows += [box(f, 300 + 0.1 * f, 600 + 30 * np.sin(f / 50), conf=0.6) for f in range(0, 9000, 3)]
    boxes = np.array(sorted(rows))
    fixed = still(boxes)
    assert fixed.sum() == 90 and (boxes[fixed, 2] == 0.15).all()
    assert not still(boxes[boxes[:, 0] < 2000]).any()  # 40 s of video: nothing is there "all match long"


def test_ball_file(tmp_path):
    lines = ["frame,time,kind,conf,x1,y1,x2,y2"]
    for f in range(60):
        lines.append(f"{f},{f / FPS:.3f},person,0.9,100,100,150,260")
        if f % 3:
            lines.append(f"{f},{f / FPS:.3f},ball,0.4,{300 + 5 * f},{500},{314 + 5 * f},{514}")
    (tmp_path / "detections.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    done = follow_file(tmp_path / "detections.csv")
    rows = read(done["path"])
    assert done["path"].name == "ball.csv" and done["kept"] == len(rows) == 40 and abs(done["fps"] - FPS) < 1
    assert rows[0, 0] == 1 and rows[0, 3] == 305.0 and 0.6 < done["seen"] < 0.7


def camera():
    """A camera 2.5 m high at a corner of a 30 x 18 m pitch."""
    from nitomatch.sports.football.lens import CameraModel, look_at

    rotation, translation = look_at([31.0, 20.0, 2.5], [12.0, 6.0, 0.0])
    return CameraModel(1920, 1080, 0.75, 0.0, 0.0, rotation, translation)


def ball_box(model, place, share=1.0):
    """The box of a ball at `place` (x, y, height of its centre) as the camera sees it; `share` of its width
    only (half hidden), its bottom where it is."""
    place = np.array(place, float)
    centre = model.to_image(place[None])[0]
    side = np.cross(place - model.position(), [0.0, 0.0, 1.0])
    side = side / np.linalg.norm(side) * 0.11
    half = float(np.linalg.norm(model.to_image((place + side)[None])[0] - centre))
    return [centre[0] - share * half, centre[1] + half - 2 * share * half, centre[0] + share * half, centre[1] + half]


def test_a_ball_in_the_air_is_placed_by_its_width_not_where_its_box_meets_the_ground():
    """One camera: a ball 1.5 m up, placed where the bottom of its box meets the ground, is metres too far. As
    wide as a ball much nearer would be, it is in the air, at the distance its width tells."""
    from nitomatch.sports.football.ball import lift

    model = camera()
    rolling, flying, high = (ball_box(model, p) for p in ([15, 8, 0.11], [15, 8, 1.5], [20, 12, 4.0]))
    place, kind = lift(model, [rolling, flying, high], blur=0.0)
    assert list(kind) == [0, 1, 1]
    assert np.allclose(place[0, :2], [15, 8], atol=0.3)
    naive = model.to_ground(np.array([[(flying[0] + flying[2]) / 2, flying[3]]]))[0]
    assert np.linalg.norm(naive - [15, 8]) > 4.0  # where its box meets the ground
    assert np.linalg.norm(place[1, :2] - [15, 8]) < 1.0 and abs(place[1, 2] - 1.5) < 0.4
    assert np.linalg.norm(place[2, :2] - [20, 12]) < 1.0 and abs(place[2, 2] - 4.0) < 0.5  # above the horizon


def test_a_box_far_too_small_is_not_a_ball_unless_the_detector_is_sure():
    from nitomatch.sports.football.ball import lift

    model = camera()
    shoe = ball_box(model, [24, 12, 0.11], share=0.35)
    assert list(lift(model, [shoe, shoe], blur=0.0, conf=np.array([0.2, 0.7]))[1]) == [-1, 0]


def test_a_few_weak_boxes_far_away_are_not_the_ball_while_it_is_hidden():
    """The ball goes into the net and is not seen for 6 s; meanwhile a shoe 800 pixels away gets four weak boxes
    in a second. The path does not go there."""
    ball = [box(f, 1500 + 4 * f, 400) for f in range(30)]
    shoe = [box(60 + 15 * n, 700, 300, conf=c) for n, c in enumerate((0.13, 0.36, 0.12, 0.17))]
    back = [box(f, 1620, 420) for f in range(330, 360)]
    boxes = np.array(ball + shoe + back)
    kept = boxes[follow(boxes, FPS)]
    assert len(kept) == 60 and not (kept[:, 3] < 800).any()


def stand():
    """A camera 8.6 m up in a stand, 27 m behind the touchline of a full-size pitch, zoomed on the play (4K)."""
    from nitomatch.sports.football.lens import CameraModel, look_at

    rotation, translation = look_at([52.0, 95.0, 8.6], [48.0, 31.0, 0.0])
    return CameraModel(3840, 2160, 3.0, 0.0, 0.0, rotation, translation)


def spots(model, places, size, rng=None):
    """Boxes `size` pixels wide around where the camera sees these places (x, y, height), whatever their distance;
    with `rng`, each a pixel off at most."""
    centres = model.to_image(np.asarray(places, float))
    if rng is not None:
        centres = centres + rng.uniform(-1.0, 1.0, centres.shape)
    return np.c_[centres - size / 2, centres + size / 2]


def thrown(start, speed, times, step=0.0005):
    """Where a ball leaving `start` at `speed` (x, y, upwards) is at these times: it falls, and the air slows it
    down (worked out here in small steps, apart from the code under test)."""
    place, v, out, now = np.array(start, float), np.array(speed, float), [], 0.0
    for t in times:
        while now < t - 1e-9:
            dt = min(step, t - now)
            pull = np.array([0.0, 0.0, -9.81]) - 0.0133 * np.linalg.norm(v) * v
            place, v, now = place + v * dt + 0.5 * pull * dt * dt, v + pull * dt, now + dt
        out.append(place.copy())
    return np.array(out)


def landing(speed, height=0.11):
    """How long a ball leaving the ground at `speed` flies."""
    times = np.arange(0, 6.0, 0.01)
    return float(times[np.flatnonzero(thrown([0.0, 0.0, height], speed, times)[:, 2] >= height)[-1]])


def a_long_ball(fps=60.0):
    """A ball rolls for half a second, is lifted over 14 m (1.3 s, 2.1 m high at the top), then rolls again:
    its places and their times."""
    before = np.arange(0, 0.5, 1 / fps)
    rolls = np.c_[36.0 + 8.0 * before, np.full(len(before), 30.0), np.full(len(before), 0.11)]
    lasts = landing([12.0, 2.0, 6.5])
    during = np.arange(0, lasts, 1 / fps)
    flies = thrown([40.0, 30.0, 0.11], [12.0, 2.0, 6.5], during)
    after = np.arange(0, 0.5, 1 / fps)
    again = np.c_[flies[-1, 0] + 9.0 * after, flies[-1, 1] + 1.5 * after, np.full(len(after), 0.11)]
    times = np.r_[before, 0.5 + during, 0.5 + lasts + after]
    return np.r_[rolls, flies, again], times, np.arange(len(before), len(before) + len(during))


def test_a_flight_is_told_by_its_fall_whatever_the_width_of_its_boxes():
    """From a stand 65 m away the width of a box says little. The path says it all: between two touches a ball
    in the air has one path, and its fall, which is known, tells how far it is."""
    from nitomatch.sports.football.ball import fly, lift

    model = stand()
    places, times, flight = a_long_ball()
    boxes = spots(model, places, 24.0, np.random.default_rng(0))
    by_width = lift(model, boxes, blur=0.0, times=times)
    place, kind = fly(model, boxes, times, *by_width)
    top = flight[len(flight) // 2]
    assert np.linalg.norm(by_width[0][top, :2] - places[top, :2]) > 5.0  # the width alone: metres off
    assert np.abs(place[flight, :2] - places[flight, :2]).max() < 0.5
    assert np.abs(place[flight, 2] - places[flight, 2]).max() < 0.3
    assert (kind[flight][places[flight, 2] > 0.6] == 1).all()
    rolling = np.r_[: flight[0] - 4, flight[-1] + 5 : len(times)]  # but for the frames around the two touches
    assert np.array_equal(place[rolling], by_width[0][rolling]) and np.array_equal(kind[rolling], by_width[1][rolling])


def test_a_flight_goes_on_through_the_frames_where_the_ball_is_not_seen():
    """The detector misses the ball on two frames out of five, and for a third of a second in mid-air: the same
    fall explains what is seen before and after, it is one flight."""
    from nitomatch.sports.football.ball import paths

    model = stand()
    places, times, flight = a_long_ball()
    rng = np.random.default_rng(1)
    kept = rng.random(len(times)) < 0.6
    kept[flight[30:50]] = False
    boxes = spots(model, places[kept], 24.0, rng)
    found = paths(model, boxes, times[kept])
    assert len(found) == 1
    rows, points, (left, down) = found[0]
    assert abs(left - 0.5) < 0.1 and abs(down - (0.5 + landing([12.0, 2.0, 6.5]))) < 0.1
    assert len(rows) > 0.8 * kept[flight].sum()
    assert np.abs(points - places[kept][rows]).max() < 0.5


def test_a_ball_that_rolls_or_lies_still_is_not_a_flight():
    from nitomatch.sports.football.ball import paths

    model = stand()
    times = np.arange(0, 2.0, 1 / 60)
    gone = 14.0 * times - 0.5 * 3.0 * times**2  # slowing down by 3 m/s², across the camera's view
    rolls = np.c_[35.0 + 0.8 * gone, 25.0 + 0.6 * gone, np.full(len(times), 0.11)]
    still = np.tile([50.0, 30.0, 0.11], (len(times), 1))
    for places in (rolls, still):
        assert paths(model, spots(model, places, 24.0, np.random.default_rng(2)), times) == []


def test_a_chip_on_a_small_pitch_is_placed_by_its_fall_too():
    """A camera 2.5 m high at the corner of a five-a-side pitch, 30 frames a second: a ball chipped over 7 m."""
    from nitomatch.sports.football.ball import fly, lift

    model = camera()
    times = np.arange(0, landing([6.0, 3.0, 5.0]), 1 / 30)
    places = thrown([10.0, 6.0, 0.11], [6.0, 3.0, 5.0], times)
    boxes = np.array([ball_box(model, p) for p in places])
    place, kind = fly(model, boxes, times, *lift(model, boxes, blur=0.0, times=times))
    assert np.abs(place - places).max() < 0.3 and (kind[places[:, 2] > 0.6] == 1).all()


def test_the_air_slows_a_long_ball_down_and_the_flight_knows_it():
    """A ball struck at 26 m/s loses a metre in half a second to the air, as much as to its fall. A flight that
    only falls would explain what the camera sees by a ball going away from it: metres off."""
    from nitomatch.sports.football.ball import _Seen, fly, lift

    model = stand()
    times = np.arange(0, 1.6, 1 / 60)
    places = thrown([28.0, 26.0, 0.11], [24.0, 3.0, 9.0], times)
    boxes = spots(model, places, 24.0, np.random.default_rng(3))
    place, kind = fly(model, boxes, times, *lift(model, boxes, blur=0.0, times=times))
    assert np.abs(place - places).max() < 0.6 and (kind[places[:, 2] > 0.6] == 1).all()
    only_falls = _Seen(model, boxes, times).flight(np.arange(len(times)), air=False)[1]
    assert np.abs(only_falls[:, :2] - places[:, :2]).max() > 3.0


def test_what_is_seen_off_a_flight_while_its_ball_is_in_the_air_is_not_put_on_the_ground():
    """A long ball is headed on 2 m up: the flight after the header is found, the half-second before it is too
    short to be one. Those sightings are in the air too, since the ball of the flight had not left the ground:
    the camera cannot say where (SOMEWHERE), which is better than 15 m away where their boxes meet the ground."""
    from nitomatch.sports.football.ball import SOMEWHERE, fly, lift

    model = stand()
    before = np.arange(0, 0.4, 1 / 60)
    comes = thrown([40.0, 30.0, 3.5], [-9.0, 1.0, -1.5], before)
    after = np.arange(0, 0.9, 1 / 60)
    goes = thrown(comes[-1], [10.0, 3.0, 4.0], after)
    places, times = np.r_[comes, goes[1:]], np.r_[before, before[-1] + after[1:]]
    boxes = spots(model, places, 24.0, np.random.default_rng(4))
    place, kind = fly(model, boxes, times, *lift(model, boxes, blur=0.0, times=times))
    headed = len(before)
    assert (kind[: headed - 3] == SOMEWHERE).all()
    assert (kind[headed + 3 :] == 1).all() and np.abs(place[headed + 3 :] - places[headed + 3 :]).max() < 0.6


def test_a_ball_whose_place_on_the_ground_goes_faster_than_a_ball_can_is_not_on_the_ground():
    """A ball flicked up for 0.4 s, 3 m high: too short to be placed by its fall, and wide as a ball lying there
    for all its boxes say. From the stand its box meets the ground up to 30 m behind it, and that place sweeps the
    ground at 80 m/s: no ball rolls like that, so the camera cannot say where it is. A hard pass along the ground
    (25 m/s) stays where its boxes meet it."""
    from nitomatch.sports.football.ball import SOMEWHERE, _Seen, fly

    model = stand()
    times = np.arange(0, 0.4, 1 / 60)
    flicked = thrown([30.0, 40.0, 0.5], [10.0, -8.0, 9.0], times)
    passed = np.c_[30.0 + 25.0 * times, np.full(len(times), 40.0), np.full(len(times), 0.11)]
    for places, told in ((flicked, SOMEWHERE), (passed, 0)):
        boxes = spots(model, places, 24.0, np.random.default_rng(5))
        lying = np.c_[_Seen(model, boxes, times).lying[:, :2], np.zeros(len(times))]  # what `lift` says of them
        place, kind = fly(model, boxes, times, lying, np.zeros(len(times), int))
        assert (kind == told).all()
    assert np.abs(place[:, :2] - passed[:, :2]).max() < 1.0


def test_the_flights_of_a_match_tell_how_far_off_its_falls_are():
    """The pitch is believed 15 % bigger than it is (its size was a guess): in the calibration's metres a ball
    falls 15 % faster than the fall the flights are looked for with, which alone would put them 15 % nearer the
    camera (8 m) and a metre up where they bounce. Six balls kicked from the ground come back to it: they are
    put there, and they tell how far off the falls are. A seventh is headed on, 2 m up, to a chest: it is put as
    many times further as the others, not on the ground."""
    from nitomatch.sports.football.ball import fly, lift
    from nitomatch.sports.football.lens import CameraModel

    model = stand()
    believed = CameraModel(3840, 2160, 3.0, 0.0, 0.0, model.rotation, 1.15 * np.asarray(model.translation))
    places, times, at = [], [], 0.0
    for n in range(6):
        speed = [12.0 + n, 2.0 - n, 6.0 + 0.5 * n]
        during = np.arange(0, landing(speed), 1 / 60)
        places.append(thrown([30.0 + 3 * n, 30.0 + 2 * n, 0.11], speed, during))
        times.append(at + during)
        at += during[-1] + 1.0
    during = np.arange(0, 0.8, 1 / 60)
    places.append(thrown([40.0, 30.0, 2.0], [10.0, 3.0, 3.5], during))  # ends 1.6 m up
    times.append(at + during)
    places, times = np.concatenate(places), np.concatenate(times)
    boxes = spots(model, places, 24.0, np.random.default_rng(6))
    place, kind = fly(believed, boxes, times, *lift(believed, boxes, blur=0.0, times=times))
    assert (kind[places[:, 2] > 0.6] == 1).all()
    assert np.abs(place - 1.15 * places).max() < 1.2  # where the ball is, in the metres of that calibration
    assert np.abs(place[-len(during) :, 2] - 1.15 * places[-len(during) :, 2]).max() < 0.4
