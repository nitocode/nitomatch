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
    assert len(np.unique(kept[:, 0])) == len(kept)   # one box a frame at most


def test_unseen_for_long_the_path_starts_again_but_not_for_a_lone_weak_box():
    rows = [box(f, 100 + 4 * f, 300) for f in range(41)]               # seen for 0.8 s...
    rows.append(box(120, 700, 90, conf=0.15))                           # ...a lone weak box far away...
    rows += [box(f, 1200 - 3 * (f - 200), 500) for f in range(200, 261)]   # ...and the ball again 3 s later, elsewhere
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
    assert not still(boxes[boxes[:, 0] < 2000]).any()   # 40 s of video: nothing is there "all match long"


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
    assert np.linalg.norm(naive - [15, 8]) > 4.0                               # where its box meets the ground
    assert np.linalg.norm(place[1, :2] - [15, 8]) < 1.0 and abs(place[1, 2] - 1.5) < 0.4
    assert np.linalg.norm(place[2, :2] - [20, 12]) < 1.0 and abs(place[2, 2] - 4.0) < 0.5   # above the horizon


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
