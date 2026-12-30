"""A camera that moves a little: the movement measured on the floor of the court, and taken off."""

import shutil

import cv2
import numpy as np
import pytest

from nitobad import steady
from nitobad.court import COURT_LENGTH, COURT_WIDTH, Court

W, H = 960, 540
CORNERS = [[150.0, 500.0], [830.0, 480.0], [620.0, 130.0], [330.0, 134.0]]


def hall() -> np.ndarray:
    """A court and the lines of other sports, on a floor that is not quite plain."""
    rng = np.random.default_rng(3)
    grain = cv2.GaussianBlur(rng.normal(0, 60, (H, W)).astype(np.float32), (0, 0), 3)
    img = np.clip(np.dstack([150 + grain, 110 + grain, 60 + grain]), 0, 255).astype(np.uint8)
    court = Court(np.array(CORNERS))

    def line(a, b, colour):
        p = np.round(court.to_image(np.array([a, b], float))).astype(int)
        cv2.line(img, tuple(map(int, p[0])), tuple(map(int, p[1])), colour, 2, cv2.LINE_AA)

    for x in (0, 0.46, COURT_WIDTH / 2, COURT_WIDTH - 0.46, COURT_WIDTH):
        line((x, 0), (x, COURT_LENGTH), (250, 250, 250))
    for y in (0, 0.76, 4.7, 8.7, COURT_LENGTH - 0.76, COURT_LENGTH):
        line((0, y), (COURT_WIDTH, y), (250, 250, 250))
    line((-1.0, 2.0), (7.0, 6.0), (30, 220, 240))
    line((-1.0, 11.0), (7.0, 7.5), (40, 40, 220))
    return img


def camera(dx: float, dy: float, angle: float = 0.0, zoom: float = 1.0) -> np.ndarray:
    """Pixels of the still view -> pixels of a frame of the camera moved."""
    m = np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), angle, zoom), [0, 0, 1]])
    m[:2, 2] += (dx, dy)
    return m


def moved(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(img, m, (W, H), borderMode=cv2.BORDER_REPLICATE)


def court_error(found: np.ndarray, m: np.ndarray) -> float:
    """Pixels between where the court is on the frame and where `found` (frame -> still view) says."""
    pts = np.array(CORNERS)
    return float(np.linalg.norm(Court._apply(found @ m, pts) - pts, axis=1).max())


def write(path, frames) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (W, H))
    if not out.isOpened():
        pytest.skip("this OpenCV cannot write the test video")
    for frame in frames:
        out.write(frame)
    out.release()


def test_a_frame_is_placed_on_the_floor_of_the_court():
    img = hall()
    floor = steady.Floor(img, CORNERS)
    assert len(floor.marks) > 100
    m = camera(9, -5, angle=0.6, zoom=1.01)
    frame = moved(img, m)
    frame[200:420, 420:520] = (40, 30, 160)  # a player in front of the marks
    got = floor.place(frame, np.eye(3))
    assert got is not None and court_error(got[0], m) < 0.6


def test_a_camera_pushed_far_is_found_again():
    img = hall()
    floor = steady.Floor(img, CORNERS)
    m = camera(70, 28, angle=-3)
    got = floor.find(moved(img, m), [np.eye(3)])
    assert got is not None and court_error(got[0], m) < 0.8


def test_another_picture_is_not_placed():
    floor = steady.Floor(hall(), CORNERS)
    other = cv2.GaussianBlur(np.random.default_rng(8).integers(0, 255, (H, W, 3), np.uint8), (0, 0), 4)
    assert floor.place(other, np.eye(3)) is None and floor.find(other, [np.eye(3)]) is None


def test_a_reduced_picture_and_a_wider_view_keep_their_own_scale():
    """The frames are matched reduced, and the still view may be wider than they are."""
    img = cv2.resize(hall(), (1920, 1080), interpolation=cv2.INTER_CUBIC)
    corners = np.array(CORNERS) * 2
    wide = cv2.copyMakeBorder(img, 60, 60, 100, 100, cv2.BORDER_REPLICATE)
    floor = steady.Floor(wide, corners + [100, 60])
    got = floor.place(img, np.array([[1, 0, 103.0], [0, 1, 58.0], [0, 0, 1]]))
    assert got is not None
    assert np.abs(Court._apply(got[0], corners) - (corners + [100, 60])).max() < 1.5  # out of 1920


def test_the_movement_is_smoothed_and_its_gaps_bridged():
    n, box = 60, np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    true = [camera(0.4 * f, 0) for f in range(n)]
    warps = np.array([np.linalg.inv(m) for m in true])
    warps[20] = np.linalg.inv(camera(60, 0))  # one frame misplaced
    warps[30:36] = np.nan  # somebody walks in front of the lens
    out, jumps = steady.smooth_warps(warps, box, 25.0)
    assert np.isfinite(out).all() and jumps == []
    assert max(court_error(h, m) for h, m in zip(out, true)) < 1.0
    warps[10:50] = np.nan  # longer than that is not guessed
    out, _ = steady.smooth_warps(warps, box, 25.0)
    assert np.isnan(out[12:48]).all() and np.isfinite(out[:10]).all()


def test_a_jump_of_the_view_is_not_smoothed_away():
    """Two shots put end to end, the camera moved in between: every frame keeps its own view."""
    box = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    true = [camera(0.3 * f + (35 if f >= 30 else 0), -20 if f >= 30 else 0) for f in range(60)]
    out, jumps = steady.smooth_warps(np.array([np.linalg.inv(m) for m in true]), box, 30.0)
    assert max(court_error(h, m) for h, m in zip(out, true)) < 0.3
    assert jumps == [30]


def test_a_still_camera_is_left_alone(tmp_path):
    img = hall()
    write(tmp_path / "v.mp4", [img] * 60)
    got = steady.steady_video(tmp_path / "v.mp4", tmp_path, img, CORNERS, 0.0)
    assert got is None and not (tmp_path / "steady.mp4").exists()
    assert steady.kept(tmp_path, CORNERS, 0.0, None) == (True, None)  # not measured again
    assert steady.kept(tmp_path, CORNERS, 1.0, None) == (False, None)  # another reference frame: measured again


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_moving_camera_gives_a_still_video(tmp_path):
    img = hall()
    path = [camera(14 * np.sin(f / 9), 6 * np.sin(f / 13), angle=0.5 * np.sin(f / 11)) for f in range(75)]
    frames = [moved(img, m) for m in path]
    write(tmp_path / "v.mp4", frames)
    corners = Court._apply(path[0], np.array(CORNERS)).tolist()  # as clicked on the first frame
    got = steady.steady_video(tmp_path / "v.mp4", tmp_path, frames[0], corners, 0.0)
    assert got is not None and got.path.exists()
    view = np.array(got.view.corners(corners))
    # the court is where the view says it is, on every frame of the video written
    floor = steady.Floor(steady.clean_picture(_all_of(got), _plain(got)), view)
    cap, seen = cv2.VideoCapture(str(got.path)), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (got.view.height, got.view.width, 3)
        found = floor.place(frame, np.eye(3))
        assert found is not None
        assert np.linalg.norm(Court._apply(found[0], view) - view, axis=1).max() < 1.5
        seen += 1
    cap.release()
    assert seen >= 74
    known, again = steady.kept(tmp_path, corners, 0.0, None)
    assert known and again.token == got.token and np.allclose(again.view.to_view, got.view.to_view)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_still_video_that_is_gone_is_made_again_the_same(tmp_path):
    """An analysis brought from another computer comes without its still video; a correction, which
    does not look for movements, must not fall back on the video as it was filmed."""
    pytest.importorskip("torch")  # the pipeline loads the shuttle model's code
    from nitobad.pipeline import JobSettings, _still_view

    img = hall()
    frames = [moved(img, camera(14 * np.sin(f / 9), 6 * np.sin(f / 13))) for f in range(75)]
    write(tmp_path / "v.mp4", frames)
    job = JobSettings.from_dict({"corners": CORNERS, "init_time": 0.0})

    def look(measure):
        return _still_view(tmp_path / "v.mp4", tmp_path, job, lambda stage, frac: None, measure)

    first = look(True)[2]
    assert first is not None and not steady.lost(tmp_path)
    first.path.unlink()
    assert steady.lost(tmp_path)
    video, moved_job, again, made = look(False)
    assert made and video == again.path and video.exists()
    assert again.token == first.token and np.allclose(again.view.to_view, first.view.to_view)
    assert np.allclose(moved_job.corners, first.view.corners(CORNERS))
    # an analysis made before the movements were looked for keeps the video it was made on
    video.unlink()
    (tmp_path / "steady.json").unlink()
    assert look(False)[2] is None


def _all_of(got) -> steady.Probe:
    """The frames of the video written, as they are."""
    cap, frames = cv2.VideoCapture(str(got.path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return steady.Probe(np.arange(len(frames)), [np.eye(3)] * len(frames), frames, True)


def _plain(got) -> steady.View:
    return steady.View(np.eye(3), got.view.width, got.view.height, (0, 0))


def test_boxes_chosen_at_setup_follow_the_view():
    view = steady.View(np.array([[1, 0, 40.0], [0, 1, 20.0], [0, 0, 1]]), W + 80, H + 40, (40, 20))
    assert view.boxes([[10, 20, 30, 60]]) == [[50.0, 40.0, 70.0, 80.0]]
    assert view.corners([[0, 0]]) == [[40.0, 20.0]]
