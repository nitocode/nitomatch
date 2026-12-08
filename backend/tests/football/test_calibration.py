"""Calibration on synthetic cameras: a known camera films a known pitch, the fit must find it again."""

import numpy as np
import pytest

from nitomatch.sports.football.calibrate import Clicks, PitchSize, fit_clicks, overlay, report, top_view
from nitomatch.sports.football.lens import CameraModel, KnownPoint, LinePoints, distort, fit, look_at, undistort
from nitomatch.sports.football.pitch import Calibration, parse_line

SIZE = PitchSize(30.0, 20.0, 3.0)
W, H = 1280, 720


def venue_camera() -> CameraModel:
    """High corner camera with a strong fisheye, like the venue test clips."""
    rotation, translation = look_at([-2.0, -3.0, 5.0], [16.0, 11.0, 0.0])
    return CameraModel(W, H, 0.62, -0.30, 0.02, rotation, translation)


def in_image(pixels):
    return (
        np.isfinite(pixels).all(axis=1)
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < W)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < H)
    )


def film(camera: CameraModel, noise: float = 0.7, names=None, lines=True, seed: int = 1) -> Clicks:
    """What a careful user would click on this camera: visible marks, and points along visible lines."""
    rng = np.random.default_rng(seed)
    clicks = Clicks("cam1", W, H)
    for name, where in SIZE.landmarks().items():
        pixel = camera.to_image([where])[0]
        if (names is None or name in names) and in_image(pixel[None])[0]:
            clicks.points.append(KnownPoint(name, where, tuple(pixel + rng.normal(0, noise, 2))))
    if lines:
        for name, (axis, value) in SIZE.lines().items():
            along = np.linspace(0, SIZE.width_m if axis == "x" else SIZE.length_m, 10)
            ground = np.c_[np.full(10, value), along] if axis == "x" else np.c_[along, np.full(10, value)]
            pixels = camera.to_image(ground)
            pixels = pixels[in_image(pixels)]
            clicks.line(name, axis, value).pixels.extend(tuple(p + rng.normal(0, noise, 2)) for p in pixels)
    return clicks


def ground_error(model: CameraModel, truth: CameraModel) -> np.ndarray:
    """Metres between where the fit and the truth put each visible point of a 1 m grid on the pitch."""
    grid = np.array([(x, y) for x in np.arange(0, 30.1, 1.0) for y in np.arange(0, 20.1, 1.0)])
    pixels = truth.to_image(grid)
    seen = in_image(pixels)
    return np.linalg.norm(model.to_ground(pixels[seen]) - grid[seen], axis=1)


def test_pixels_to_ground_and_back():
    camera = venue_camera()
    ground = np.array([[3.0, 4.0], [15.0, 10.0], [28.0, 19.0], [10.0, 0.0]])
    assert np.allclose(camera.to_ground(camera.to_image(ground)), ground, atol=1e-6)


def test_lens_distortion_round_trip():
    q = np.array([[0.1, 0.2], [-0.5, 0.3], [0.7, -0.6]])
    back, _ = undistort(distort(q, -0.3, 0.02), -0.3, 0.02)
    assert np.allclose(back, q, atol=1e-9)


def test_sky_has_no_ground_position():
    camera = venue_camera()
    horizon_up = camera.to_ground([[W / 2, 0.0]])  # top of the image of a camera looking down at 15 deg or so
    assert np.isnan(horizon_up).all() or np.linalg.norm(horizon_up) > 30


def test_fit_finds_a_fisheye_camera_again():
    truth = venue_camera()
    result = fit_clicks(film(truth))
    errors = ground_error(result.model, truth)
    assert result.rms_px < 2
    assert errors.mean() < 0.05 and errors.max() < 0.3  # cm-level on the whole visible pitch
    assert np.allclose(result.model.position(), truth.position(), atol=0.15)
    assert abs(result.model.field_of_view() - truth.field_of_view()) < 2


def test_without_lens_correction_metres_are_wrong():
    truth = venue_camera()
    straight = fit_clicks(film(truth), terms=0)
    corrected = fit_clicks(film(truth))
    assert ground_error(straight.model, truth).max() > 4 * ground_error(corrected.model, truth).max()


def test_four_marks_are_enough_for_a_linear_lens():
    rotation, translation = look_at([15.0, -6.0, 4.0], [15.0, 10.0, 0.0])
    truth = CameraModel(W, H, 0.9, 0.0, 0.0, rotation, translation)
    clicks = film(truth, noise=0.3, lines=False)
    assert len(clicks.points) >= 4
    result = fit_clicks(clicks)
    assert ground_error(result.model, truth).max() < 0.3


def test_lines_without_corners():
    """Near corners out of the picture (test clips): a few marks plus line points still fix the camera."""
    truth = venue_camera()
    clicks = film(
        truth, names={"top-right corner", "bottom-left corner", "left goal, top post", "left goal, bottom post"}
    )
    assert len(clicks.points) == 4
    errors = ground_error(fit_clicks(clicks).model, truth)
    assert errors.mean() < 0.1 and errors.max() < 0.5


def test_low_corner_camera_with_marks_almost_in_a_row():
    """Like the venue clips: camera 3.5 m high in a corner, only the far goal (corner + posts) and one more
    corner as marks; the lines do the rest."""
    rotation, translation = look_at([30.2, 20.5, 3.5], [10.0, 6.0, 0.0])
    truth = CameraModel(W, H, 0.6, -0.35, -0.2, rotation, translation)
    clicks = film(
        truth, names={"bottom-left corner", "left goal, bottom post", "left goal, top post", "top-right corner"}
    )
    assert len(clicks.points) == 4
    result = fit_clicks(clicks)
    errors = ground_error(result.model, truth)
    assert result.rms_px < 2 and np.median(errors) < 0.1
    assert abs(abs(result.model.position()[2]) - 3.5) < 0.2


def test_unknown_straight_line_is_located():
    truth = venue_camera()
    clicks = film(truth)
    ground = np.c_[np.full(10, 7.0), np.linspace(0, 20, 10)]  # a turf stripe at x = 7 m, position not given
    pixels = truth.to_image(ground)
    clicks.lines.append(LinePoints("stripe", "x", None, [tuple(p) for p in pixels[in_image(pixels)]]))
    result = fit_clicks(clicks)
    assert abs(result.line_values["stripe"] - 7.0) < 0.1


def test_wrong_click_is_pointed_out():
    clicks = film(venue_camera())
    bad = clicks.points[2]
    clicks.points[2] = KnownPoint(bad.name, bad.pitch, (bad.pixel[0] + 40, bad.pixel[1] - 25))
    text = "\n".join(report(fit_clicks(clicks)))
    flagged = [line for line in text.splitlines() if "wrong click" in line]
    assert len(flagged) == 1 and bad.name in flagged[0]


def test_height_check_against_the_match_file():
    result = fit_clicks(film(venue_camera()))
    assert not any("match file says" in line for line in report(result, expected_height=5.0))
    assert any("match file says" in line for line in report(result, expected_height=2.0))


@pytest.mark.parametrize(
    "names, message",
    [
        ({"top-right corner", "bottom-right corner", "centre spot"}, "at least 4"),
        ({"top-right corner", "halfway line, top end"}, "at least 4"),
    ],
)
def test_too_few_marks(names, message):
    with pytest.raises(ValueError, match=message):
        fit_clicks(film(venue_camera(), names=names, lines=False))


def test_marks_on_one_line_are_refused():
    points = [KnownPoint(f"p{i}", (x, 0.0), (100.0 + 50 * i, 300.0)) for i, x in enumerate([0, 5, 10, 15])]
    with pytest.raises(ValueError, match="one line"):
        fit(points, [], W, H)


def test_clicks_file_round_trip(tmp_path):
    clicks = film(venue_camera())
    clicks.lines.append(LinePoints("stripe", "x", None, [(10.0, 20.0), (30.0, 40.0)]))
    path = tmp_path / "cam1.points.yaml"
    clicks.save(path)
    again = Clicks.load(path, SIZE)
    assert (again.width, again.height, again.camera) == (W, H, "cam1")
    assert [p.name for p in again.points] == [p.name for p in clicks.points]
    assert np.allclose([p.pixel for p in again.points], [p.pixel for p in clicks.points], atol=0.06)
    stripe = next(ln for ln in again.lines if ln.name == "stripe")
    assert stripe.value is None and stripe.pixels == [(10.0, 20.0), (30.0, 40.0)]


def test_marks_follow_the_pitch_size(tmp_path):
    """Measured the pitch after clicking? Fix match.yaml: the marks move, the clicks stay."""
    path = tmp_path / "cam1.points.yaml"
    film(venue_camera()).save(path)
    bigger = Clicks.load(path, PitchSize(32.0, 21.0, 3.0))
    corner = next(p for p in bigger.points if p.name == "bottom-right corner")
    touchline = next(ln for ln in bigger.lines if ln.name == "bottom touchline")
    assert corner.pitch == (32.0, 21.0) and touchline.value == 21.0


def test_line_syntax():
    assert parse_line("y=20") == ("y", 20.0)
    assert parse_line("x = ?") == ("x", None)
    with pytest.raises(ValueError):
        parse_line("z=3")


def test_calibration_file_round_trip(tmp_path):
    calibration = Calibration("cam1", 30.0, 20.0, venue_camera(), 1.2, "cam1.points.yaml")
    calibration.save(tmp_path / "cam1.json")
    again = Calibration.load(tmp_path / "cam1.json")
    pixels = np.array([[640.0, 500.0], [300.0, 650.0]])
    assert np.allclose(again.to_pitch(pixels), calibration.to_pitch(pixels))


def test_old_calibration_file_is_refused(tmp_path):
    old = tmp_path / "old.json"
    old.write_text('{"camera": "c", "length_m": 30, "width_m": 20, "image_points": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="calibrate"):
        Calibration.load(old)


def test_click_window_pairs_video_and_map(tmp_path):
    """The window logic without a screen: video click, then map click near a mark or a line; undo."""
    import cv2
    from nitomatch.sports.football.calibrate import _Window

    path = tmp_path / "cam1.points.yaml"
    window = _Window(np.zeros((H, W, 3), np.uint8), Clicks("cam1", W, H), SIZE, path)
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, 300, 200)
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, *window.to_map(SIZE.landmarks()["centre spot"]))
    assert [p.name for p in window.clicks.points] == ["centre spot"] and path.exists()
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, 100, 400)
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, *window.to_map((7.0, 20.2)))  # near the bottom touchline
    window.on_mouse(cv2.EVENT_RBUTTONDOWN, 140, 380)  # one more on the same line
    line = window.clicks.lines[0]
    assert (line.name, len(line.pixels)) == ("bottom touchline", 2)
    window.undo()
    window.undo()
    window.undo()
    assert window.clicks.count() == 0
    assert window.render().shape[1] == window.view_w + window.map_w


def test_the_click_window_fits_the_screen(tmp_path):
    """An OpenCV window cannot scroll: on a small laptop screen the video and the map both stay inside it, and a
    click still lands on the right pixel of the video."""
    import cv2
    from nitomatch.sports.football.calibrate import FRAME_PX, _Window

    frame = np.zeros((1080, 1920, 3), np.uint8)
    window = _Window(frame, Clicks("cam1", 1920, 1080), SIZE, tmp_path / "p.yaml", screen=(1280, 680))
    image = window.render()
    assert image.shape[1] + FRAME_PX[0] <= 1280 and image.shape[0] + FRAME_PX[1] <= 680
    corner = window.to_map((SIZE.length_m, SIZE.width_m))  # the far corner of the map is on the window
    assert corner[0] < image.shape[1] and corner[1] < image.shape[0]
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, window.view_w - 1, 10)  # the right edge of the video
    assert window.pending[0] == pytest.approx(1919, abs=2 / window.zoom)
    window.set_zoom(window.zoom * 1.25)  # "+": bigger, the map unchanged
    assert window.render().shape[1] == window.view_w + window.map_w


def test_check_images():
    calibration = Calibration("cam1", 30.0, 20.0, venue_camera())
    frame = np.full((H, W, 3), 60, np.uint8)
    drawn = overlay(frame, calibration, SIZE, film(venue_camera()))
    assert drawn.shape == frame.shape and (drawn != frame).any()
    above = top_view(frame, calibration, SIZE, px_per_m=10, margin=2)
    assert above.shape[:2] == (240, 340)


# ------------------------------------------------------------------------------- pitch size not given


def players(camera: CameraModel, count: int = 80, seed: int = 2) -> list:
    """Detection-like boxes around people of ~1.75 m standing on the pitch."""
    rng = np.random.default_rng(seed)
    boxes = []
    for _ in range(count):
        x, y, tall = rng.uniform(2, 28), rng.uniform(2, 18), rng.normal(1.75, 0.06)
        (fx, fy), (hx, hy) = camera.to_image([(x, y, 0.0), (x, y, tall)])
        half = 0.18 * (fy - hy)
        boxes.append([min(fx, hx) - half, hy, max(fx, hx) + half, fy])
    return boxes


def test_pitch_shape_is_found_from_one_known_length():
    truth = venue_camera()
    result = fit_clicks(film(truth), PitchSize(30.0, None, None))
    length, width, goal = result.size
    assert result.scale_known and set(result.estimated) == {"width_m", "goal_width_m"}
    assert abs(width - 20) < 0.4 and abs(goal - 3) < 0.3


def test_whole_pitch_measured_with_the_players():
    from nitomatch.sports.football.calibrate import pitch_scale

    truth = venue_camera()
    result = fit_clicks(film(truth), PitchSize())
    assert not result.scale_known
    factor, source, count = pitch_scale(result, None, None, players(truth))
    length, width, goal = result.scaled(factor).size
    assert source == "the players" and count > 30
    assert abs(length / 30 - 1) < 0.04 and abs(width / 20 - 1) < 0.04


def test_whole_pitch_measured_with_the_camera_height():
    from nitomatch.sports.football.calibrate import pitch_scale

    truth = venue_camera()
    result = fit_clicks(film(truth), PitchSize())
    factor, source, _ = pitch_scale(result, None, 5.0, [])
    scaled = result.scaled(factor)
    assert source == "the camera height" and abs(scaled.size[0] - 30) < 0.5
    assert np.allclose(scaled.model.position(), truth.position(), atol=0.3)


def test_nothing_to_measure_with_keeps_a_typical_size():
    from nitomatch.sports.football.calibrate import pitch_scale

    result = fit_clicks(film(venue_camera()), PitchSize())
    factor, source, _ = pitch_scale(result, None, None, [])
    assert factor == 1.0 and source.startswith("nothing")


def test_cameras_of_a_match_share_one_pitch(tmp_path):
    from nitomatch.sports.football.calibrate import refit_others, shared_size

    rotation, translation = look_at([32.0, 23.0, 5.0], [14.0, 9.0, 0.0])
    cameras = {"cam1": venue_camera(), "cam2": CameraModel(W, H, 0.62, -0.30, 0.02, rotation, translation)}
    estimates = {}
    for seed, (name, truth) in enumerate(cameras.items()):
        clicks = film(truth, noise=1.5, seed=seed)
        clicks.camera = name
        clicks.save(tmp_path / f"{name}.points.yaml")
        result = fit_clicks(clicks, PitchSize(30.0, None, None))
        estimates[name] = {"length_m": 30.0, "width_m": result.size[1], "goal_width_m": result.size[2]}
        Calibration(
            name,
            30.0,
            result.size[1],
            result.model,
            result.rms_px,
            f"{name}.points.yaml",
            result.size[2],
            estimates[name],
        ).save(tmp_path / f"{name}.json")
    shared = shared_size(tmp_path, "cam2", estimates["cam2"])
    assert shared[1] == pytest.approx((estimates["cam1"]["width_m"] + estimates["cam2"]["width_m"]) / 2)
    assert refit_others(tmp_path, "cam2", shared) == ["cam1"]  # cam2 is the one being calibrated
    assert refit_others(tmp_path, "cam2", shared) == []  # already on the shared size
    cam1 = Calibration.load(tmp_path / "cam1.json")
    assert cam1.width_m == pytest.approx(shared[1]) and cam1.estimate == estimates["cam1"]


# ------------------------------------------------------------------------------- corners out of the frame

NEAR_CORNERS = ("top-left corner", "top-right corner")


def side_camera(focal: float = 0.62, k1: float = -0.30, k2: float = 0.02) -> CameraModel:
    """On the side, close to the pitch: the two near corners are out of the frame (left of it and right of it)."""
    rotation, translation = look_at([15.0, -4.0, 4.0], [15.0, 9.0, 0.0])
    return CameraModel(W, H, focal, k1, k2, rotation, translation)


def sent_with_corners_out_of_frame(truth: CameraModel) -> tuple[dict, dict]:
    """What the page sends: the marks and line points seen in the picture, plus the two near corners placed by
    eye in the margin around it (exactly where they are, to 0.1 px)."""
    seen = film(truth)
    marks = SIZE.landmarks()
    out = {n: tuple(round(float(v), 1) for v in truth.to_image([marks[n]])[0]) for n in NEAR_CORNERS}
    sent = {
        "at_s": 5,
        "points": [{"name": p.name, "px": list(p.pixel)} for p in seen.points]
        + [{"name": n, "px": list(px)} for n, px in out.items()],
        "lines": [{"name": ln.name, "px": [list(px) for px in ln.pixels]} for ln in seen.lines],
    }
    return sent, out


def test_corners_out_of_the_frame_are_kept_and_used(tmp_path):
    """A corner the camera does not see is placed outside the picture: its pixel (negative, or beyond the width)
    goes unchanged through the page's clicks, the points file and the fit, and the saved calibration maps it
    back onto the corner."""
    from nitomatch.sports.football.calibrate import clicks_from
    from nitomatch.sports.football.lens import fold_radius

    truth = side_camera()
    sent, out = sent_with_corners_out_of_frame(truth)
    assert out["top-left corner"][0] < 0 and out["top-right corner"][0] > W
    path = tmp_path / "cam1.points.yaml"
    clicks_from(sent, "cam1", W, H, None, SIZE).save(path)
    clicks = Clicks.load(path, SIZE)
    kept = {p.name: p.pixel for p in clicks.points}
    for name, px in out.items():
        assert kept[name] == pytest.approx(px, abs=0.051)
    result = fit_clicks(clicks, SIZE)
    errors = {n: px for n, px, _ in result.point_errors}
    assert result.rms_px < 2 and max(errors[n] for n in NEAR_CORNERS) < 2
    assert np.allclose(result.model.position(), truth.position(), atol=0.15)
    farthest = np.linalg.norm((np.array(list(kept.values())) - [W / 2, H / 2]) / np.hypot(W, H) * 2, axis=1).max()
    assert farthest > 1 and fold_radius(result.model.k1, result.model.k2) > farthest  # the lens holds out there
    Calibration("cam1", 30.0, 20.0, result.model, result.rms_px, path.name).save(tmp_path / "cam1.json")
    saved = Calibration.load(tmp_path / "cam1.json")
    for name, px in out.items():
        corner = SIZE.landmarks()[name]
        assert np.linalg.norm(saved.to_pitch([px])[0] - corner) < 0.1
        assert np.linalg.norm(saved.to_image([corner])[0] - px) < 2


def test_four_corners_two_out_of_frame_make_the_homography():
    """With a straight lens, ground -> picture is a plain homography: the four corners fix it, seen or not."""
    truth = side_camera(focal=0.75, k1=0.0, k2=0.0)
    marks = SIZE.landmarks()
    points = [KnownPoint(n, marks[n], tuple(truth.to_image([marks[n]])[0])) for n in marks if n.endswith("corner")]
    assert sum(not in_image(np.array([p.pixel]))[0] for p in points) == 2
    result = fit(points, [], W, H, terms=0)
    assert ground_error(result.model, truth).max() < 0.05
    assert all(px < 0.5 for _, px, _ in result.point_errors)


def test_the_page_preview_with_corners_out_of_frame():
    """The quick fit of the page: plain JSON (no NaN), the corners' errors, and pitch lines that go on into the
    margin around the picture, up to the corners."""
    import json

    from nitomatch.sports.football.calibrate import clicks_from, preview

    sent, out = sent_with_corners_out_of_frame(side_camera())
    found = preview(clicks_from(sent, "cam1", W, H, None, SIZE), SIZE)
    json.dumps(found, allow_nan=False)
    errors = {p["name"]: p["error_px"] for p in found["points"]}
    assert max(errors[n] for n in NEAR_CORNERS) < 2
    drawn = np.array([p for run in found["overlay"]["lines"] for p in run])
    for px in out.values():
        assert np.linalg.norm(drawn - px, axis=1).min() < 20
