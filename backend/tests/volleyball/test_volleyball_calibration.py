"""Calibration on synthetic cameras: a known phone films a known volleyball court, the fit must find it again."""

import numpy as np
import pytest

from nitomatch.sports.volleyball.court import ANTENNA_ABOVE_NET_M, BEACH, INDOOR, Court
from nitomatch.sports.volleyball.lens import CameraModel, KnownPoint, LinePoints, fit, lens_terms, look_at

W, H = 1920, 1080


def phone(court: Court, position, k1: float = -0.05) -> CameraModel:
    """A phone on a tripod, looking at the court a little past the net."""
    rotation, translation = look_at(position, (court.width / 2, 0.55 * court.length, 0.0))
    return CameraModel(W, H, 0.75, k1, 0.0, rotation, translation)


def in_image(pixels):
    return (
        np.isfinite(pixels).all(axis=1)
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < W)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < H)
    )


def film(camera: CameraModel, court: Court, marks=None, lines=None, noise: float = 0.0, seed: int = 0):
    """What a careful user would click on this camera: the visible marks asked for, and points along the
    visible lines asked for (None: all of them)."""
    rng = np.random.default_rng(seed)
    points, along = [], []
    for name, where in court.marks().items():
        pixel = camera.to_image([where])[0]
        if (marks is None or name in marks) and in_image(pixel[None])[0]:
            points.append(KnownPoint(name, where, tuple(pixel + rng.normal(0, noise, 2))))
    for name, (start, end) in court.lines().items():
        if lines is not None and name not in lines:
            continue
        u = np.linspace(0, 1, 10)[:, None]
        pixels = camera.to_image(np.array(start) + u * (np.array(end) - np.array(start)))
        pixels = pixels[in_image(pixels)]
        if len(pixels) >= 2:
            along.append(LinePoints(name, start, end, [tuple(p + rng.normal(0, noise, 2)) for p in pixels]))
    return points, along


def floor_error(model: CameraModel, truth: CameraModel, court: Court) -> np.ndarray:
    """Metres between where the fit and the truth put each visible point of a 0.5 m grid on the court."""
    grid = np.array(
        [(x, y) for x in np.arange(0, court.width + 0.01, 0.5) for y in np.arange(0, court.length + 0.01, 0.5)]
    )
    pixels = truth.to_image(grid)
    seen = in_image(pixels)
    return np.linalg.norm(model.to_ground(pixels[seen]) - grid[seen], axis=1)


CORNERS = ("corner_a_left", "corner_a_right", "corner_b_left", "corner_b_right")
NET = ("net_left", "net_right", "antenna_left_top", "antenna_right_top")


def test_the_court_marks_follow_the_rules():
    assert {"centre_left", "attack_a_left", "attack_b_right"} <= set(INDOOR.marks())
    assert not {"centre_left", "attack_a_left"} & set(BEACH.marks())  # no centre or attack line on sand
    assert "centre_line" not in BEACH.lines()
    marks = Court(net_height=2.24).marks()
    assert marks["net_right"] == (9.0, 9.0, 2.24)
    assert marks["antenna_left_top"][2] == pytest.approx(2.24 + ANTENNA_ABOVE_NET_M)
    assert marks["attack_b_left"] == (0.0, 12.0, 0.0)


def test_pixels_to_floor_and_back():
    camera = phone(INDOOR, (4.5, -5.0, 2.5))
    floor = np.array([[1.0, 2.0], [4.5, 9.0], [8.0, 16.0]])
    assert np.allclose(camera.to_ground(camera.to_image(floor)), floor, atol=1e-6)
    top = camera.to_image([(0.0, 9.0, 2.43)])[0]
    foot = camera.to_image([(0.0, 9.0, 0.0)])[0]
    assert top[1] < foot[1]  # the top of the net is higher up the picture than the line below it
    again = CameraModel.from_dict(camera.to_dict())
    assert np.allclose(again.to_image(floor), camera.to_image(floor))


def test_a_phone_behind_the_end_line_is_found_again():
    truth = phone(INDOOR, (4.5, -5.0, 2.5))
    points, lines = film(truth, INDOOR)
    result = fit(points, lines, W, H)
    assert result.model.focal == pytest.approx(0.75, abs=1e-3)
    assert result.model.k1 == pytest.approx(-0.05, abs=1e-3)
    assert np.linalg.norm(result.model.position() - (4.5, -5.0, 2.5)) < 0.01
    assert result.rms_px < 0.05  # floor lines, bent by the lens, measured as bent
    assert floor_error(result.model, truth, INDOOR).max() < 0.005


def test_careful_clicks_place_the_floor_within_centimetres():
    truth = phone(INDOOR, (4.5, -5.0, 2.5))
    worst, moved = [], []
    for seed in range(4):
        points, lines = film(truth, INDOOR, noise=1.5, seed=seed)
        model = fit(points, lines, W, H).model
        worst.append(np.percentile(floor_error(model, truth, INDOOR), 95))
        moved.append(np.linalg.norm(model.position() - (4.5, -5.0, 2.5)))
    assert np.median(worst) < 0.12
    assert np.median(moved) < 0.10


def test_the_net_helps_when_the_floor_gives_only_the_corners():
    """A low phone on the sand, only the four corners clicked on the floor: the top of the net and the antennas,
    at a set height, pin the camera better than the corners alone."""
    truth = phone(BEACH, (4.0, -4.0, 1.6), k1=-0.08)
    alone, with_net = [], []
    for seed in range(6):
        points, lines = film(truth, BEACH, CORNERS, [], noise=1.5, seed=seed)
        alone.append(np.percentile(floor_error(fit(points, lines, W, H).model, truth, BEACH), 95))
        points, lines = film(truth, BEACH, CORNERS + NET, ["net_tape", "antenna_left", "antenna_right"], 1.5, seed)
        with_net.append(np.percentile(floor_error(fit(points, lines, W, H).model, truth, BEACH), 95))
    assert np.median(with_net) < 0.75 * np.median(alone)


def test_clicking_along_the_lines_lets_the_lens_be_fitted():
    truth = phone(BEACH, (4.0, -4.0, 1.6), k1=-0.08)
    lenses, worst = [], []
    for seed in range(4):
        points, lines = film(truth, BEACH, noise=1.5, seed=seed)
        assert lens_terms(lines, W, H) == 1
        model = fit(points, lines, W, H).model
        lenses.append(model.k1)
        worst.append(np.percentile(floor_error(model, truth, BEACH), 95))
    assert np.median(lenses) == pytest.approx(-0.08, abs=0.02)
    assert np.median(worst) < 0.10


def test_only_long_lines_free_the_lens():
    truth = phone(BEACH, (4.0, -4.0, 1.6))
    _, net_only = film(truth, BEACH, [], ["net_tape", "antenna_left", "antenna_right"])
    assert lens_terms(net_only, W, H) == 0  # the antennas are short: one long line only
    _, floor = film(truth, BEACH, [], ["sideline_left", "sideline_right", "end_line_a"])
    assert lens_terms(floor, W, H) == 1


def test_marks_that_cannot_place_the_camera_are_refused():
    truth = phone(INDOOR, (4.5, -5.0, 2.5))
    points, _ = film(truth, INDOOR, CORNERS[:3] + NET)
    with pytest.raises(ValueError, match="at least 4"):
        fit(points, [], W, H)
    points, _ = film(truth, INDOOR, ("corner_a_left", "centre_left", "attack_a_left", "attack_b_left"))
    with pytest.raises(ValueError, match="in a row"):
        fit(points, [], W, H)
