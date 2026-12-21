"""A camera that follows play behind a lens that bends the picture (settle.py): its measured movement made that
of one camera, the pixels taken through the bend, the marks fitted through it, and the bend kept that holds the
lines of the pitch best. A synthetic camera on a stand, panned from one goal to the other, its frames mapped onto
the first one from keyframe to keyframe as `drift.measure_following` does: each map the best one between two
pictures that the lens bent."""

import cv2
import numpy as np
import pytest

from nitomatch.sports.football import autocalib, drift, settle
from nitomatch.sports.football.calibrate import Clicks, PitchSize, fit_following
from nitomatch.sports.football.drift import (
    FILE,
    MEASURED,
    Drift,
    apply,
    as_measured,
    bend_of,
    keep_measured,
    keep_settled,
    normalised,
)
from nitomatch.sports.football.formats import PITCHES
from nitomatch.sports.football.lens import CameraModel, KnownPoint, LinePoints, look_at
from nitomatch.sports.football.pitch import landmarks

LENGTH, WIDTH, GOAL = 105.0, 68.0, 7.32
PLACE = [50.0, 80.0, -8.0]  # on a stand at the halfway line, 12 m behind the near touchline, 8 m up (z down)
SIZE = (1920, 1080)
HALF = float(np.hypot(*SIZE) / 2)
BEND = 0.02  # two percent at the corners
SCALE = 0.5
KIND = PITCHES["full"]


def looking(target, focal: float) -> CameraModel:
    rotation, translation = look_at(PLACE, [*target, 0.0], up=(0.0, 0.0, -1.0))
    return CameraModel(*SIZE, focal, 0.0, 0.0, rotation, translation)


def lens(model: CameraModel) -> np.ndarray:
    f = model.focal * model.scale
    return np.array([[f, 0.0, model.width / 2], [0.0, f, model.height / 2], [0.0, 0.0, 1.0]])


def onto(model: CameraModel, other: CameraModel) -> np.ndarray:
    """The map that sends the straightened picture of `model` onto that of `other` (the same place)."""
    return lens(other) @ other.rotation @ model.rotation.T @ np.linalg.inv(lens(model))


# from one goal to the other, a frame a second, zooming in and out a little
COUNT = 61
VIEWS = [
    looking((12.0 + 1.35 * k, 34.0 + 5.0 * np.sin(k / 7.0)), 2.4 * (1.0 + 0.04 * np.sin(k / 9.0))) for k in range(COUNT)
]
TIMES = np.arange(COUNT, dtype=float)
# the true movement: maps between straightened pictures, and the lens's bend
TRUE = Drift(TIMES, np.zeros((COUNT, 3)), maps=normalised([onto(v, VIEWS[0]) for v in VIEWS]), size=SIZE, bend=BEND)
GRID = np.array([[x, y] for x in np.linspace(60.0, 1860.0, 13) for y in np.linspace(60.0, 1020.0, 8)])


def shown(k: int, j: int, pixels: np.ndarray, lensed: Drift = TRUE) -> np.ndarray:
    """Pixels of frame k -> where frame j shows the same things (both as the lens bends them)."""
    return lensed.bent(apply(onto(VIEWS[k], VIEWS[j]), lensed.straight(pixels)))


def inside(pixels: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return (pixels[:, 0] > 0) & (pixels[:, 0] < SIZE[0]) & (pixels[:, 1] > 0) & (pixels[:, 1] < SIZE[1])


def measured() -> Drift:
    """The movement as it is measured: a keyframe every 20 frames, mapped onto the one before; each frame mapped
    onto its keyframe; every map the best one (eight numbers) between the two bent pictures."""

    def best(k, j):
        there = shown(k, j, GRID)
        keep = inside(there)
        return cv2.findHomography(GRID[keep], there[keep], 0)[0]

    keys = {0: np.eye(3)}
    for k in range(20, COUNT, 20):
        keys[k] = keys[k - 20] @ best(k, k - 20)
    maps = [keys[k - k % 20] @ (np.eye(3) if k % 20 == 0 else best(k, k - k % 20)) for k in range(COUNT)]
    return Drift(
        TIMES, np.zeros((COUNT, 3)), maps=normalised(maps), size=SIZE, kept=[200] * COUNT, left_px=[0.5] * COUNT
    )


MEASURE = measured()


def ties_of(motion: Drift, lensed: Drift = TRUE) -> settle.Ties:
    """The ties of the movement, their corners matched as the video would show them."""
    focal = autocalib.first_focal(motion)
    turns, zooms = settle.nearest_turns(motion, focal)
    frames = settle.tie_frames(turns)
    rng = np.random.default_rng(3)
    pairs = []
    for a in range(len(frames)):
        for b in range(a + 1, len(frames)):
            in_b = rng.uniform((20.0, 20.0), (SIZE[0] - 20.0, SIZE[1] - 20.0), (400, 2))
            in_a = shown(frames[b], frames[a], in_b, lensed)
            keep = inside(in_a)
            if keep.sum() >= 100:
                pairs.append((a, b, in_a[keep][:200], in_b[keep][:200]))
    return settle.Ties(frames, pairs, turns, zooms, focal)


TIES = ties_of(MEASURE)


def off_the_truth(motion: Drift, k: int) -> float:
    """How far the movement sends what frame k shows from where it is, seen from the first camera: the widest
    angle over a grid of the frame, as pixels at the middle of the first picture."""
    first = np.linalg.inv(lens(VIEWS[0]))
    pixels = np.c_[motion.straight(GRID), np.ones(len(GRID))]
    sent, truth = pixels @ (first @ motion.map_at([float(k)])[0]).T, pixels @ (first @ onto(VIEWS[k], VIEWS[0])).T
    sent, truth = (
        sent / np.linalg.norm(sent, axis=1, keepdims=True),
        truth / np.linalg.norm(truth, axis=1, keepdims=True),
    )
    apart = np.arccos(np.clip(np.abs((sent * truth).sum(1)), -1.0, 1.0))
    return float(apart.max() * VIEWS[0].focal * VIEWS[0].scale)


def test_pixels_go_through_the_bend_of_the_lens_and_back(tmp_path):
    assert np.allclose(TRUE.bent(TRUE.straight(GRID)), GRID, atol=1e-3)
    corner = TRUE.straight([[0.0, 0.0]])[0]
    assert np.hypot(*corner) == pytest.approx(BEND / (1 + BEND) * HALF, rel=0.01)  # two percent nearer the middle
    at = np.full(len(GRID), 30.0)
    first = TRUE.still(None, at, GRID)
    assert np.allclose(first, apply(onto(VIEWS[30], VIEWS[0]), TRUE.straight(GRID)), atol=1e-6)
    assert np.allclose(TRUE.moved(None, at, first), GRID, atol=1e-2)
    # a box: its feet go where the straightened picture has them
    box = np.array([[900.0, 300.0, 940.0, 400.0]])
    feet = apply(onto(VIEWS[30], VIEWS[0]), TRUE.straight([[920.0, 400.0]]))[0]
    sent = TRUE.still(None, [30.0], box)[0]
    assert ((sent[0] + sent[2]) / 2, sent[3]) == pytest.approx(tuple(feet), abs=1e-6)
    # written and read again with its bend; a movement without one says nothing of it
    again = Drift.load(TRUE.save(tmp_path / FILE))
    assert again.bend == pytest.approx(BEND) and np.allclose(again.still(None, at, GRID), first, atol=1e-3)
    assert "lens" not in (tmp_path / FILE).read_text() or again.bend
    plain = Drift.load(MEASURE.save(tmp_path / "plain.json"))
    assert plain.bend == 0.0 and "lens" not in (tmp_path / "plain.json").read_text()


def test_the_measured_movement_is_kept_next_to_the_one_made_of_it(tmp_path):
    MEASURE.save(tmp_path / FILE)
    assert as_measured(tmp_path).bend == 0.0
    keep_settled(tmp_path, TRUE)
    assert Drift.load(tmp_path / FILE).bend == pytest.approx(BEND)
    assert (tmp_path / MEASURED).exists() and as_measured(tmp_path).bend == 0.0  # searched again from the measure
    keep_settled(tmp_path, TRUE)  # again: the measure kept aside is not replaced by a movement made of it
    assert Drift.load(tmp_path / MEASURED).bend == 0.0
    (tmp_path / MEASURED).unlink()
    assert as_measured(tmp_path) is None  # a movement made elsewhere, its measure not here


def test_marks_found_again_without_the_lens_get_the_measured_movement_back(tmp_path):
    MEASURE.save(tmp_path / FILE)
    keep_measured(tmp_path)  # nothing aside: nothing changes
    assert bend_of(tmp_path / FILE) == 0.0 and bend_of(tmp_path / "none.json") == 0.0
    keep_settled(tmp_path, TRUE)
    assert bend_of(tmp_path / FILE) == pytest.approx(BEND)
    keep_measured(tmp_path)
    assert bend_of(tmp_path / FILE) == 0.0 and not (tmp_path / MEASURED).exists()
    assert np.allclose(Drift.load(tmp_path / FILE).maps, MEASURE.maps, atol=1e-6)


def test_a_movement_measured_again_is_made_again_for_the_lens_its_marks_were_found_through(tmp_path, monkeypatch):
    """The calibration made through the movement of one camera behind its lens would not hold through a new
    measure as it comes: `drift.run` makes it again for the lens the file there says."""
    monkeypatch.setattr(drift, "measure_following", lambda video, camera=None, log=None: MEASURE)
    monkeypatch.setattr(settle, "tie", lambda video, motion, focal, progress=None: TIES)
    output = tmp_path / FILE
    done = drift.run(tmp_path / "video.mp4", None, output, follows=True)  # the first measure: as it comes
    assert done["drift"].bend == 0.0 and done["note"] is None and not (tmp_path / MEASURED).exists()
    first = settle.settle(MEASURE, TIES, settle.solve(MEASURE, TIES, BEND, settle.solve(MEASURE, TIES).x))
    keep_settled(tmp_path, first)  # what the search for the marks leaves
    done = drift.run(tmp_path / "video.mp4", None, output, follows=True)
    assert done["drift"].bend == pytest.approx(BEND) and done["note"] is None
    assert bend_of(output) == pytest.approx(BEND) and as_measured(tmp_path).bend == 0.0
    assert np.allclose(Drift.load(output).maps, first.maps, atol=1e-5)  # the very movement the marks were found in
    monkeypatch.setattr(settle, "tie", lambda *a, **k: (_ for _ in ()).throw(ValueError("nothing matched")))
    done = drift.run(tmp_path / "video.mp4", None, output, follows=True)
    assert done["drift"].bend == 0.0 and "find them again" in done["note"]


def test_maps_chained_through_a_lens_that_bends_are_not_the_movement_of_a_camera():
    # what this is all for: from keyframe to keyframe the maps hide the bend, further and further from the truth
    assert off_the_truth(MEASURE, 20) > 50.0
    assert off_the_truth(MEASURE, 60) > 3 * off_the_truth(MEASURE, 20)


def test_the_movement_is_made_that_of_one_camera_behind_its_lens():
    solved = settle.solve(MEASURE, TIES, BEND)
    assert solved.focal == pytest.approx(VIEWS[0].focal * VIEWS[0].scale, rel=0.01)
    assert solved.left_px < 4.0  # not nothing: each tie keeps its measured zoom, which drifted a little (2.5 %)
    made = settle.settle(MEASURE, TIES, solved)
    assert made.bend == BEND and len(made.times) == COUNT and len(made.left_px) == COUNT and made.kept == MEASURE.kept
    for k in (10, 20, 35, 50, 60):
        assert off_the_truth(made, k) < 25.0 and off_the_truth(made, k) < off_the_truth(MEASURE, k) / 10
    # a few rows only (the frames some clicks were made on): the same maps
    some = settle.settle(MEASURE, TIES, solved, [5, 40, 60])
    assert list(some.times) == [5.0, 40.0, 60.0]
    assert np.allclose(some.maps, made.maps[[5, 40, 60]])


def test_the_ties_alone_tell_that_the_lens_bends():
    found = settle.solve(MEASURE, TIES)
    assert abs(found.k1) >= settle.BEND_MIN
    assert found.k1 == pytest.approx(BEND, rel=0.5)  # loosely: more bend with a longer focal fits them as well
    straight = Drift(TIMES, np.zeros((COUNT, 3)), maps=TRUE.maps, size=SIZE)  # the same camera, a lens that does not
    assert abs(settle.solve(straight, ties_of(straight, straight)).k1) < settle.BEND_MIN


def clicks_of(frames) -> Clicks:
    """The lines and the marks of the pitch as clicked on these frames, where the lens shows them."""
    marks = landmarks(LENGTH, WIDTH, GOAL, full="full")
    clicks = Clicks("cam1", *SIZE, "synthetic.mp4", float(frames[0]))
    for k in frames:
        for name, (axis, value, (low, high)) in autocalib.named_lines(KIND, LENGTH, WIDTH, GOAL).items():
            run = np.linspace(low, high, 80)
            ground = np.c_[np.full_like(run, value), run] if axis == "x" else np.c_[run, np.full_like(run, value)]
            seen = TRUE.bent(VIEWS[k].to_image(ground))
            seen = seen[inside(seen)]
            if len(seen) >= 12:
                picks = seen[np.linspace(0, len(seen) - 1, 5).astype(int)]
                clicks.lines.append(LinePoints(name, axis, value, [tuple(map(float, p)) for p in picks], at_s=float(k)))
        for name, place in marks.items():
            seen = TRUE.bent(VIEWS[k].to_image([place]))
            if inside(seen)[0]:
                clicks.points.append(KnownPoint(name, place, tuple(map(float, seen[0])), at_s=float(k)))
    return clicks


def test_marks_clicked_through_a_bending_lens_hold_one_camera():
    clicks, size = clicks_of([4, 30, 56]), PitchSize(None, None, GOAL, "full")
    fit = fit_following(clicks, size, TRUE)
    assert fit.rms_px < 0.01
    assert fit.size[:2] == pytest.approx((LENGTH, WIDTH), abs=0.01)
    assert np.linalg.norm(fit.model.position() - PLACE) < 0.01
    blind = fit_following(clicks, size, Drift(TIMES, np.zeros((COUNT, 3)), maps=TRUE.maps, size=SIZE))
    assert blind.rms_px > 0.5  # the bend ignored: the same clicks do not hold as well


def bent_masks(frames) -> np.ndarray:
    """The painted lines these frames show through the lens, two pixels wide at the scale looked at."""
    out = []
    for k in frames:
        mask = np.zeros((int(SIZE[1] * SCALE), int(SIZE[0] * SCALE)), np.uint8)
        for line in autocalib.drawing(KIND, LENGTH, WIDTH, GOAL):
            seen = TRUE.bent(VIEWS[k].to_image(autocalib._along([line], 0.25))) * SCALE
            for piece in np.split(seen, np.where(~np.isfinite(seen).all(1))[0]):
                piece = piece[np.isfinite(piece).all(1)]
                if len(piece) > 1 and np.abs(piece).max() < 1e5:
                    cv2.polylines(mask, [np.round(piece).astype(np.int32)], False, 1, 2)
        out.append(mask)
    return np.array(out)


def test_line_masks_are_redrawn_without_the_bend():
    masks = bent_masks([30])
    flat = autocalib.straightened(masks, TRUE, SCALE)[0]
    drawn = np.zeros_like(flat)
    for line in autocalib.drawing(KIND, LENGTH, WIDTH, GOAL):
        seen = VIEWS[30].to_image(autocalib._along([line], 0.25)) * SCALE
        seen = seen[np.isfinite(seen).all(1) & (np.abs(seen).max(1) < 1e5)]
        if len(seen) > 1:
            cv2.polylines(drawn, [np.round(seen).astype(np.int32)], False, 1, 1)
    near = cv2.distanceTransform((1 - flat).astype(np.uint8), cv2.DIST_L2, 3)
    assert flat.sum() > 0.8 * masks[0].sum()
    assert np.percentile(near[drawn > 0], 95) <= 1.5  # the straight lines of the pitch, where a lens without bend


def test_the_bend_that_holds_the_lines_of_the_pitch_is_kept():
    # the ties said a third too much bend (they tell it loosely); the clicks found then are where the frames show
    # the lines: fitted again through the movement made for other bends, they say which one it is
    frames = list(range(2, COUNT, 4))
    size = PitchSize(None, None, GOAL, "full")
    said = settle.solve(MEASURE, TIES, 1.35 * BEND)
    clicks = clicks_of(frames[::2])
    first = fit_following(clicks, size, settle.settle(MEASURE, TIES, said, frames[::2]))
    found = autocalib.Found(clicks, 0.0, 8.0, (50.0, 80.0), (LENGTH, WIDTH), 1.0, [], first)
    kept = autocalib._best_bend(
        "cam1", "synthetic.mp4", MEASURE, TIES, said, found, size, TIMES[frames], bent_masks(frames), SCALE, 1
    )
    assert kept.motion is not None and kept.motion.bend == pytest.approx(BEND, rel=0.12)
    assert kept.fit.rms_px < first.rms_px and kept.fit.rms_px < 2.5
    assert kept.fit.size[:2] == pytest.approx((LENGTH, WIDTH), abs=1.5)
    assert np.linalg.norm(kept.fit.model.position() - PLACE) < 2.0
    assert any("lens bends" in note for note in kept.notes)
    for p in kept.clicks.points:  # the clicks given back: where the frames show the marks, through the bend
        seen = TRUE.bent(VIEWS[int(p.at_s)].to_image([landmarks(LENGTH, WIDTH, GOAL, full="full")[p.name]]))[0]
        assert np.hypot(*(seen - p.pixel)) < 10.0
