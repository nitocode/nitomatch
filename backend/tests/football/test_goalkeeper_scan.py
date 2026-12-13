"""The sequences of a goalkeeper's video: where it is cut, and which sequences show the same view."""

import numpy as np

from nitomatch.sports.football.goalkeeper import scan

H, W = scan.THUMB[1], scan.THUMB[0]


def scene(seed: int) -> np.ndarray:
    """A still picture of its own: large soft shapes."""
    rng = np.random.default_rng(seed)
    coarse = rng.uniform(30, 220, (6, 8))
    return np.kron(coarse, np.ones((H // 6, W // 8)))[:H, :W]


def clip(base: np.ndarray, pictures: int, seed: int) -> np.ndarray:
    """`pictures` of the scene `base`: the grain of a camera, and something small that moves."""
    rng = np.random.default_rng(seed)
    out = np.repeat(base[None], pictures, axis=0) + rng.normal(0, 2.0, (pictures, H, W))
    for i in range(pictures):
        out[i, 20:30, (10 + i) % (W - 10) : (10 + i) % (W - 10) + 8] = 250
    return np.clip(out, 0, 255).astype(np.uint8)


def test_cuts_between_scenes():
    a, b = scene(1), scene(2)
    pictures = np.concatenate([clip(a, 40, 1), clip(b, 40, 2), clip(a, 40, 3)])
    assert scan.cuts(pictures) == [40, 80]
    assert scan.cuts(clip(a, 100, 4)) == []


def test_sequences_and_views():
    a, b = scene(1), scene(2)
    pictures = np.concatenate([clip(a, 40, 1), clip(b, 40, 2), clip(scene(5), 5, 9), clip(a, 40, 3)])
    info = {"fps": 25.0, "frames": 250, "width": 1280, "height": 720, "duration_s": 10.0}
    found = scan.sequences(pictures, info)
    assert [s["start"] for s in found["sequences"]] == [0, 80, 160, 170]
    assert found["sequences"][-1]["end"] == 250
    # the flash of five pictures is not analysed, and belongs to no view
    assert [s["skip"] for s in found["sequences"]] == [False, False, True, False]
    assert found["sequences"][2]["view"] is None
    # the first and the last sequence show the same view
    assert found["sequences"][0]["view"] == found["sequences"][3]["view"] != found["sequences"][1]["view"]
    assert len(found["views"]) == 2
    first = next(v for v in found["views"] if v["id"] == found["sequences"][0]["view"])
    assert first["sequences"] == [1, 4]
    assert first["seconds"] == 6.4
    assert 0 <= first["frame"] < 250


def test_same_view_whatever_moves_in_it():
    a = scene(1)
    assert scan.alike(scan.still(clip(a, 30, 1)), scan.still(clip(a, 30, 2))) > scan.SAME_VIEW
    assert scan.alike(scan.still(clip(a, 30, 1)), scan.still(clip(scene(2), 30, 2))) < scan.SAME_VIEW


def test_frames_a_cut_file_declares_but_never_shows():
    # a 36 s clip cut without being encoded again: 1195 frames declared, 1080 shown (450 pictures at 12.5 a second)
    assert scan.readable(1195, 450, 12.5, 29.97) == 1078
    # an honest file keeps its count, to the picture or two the small pictures cannot tell
    assert scan.readable(1080, 450, 12.5, 29.97) == 1080
    assert scan.readable(1083, 450, 12.5, 29.97) == 1083
    # nothing read, or no rate: nothing to correct with
    assert scan.readable(1195, 0, 12.5, 29.97) == 1195
    assert scan.readable(1195, 450, 12.5, 0.0) == 1195
