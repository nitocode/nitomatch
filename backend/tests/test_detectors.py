"""The detector layer (nitobad/detectors): which family a model is, RF-DETR's classes in YOLO's numbering, the profiles
NITOMATCH_DETECTOR picks, and football's detection with RF-DETR (its model replaced by a stand-in: no weights here)."""

import numpy as np
import pytest

from nitobad.detectors import BALL, COCO_IDS, PERSON, family


def test_the_family_is_told_by_the_model_name():
    assert family("yolo11m.pt") == "yolo" and family("C:/models/yolo11m-pose.pt") == "yolo"
    assert family("rfdetr-large") == "rfdetr" and family("rfdetr-keypoint") == "rfdetr"


def test_rfdetr_coco_ids_are_read_in_yolo_numbering():
    assert len(COCO_IDS) == 80 and COCO_IDS[PERSON] == 1 and COCO_IDS[BALL] == 37  # sports ball


def test_the_detector_setting_picks_the_profiles(monkeypatch):
    from nitobad.config import settings
    from nitomatch.sports.football.hardware import PROFILES, RFDETR_PROFILES, pick_profile

    monkeypatch.setattr(settings, "detector", "rfdetr")
    assert pick_profile(True, 8.0) is RFDETR_PROFILES["gpu"] and RFDETR_PROFILES["gpu"].model == "rfdetr-large"
    assert pick_profile(False, None).model == "rfdetr-nano"
    monkeypatch.setattr(settings, "detector", "YOLO ")
    assert pick_profile(True, 8.0) is PROFILES["gpu"]
    monkeypatch.setattr(settings, "detector", "detr")
    with pytest.raises(SystemExit):
        pick_profile(True, 8.0)


def test_rfdetr_sizes_are_multiples_of_its_patch_grid():
    from nitobad.detectors.rfdetr import size_for

    assert size_for("rfdetr-large", 1280) == 1280 and size_for("rfdetr-large", 1300) == 1312
    assert size_for("rfdetr-keypoint", 576) == 576 and size_for("rfdetr-keypoint", 600) == 600


def test_football_detect_with_rfdetr_numbers_frames_and_keeps_confident_people(tmp_path, monkeypatch):
    """Two pieces of 5 and 7 frames, one frame out of 2: frames 0, 2, 4 then 5, 7, 9, 11, as in the joined copy;
    people need RF-DETR's own score (0.5), balls only `conf`."""
    import cv2

    from nitobad.detectors.rfdetr import Found
    from nitomatch.sports.football import detect as module

    for name, count in (("b_2.avi", 7), ("a_1.avi", 5)):
        writer = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        for _ in range(count):
            writer.write(np.zeros((48, 64, 3), np.uint8))
        writer.release()
    batches = []

    class StandIn:
        def find(self, frames, threshold, classes=None):
            batches.append(len(frames))
            assert threshold == 0.1 and set(classes) == {PERSON, BALL}
            box = [[1.0, 2.0, 11.0, 22.0]] * 3
            return [Found(np.array(box), np.array([PERSON, PERSON, BALL]), np.array([0.9, 0.3, 0.2])) for _ in frames]

    monkeypatch.setattr(module, "_rfdetr", lambda model, imgsz: StandIn())
    monkeypatch.setattr("nitobad.config.settings.batch_size", 2)
    out = module.detect(tmp_path, tmp_path / "detections.csv", model="rfdetr-large", stride=2)
    rows = [line.split(",") for line in out.read_text().splitlines()[1:]]
    assert [int(r[0]) for r in rows[::2]] == [0, 2, 4, 5, 7, 9, 11]
    assert [r[2] for r in rows[:2]] == ["person", "ball"]  # the person at 0.3 is left out
    assert batches == [2, 1, 2, 2]  # each piece in batches of 2, its last one shorter


def test_tiles_cover_the_picture_and_share_a_band():
    from nitobad.detectors.rfdetr import tiles

    found = tiles(3840, 2160, (3, 2))
    assert len(found) == 6 and found[0][:2] == (0, 0) and found[-1][2:] == (3840, 2160)
    assert {(x1 - x0, y1 - y0) for x0, y0, x1, y1 in found} == {(1494, 1240)}  # one size, about as wide as tall
    assert sorted({x0 for x0, *_ in found}) == [0, 1173, 2346]  # neighbours share 321 px: a twelfth of the width
    assert sorted({y0 for _, y0, *_ in found}) == [0, 920]  # ...and 320 px in height
    assert tiles(1920, 1080, (1, 1)) == [(0, 0, 1920, 1080)]


def test_what_two_tiles_both_show_is_kept_once():
    """Tiles 0 and 1 of a 3840 x 2160 picture share the band from x = 1173 to 1494."""
    from nitobad.detectors.rfdetr import Found, joined, tiles

    first, second = tiles(3840, 2160, (3, 2))[:2]

    def found(*rows):
        return Found(
            np.array([r[:4] for r in rows], float).reshape(-1, 4),
            np.array([r[4] for r in rows], int),
            np.array([r[5] for r in rows], float),
        )

    def together(left, right):
        out = joined([(found(*left), first), (found(*right), second)], 3840, 2160)
        return [(*(round(v) for v in box), int(k), float(s)) for box, k, s in zip(out.xyxy, out.cls, out.conf)]

    # somebody standing in the band, whole in both tiles: once, the better box, in the picture's pixels
    assert together([(1250, 300, 1330, 500, PERSON, 0.8)], [(77, 300, 157, 500, PERSON, 0.9)]) == [
        (1250, 300, 1330, 500, PERSON, 0.9)
    ]
    # somebody the first tile cuts (their box ends on its edge) and the second shows whole: the whole box, even weaker
    assert together([(1440, 300, 1494, 600, PERSON, 0.95)], [(267, 300, 387, 600, PERSON, 0.7)]) == [
        (1440, 300, 1560, 600, PERSON, 0.7)
    ]
    # something wider than the band, cut by both tiles: one box around its two pieces
    assert together([(1100, 300, 1494, 900, PERSON, 0.9)], [(0, 300, 427, 900, PERSON, 0.8)]) == [
        (1100, 300, 1600, 900, PERSON, 0.9)
    ]
    # a player far away seen in front of a near one are two people, in one tile or two
    near, far = (1200, 200, 1400, 800, PERSON, 0.9), (107, 300, 137, 380, PERSON, 0.8)
    assert len(together([near], [far])) == 2 and len(together([near, (1280, 300, 1310, 380, PERSON, 0.8)], [])) == 2
    # a ball found three pixels apart by two tiles is one ball; a ball on somebody's box stays with them
    assert together([(1300, 500, 1312, 512, BALL, 0.6)], [(130, 503, 142, 515, BALL, 0.5)]) == [
        (1300, 500, 1312, 512, BALL, 0.6)
    ]
    assert len(together([near], [(110, 700, 122, 712, BALL, 0.5)])) == 2
    # what only one tile shows is left as it is, even two boxes one on the other
    assert len(together([(100, 100, 200, 400, PERSON, 0.9), (102, 100, 200, 400, PERSON, 0.6)], [])) == 2
    assert together([], []) == []


def test_a_picture_is_looked_at_tile_by_tile_and_put_together_again():
    from nitobad.detectors.rfdetr import Detector, Found

    batches = []

    class StandIn(Detector):
        def __init__(self):
            self.points = False

        def find(self, frames, threshold, classes=None, duplicates=None):
            """In every tile: somebody in the middle, somebody weak in a corner, a ball."""
            batches.append([f.shape[:2] for f in frames])
            assert threshold == 0.1 and classes == (PERSON, BALL)
            return [
                Found(
                    np.array(
                        [
                            [f.shape[1] / 2 - 10, f.shape[0] / 2 - 30, f.shape[1] / 2 + 10, f.shape[0] / 2 + 30],
                            [40.0, 5.0, 60.0, 65.0],
                            [40.0, 40.0, 50.0, 50.0],
                        ]
                    ),
                    np.array([PERSON, PERSON, BALL]),
                    np.array([0.9, 0.3, 0.2]),
                )
                for f in frames
            ]

    frames = [np.zeros((216, 384, 3), np.uint8)] * 2
    found = StandIn().find_in_tiles(frames, 0.1, classes=(PERSON, BALL), across=(3, 2), least={PERSON: 0.5}, batch=4)
    assert [len(b) for b in batches] == [4, 4, 4]  # 2 pictures of 6 tiles, 4 tiles at a time
    assert {shape for b in batches for shape in b} == {(124, 150)}
    assert len(found) == 2
    for one in found:  # the weak people are left out, as `least` asks; the balls only need the threshold
        assert sorted(one.cls.tolist()) == [PERSON] * 6 + [BALL] * 6
        assert one.xyxy[one.cls == BALL][:, 0].tolist() == [40.0, 157.0, 274.0] * 2  # in the picture's pixels
    with pytest.raises(ValueError):
        keypoints = StandIn()
        keypoints.points = True
        keypoints.find_in_tiles(frames, 0.1)


def test_football_detect_on_a_full_size_pitch_looks_at_tiles(tmp_path, monkeypatch):
    """`tiles`: the model is loaded at the size it was trained at, and people need their score before the tiles are
    put together."""
    import cv2

    from nitobad.detectors.rfdetr import Found
    from nitomatch.sports.football import detect as module

    writer = cv2.VideoWriter(str(tmp_path / "a.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    asked = []

    class StandIn:
        def find_in_tiles(self, frames, threshold, classes=None, across=None, least=None, batch=None):
            asked.append((len(frames), threshold, set(classes), across, least, batch))
            return [Found(np.array([[1.0, 2.0, 11.0, 22.0]]), np.array([PERSON]), np.array([0.9])) for _ in frames]

    sizes = []
    monkeypatch.setattr(module, "_rfdetr", lambda model, imgsz: sizes.append(imgsz) or StandIn())
    monkeypatch.setattr("nitobad.config.settings.batch_size", 4)
    out = module.detect(tmp_path / "a.avi", tmp_path / "detections.csv", model="rfdetr-large", tiles=(3, 2))
    assert sizes == [704]  # not the 1280 px of a whole picture
    assert asked == [
        (4, 0.1, {PERSON, BALL}, (3, 2), {PERSON: 0.5}, 4),
        (1, 0.1, {PERSON, BALL}, (3, 2), {PERSON: 0.5}, 4),
    ]
    assert len(out.read_text().splitlines()) == 6


def test_the_detect_command_takes_its_tiles_from_the_match_file(tmp_path):
    from types import SimpleNamespace

    from nitomatch.sports.football.cli import _tiles

    files = {}
    for players in (5, 11):
        files[players] = tmp_path / f"{players}.yaml"
        files[players].write_text(
            f"match: {{name: M, players_per_side: {players}}}\ncameras:\n  - {{id: cam1, file: a.mp4}}\n"
            "teams:\n  - {id: A, name: Rouges}\n  - {id: B, name: Bleus}\n",
            encoding="utf-8",
        )

    def tiles(model="rfdetr-large", match=None, tiles=None):
        return _tiles(SimpleNamespace(match=match and str(files[match]), tiles=tiles), model)

    assert tiles(match=11) == (3, 2) and tiles(match=5) is None and tiles() is None
    assert tiles("yolo11m.pt", match=11) is None  # YOLO finds the players far away on the whole picture
    assert tiles(match=11, tiles="none") is None and tiles(match=5, tiles="2x1") == (2, 1)
    assert tiles(tiles="1x1") is None
    for wrong in ("wide", "0x2"):
        with pytest.raises(SystemExit):
            tiles(tiles=wrong)


def test_badminton_poses_with_rfdetr_give_the_same_detections(monkeypatch):
    """The keypoint model's people come out as YOLO's did: box, score, 17 points, foot point and colours."""
    from nitobad import detect as module
    from nitobad.detectors import rfdetr
    from nitobad.detectors.rfdetr import Found

    asked = []

    class StandIn:
        def find(self, frames, threshold, classes=None, duplicates=None):
            asked.append((len(frames), threshold, classes, duplicates))
            points = np.zeros((1, 17, 3), np.float32)
            points[0, :, :2] = [[20.0, 10.0 + 2 * k] for k in range(17)]
            points[0, :, 2] = 0.9
            box = np.array([[10.0, 5.0, 30.0, 45.0]])
            return [Found(box, np.zeros(1, int), np.array([0.6]), points) for _ in frames]

    monkeypatch.setattr(rfdetr.Detector, "shared", classmethod(lambda cls, model, size=None: StandIn()))
    detector = module.PoseDetector("rfdetr-keypoint", 576, 0.15)
    frame = np.full((48, 64, 3), 128, np.uint8)
    (people,) = detector.detect([frame])
    assert asked == [(1, 0.15, (PERSON,), module.RFDETR_DUPLICATES)]
    (one,) = people
    assert one.conf == pytest.approx(0.6) and one.bbox.dtype == np.float64 and one.kpts.shape == (17, 3)
    assert one.foot_img[0] == pytest.approx(20.0) and one.app is not None


def _caches(folder, key=None):
    import json

    for name in ("detections.pkl", "detections_zoom.pkl", "takes.npz", "shuttle.npy", "background.jpg"):
        (folder / name).write_bytes(b"x")
    if key is not None:
        (folder / "cache_key.json").write_text(json.dumps(key), encoding="utf-8")


def test_another_pose_model_detects_again_but_keeps_the_shuttle(tmp_path):
    pytest.importorskip("torch")  # the pipeline imports the shuttle tracker
    from nitobad.pipeline import _reset_caches

    _caches(tmp_path, {"trim": None})  # written before the model was in the key: YOLO's default
    _reset_caches(tmp_path, {"trim": None, "pose_model": "yolo11m-pose.pt"})
    assert len(list(tmp_path.glob("*.*"))) == 6  # nothing removed
    _reset_caches(tmp_path, {"trim": None, "pose_model": "rfdetr-keypoint"})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["background.jpg", "cache_key.json", "shuttle.npy"]
    _caches(tmp_path)
    _reset_caches(tmp_path, {"trim": [1.0, 9.0], "pose_model": "rfdetr-keypoint"})  # another part of the video
    assert [p.name for p in tmp_path.iterdir()] == ["cache_key.json"]


def test_shirt_numbers_read_with_another_pose_model_are_read_again(tmp_path):
    from nitomatch.sports.football import numbers

    weights = tmp_path / "shirt-numbers.pt"
    weights.write_bytes(b"weights")
    assert numbers.stamp(weights) == numbers.stamp(weights, numbers.POSE)  # YOLO's readings stay valid
    assert numbers.stamp(weights, "rfdetr-keypoint") == numbers.stamp(weights) + ":rfdetr-keypoint"


def test_without_the_setting_the_family_is_the_one_installed(monkeypatch):
    import importlib.util

    from nitobad import config

    installed = set()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name in installed else None)
    assert config._installed_detector() == "yolo"  # neither: the default
    installed.add("rfdetr")
    assert config._installed_detector() == "rfdetr"  # requirements-rfdetr.txt alone
    installed.add("ultralytics")
    assert config._installed_detector() == "yolo"  # both: YOLO stays the default
