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
