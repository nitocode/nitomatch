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
