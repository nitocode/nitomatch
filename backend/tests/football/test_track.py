"""Tracking from detections.csv. The CI does not install Ultralytics: the tests that need the real ByteTrack are
skipped there and run on the PCs (`pip install -e ".[vision,dev]"`); the others use a stand-in tracker."""
import csv
from pathlib import Path

import numpy as np
import pytest

from nitomatch.sports.football.track import DETECTION_FIELDS, Boxes, follow, read_detections, track_file

FPS = 25.0


def write_detections(path: Path, boxes: list[tuple], stride: int = 1):
    """detections.csv as `detect` writes it; boxes = (frame, kind, conf, x1, y1, x2, y2)."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(DETECTION_FIELDS)
        for frame, kind, conf, *box in boxes:
            assert frame % stride == 0
            writer.writerow([frame, round(frame / FPS, 3), kind, conf, *box])


def read_tracks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class StandIn:
    """Follows every person box scoring 0.5 or more, as track 100 + its index; remembers each frame's box count."""

    def __init__(self):
        self.calls = []

    def update(self, boxes: Boxes):
        self.calls.append(len(boxes))
        keep = np.flatnonzero(boxes.conf >= 0.5)
        return np.array([[*boxes.rows[i, :4], 100 + i, boxes.conf[i], 0, i] for i in keep]).reshape(-1, 8)


def test_boxes_are_given_to_the_tracker_as_centre_and_size():
    boxes = Boxes([[10, 20, 30, 60, 0.9], [0, 0, 4, 2, 0.2]])
    assert boxes.xywh.tolist() == [[20, 40, 20, 40], [2, 1, 4, 2]]
    assert len(boxes[boxes.conf > 0.5]) == 1 and len(Boxes([])) == 0 and Boxes([]).xywh.shape == (0, 4)


def test_read_detections_finds_the_frame_rate_and_the_stride(tmp_path):
    path = tmp_path / "detections.csv"
    write_detections(path, [(0, "person", 0.9, 1, 2, 3, 4), (4, "person", 0.9, 1, 2, 3, 4),
                            (250, "ball", 0.3, 5, 6, 7, 8)], stride=2)   # frame 2 had no box at all
    frames, fps, stride = read_detections(path)
    assert fps == pytest.approx(FPS) and stride == 2 and set(frames) == {0, 4, 250}


def test_every_analysed_frame_goes_through_the_tracker_even_without_boxes(tmp_path):
    tracker = StandIn()
    frames = {0: [(0.0, "person", 0.9, 1, 1, 2, 3)], 6: [(0.24, "person", 0.9, 1, 1, 2, 3)]}
    follow(frames, stride=2, lost_frames=10, tracker=tracker)
    assert tracker.calls == [1, 0, 0, 1]   # frames 0, 2, 4, 6: the waiting time of a hidden player runs on


def test_the_ball_and_people_not_followed_are_kept_with_no_track_id(tmp_path):
    detections, tracks = tmp_path / "detections.csv", tmp_path / "tracks.csv"
    write_detections(detections, [
        (0, "person", 0.9, 10, 10, 30, 70),    # followed by the stand-in
        (0, "ball", 0.3, 50, 50, 56, 56),      # never tracked: kept as it is
        (0, "person", 0.3, 80, 10, 100, 70),   # not followed, strong enough: kept with -1
        (0, "person", 0.15, 120, 10, 140, 70), # not followed, weak: only useful to the tracker
        (0, "ball", 0.12, 60, 60, 66, 66),     # weak ball: left out
    ])
    done = track_file(detections, tracks, tracker=StandIn())
    rows = read_tracks(tracks)
    assert [(r["track_id"], r["kind"], r["x1"]) for r in rows] == [("100", "person", "10.0"), ("-1", "ball", "50.0"),
                                                                    ("-1", "person", "80.0")]
    assert done["tracks"] == 1 and done["balls"] == 1


def test_waiting_time_is_given_in_seconds_whatever_the_stride(tmp_path):
    path = tmp_path / "detections.csv"
    write_detections(path, [(f, "person", 0.9, 1, 1, 2, 3) for f in range(0, 500, 2)], stride=2)
    assert track_file(path, tmp_path / "tracks.csv", lost_s=4.0, tracker=StandIn())["lost_frames"] == 50  # 12.5 fps


# ---- with the real ByteTrack (Ultralytics) -------------------------------------------------------------------------

def standing_player(frames, conf=0.9, x=400.0):
    return [(f, "person", conf, x, 300.0, x + 40.0, 400.0) for f in frames]


@pytest.mark.parametrize("lost_s, tracks", [(4.0, 1), (1.2, 2)])
def test_a_player_hidden_for_2_s_keeps_their_track_if_we_wait_long_enough(tmp_path, lost_s, tracks):
    pytest.importorskip("ultralytics")
    detections = tmp_path / "detections.csv"
    hidden = range(50, 100)   # 2 s at 25 fps, then back where they were
    write_detections(detections, standing_player([f for f in range(150) if f not in hidden])
                     + [(f, "person", 0.9, 900.0, 300.0, 940.0, 400.0) for f in range(150)])  # someone else
    done = track_file(detections, tmp_path / "tracks.csv", lost_s=lost_s)
    assert done["tracks"] == tracks + 1


@pytest.mark.parametrize("weak_conf, ids, rows", [(0.1, {"1"}, 120), (None, {"1", "2"}, 80)])
def test_weak_boxes_only_extend_a_track_when_asked_and_never_start_one(tmp_path, weak_conf, ids, rows):
    pytest.importorskip("ultralytics")
    detections, tracks = tmp_path / "detections.csv", tmp_path / "tracks.csv"
    weak = range(40, 80)  # half hidden: the detector is unsure for longer than the waiting time
    write_detections(detections, standing_player([f for f in range(120) if f not in weak])
                     + standing_player(weak, conf=0.15)
                     + [(f, "person", 0.15, 900.0, 300.0, 940.0, 400.0) for f in range(120)])  # weak only
    track_file(detections, tracks, lost_s=1.0, **({"weak_conf": weak_conf} if weak_conf else {}))
    written = read_tracks(tracks)
    # by default (off), the player gets a new track afterwards; its first box, not yet confirmed, is kept with -1
    assert {r["track_id"] for r in written if r["track_id"] != "-1"} == ids
    assert len(written) == rows   # weak boxes are written only when they extend a track
