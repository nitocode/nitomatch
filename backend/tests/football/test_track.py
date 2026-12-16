"""Tracking from detections.csv: our ByteTrack (bytetrack.py), and a stand-in tracker for what follow() does with it."""

import csv
from pathlib import Path

import numpy as np
import pytest

from nitomatch.sports.football.bytetrack import ByteTracker
from nitomatch.sports.football.track import DETECTION_FIELDS, follow, read_detections, track_file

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

    def update(self, rows):
        rows = np.asarray(rows, float).reshape(-1, 5)
        self.calls.append(len(rows))
        keep = np.flatnonzero(rows[:, 4] >= 0.5)
        return np.array([[*rows[i, :4], 100 + i, rows[i, 4], 0, i] for i in keep]).reshape(-1, 8)


def test_a_track_counts_from_its_second_box_and_follows_a_walking_player():
    tracker = ByteTracker(keep_conf=0.25, weak_conf=0.25, lost_frames=30)
    assert len(tracker.update([[100, 100, 140, 200, 0.9]])) == 1  # the very first frame starts tracks at once
    tracker.update([[0, 0, 1, 1, 0.0]])  # nothing seen
    for step in range(1, 10):
        rows = tracker.update([[100 + 5 * step, 100, 140 + 5 * step, 200, 0.9], [500, 100, 540, 200, 0.9]])
    ids = {int(r[4]) for r in rows}
    assert len(ids) == 2 and 1 in ids  # the walking player keeps id 1, the other one got a track
    walking = next(r for r in rows if r[4] == 1)
    assert abs(walking[0] - 145) < 3 and walking[7] == 0  # where the last box is, and which box it was
    assert not len(tracker.update(np.zeros((0, 5))))  # nobody seen: no row, the tracks wait
    assert len(tracker.lost_stracks) == 2 and all(t.mean.shape == (8,) for t in tracker.lost_stracks)


def test_read_detections_finds_the_frame_rate_and_the_stride(tmp_path):
    path = tmp_path / "detections.csv"
    write_detections(
        path, [(0, "person", 0.9, 1, 2, 3, 4), (4, "person", 0.9, 1, 2, 3, 4), (250, "ball", 0.3, 5, 6, 7, 8)], stride=2
    )  # frame 2 had no box at all
    frames, fps, stride = read_detections(path)
    assert fps == pytest.approx(FPS) and stride == 2 and set(frames) == {0, 4, 250}


def test_every_analysed_frame_goes_through_the_tracker_even_without_boxes(tmp_path):
    tracker = StandIn()
    frames = {0: [(0.0, "person", 0.9, 1, 1, 2, 3)], 6: [(0.24, "person", 0.9, 1, 1, 2, 3)]}
    follow(frames, stride=2, lost_frames=10, tracker=tracker)
    assert tracker.calls == [1, 0, 0, 1]  # frames 0, 2, 4, 6: the waiting time of a hidden player runs on


def test_the_ball_and_people_not_followed_are_kept_with_no_track_id(tmp_path):
    detections, tracks = tmp_path / "detections.csv", tmp_path / "tracks.csv"
    write_detections(
        detections,
        [
            (0, "person", 0.9, 10, 10, 30, 70),  # followed by the stand-in
            (0, "ball", 0.3, 50, 50, 56, 56),  # never tracked: kept as it is
            (0, "person", 0.3, 80, 10, 100, 70),  # not followed, strong enough: kept with -1
            (0, "person", 0.15, 120, 10, 140, 70),  # not followed, weak: only useful to the tracker
            (0, "ball", 0.12, 60, 60, 66, 66),  # weak ball: left out
        ],
    )
    done = track_file(detections, tracks, tracker=StandIn())
    rows = read_tracks(tracks)
    assert [(r["track_id"], r["kind"], r["x1"]) for r in rows] == [
        ("100", "person", "10.0"),
        ("-1", "ball", "50.0"),
        ("-1", "person", "80.0"),
    ]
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
    detections = tmp_path / "detections.csv"
    hidden = range(50, 100)  # 2 s at 25 fps, then back where they were
    write_detections(
        detections,
        standing_player([f for f in range(150) if f not in hidden])
        + [(f, "person", 0.9, 900.0, 300.0, 940.0, 400.0) for f in range(150)],
    )  # someone else
    done = track_file(detections, tmp_path / "tracks.csv", lost_s=lost_s)
    assert done["tracks"] == tracks + 1


@pytest.mark.parametrize("weak_conf, ids, rows", [(0.1, {"1"}, 120), (None, {"1", "2"}, 80)])
def test_weak_boxes_only_extend_a_track_when_asked_and_never_start_one(tmp_path, weak_conf, ids, rows):
    detections, tracks = tmp_path / "detections.csv", tmp_path / "tracks.csv"
    weak = range(40, 80)  # half hidden: the detector is unsure for longer than the waiting time
    write_detections(
        detections,
        standing_player([f for f in range(120) if f not in weak])
        + standing_player(weak, conf=0.15)
        + [(f, "person", 0.15, 900.0, 300.0, 940.0, 400.0) for f in range(120)],
    )  # weak only
    track_file(detections, tracks, lost_s=1.0, **({"weak_conf": weak_conf} if weak_conf else {}))
    written = read_tracks(tracks)
    # by default (off), the player gets a new track afterwards; its first box, not yet confirmed, is kept with -1
    assert {r["track_id"] for r in written if r["track_id"] != "-1"} == ids
    assert len(written) == rows  # weak boxes are written only when they extend a track
