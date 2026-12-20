"""The video read (detect.py), with stand-in models: the frames waiting for the camera's moves stay few when the
follower is slower than the card, rather than the whole video piling up in memory."""

import threading
import time

import cv2
import numpy as np

from nitobad import device
from nitomatch.sports.volleyball import detect as d

FRAMES = 120


class Eyes:
    """Sees nothing, at once: the card is never what waits."""

    model, pose_model, size, pose_size = "stand-in", "stand-in-pose", 160, 192
    read = 0

    def __init__(self, size):
        pass

    def look(self, frames):
        Eyes.read += len(frames)
        Follower.waiting = max(Follower.waiting, Eyes.read - Follower.placed)
        return [(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)) for _ in frames]


class Follower:
    """Slower than the card."""

    placed = waiting = 0
    lock = threading.Lock()

    def __init__(self, width, height, overlay=None):
        pass

    def add(self, frame, image, boxes=()):
        time.sleep(0.002)
        with Follower.lock:
            Follower.placed += 1

    def result(self):
        return {}


def test_the_frames_waiting_for_the_cameras_moves_stay_few(tmp_path, monkeypatch):
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (160, 90))
    rng = np.random.default_rng(0)
    for _ in range(FRAMES):
        writer.write(rng.integers(0, 255, (90, 160, 3), np.uint8))
    writer.release()
    monkeypatch.setattr(d, "_Eyes", Eyes)
    monkeypatch.setattr(d, "Follower", Follower)
    monkeypatch.setattr(d, "QUEUED", 8)
    monkeypatch.setattr(device, "current", lambda: device.Device("cpu", "CPU"))  # no PyTorch needed
    out = d.detect(video, tmp_path / "detections.npz", say=lambda _: None)
    assert Follower.placed == FRAMES  # every frame placed in the end
    assert Follower.waiting <= 8 + 2 * d.BATCH  # not the whole video
    assert len(d.read(out)["frame"]) == FRAMES
