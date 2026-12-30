"""Videos whose pixels are not square: read, measured and written again with the proportions a player shows. And the
sound of a video written again."""

import shutil
import subprocess

import cv2
import numpy as np
import pytest

from nitobad.video import Capture, VideoWriter, ffmpeg_bin, iter_frames, probe, read_frame, read_frames, shown_width

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
W, H, FPS = 320, 180, 25


@pytest.fixture
def film(tmp_path):
    """Makes a video of a white disc, stored W x H, that a player shows as a circle whatever its pixels' shape."""

    def make(sar="1/1", turned=0):
        num, den = map(int, sar.split("/"))
        # the disc is drawn round in the picture shown, then squeezed into the picture stored
        disc = f"if(lt(hypot((X-{W // 2})*{num}/{den},Y-{H // 2}),40),255,0)"
        source = f"color=black:s={W}x{H}:r={FPS}:d=0.4,format=gray,geq=lum='{disc}',setsar={sar},format=yuv420p"
        flat, out = tmp_path / "flat.mp4", tmp_path / "video.mp4"
        run = [ffmpeg_bin(), "-v", "error", "-y"]
        subprocess.run([*run, "-f", "lavfi", "-i", source, "-c:v", "libx264", str(flat)], check=True)
        subprocess.run([*run, "-display_rotation", str(turned), "-i", str(flat), "-c", "copy", str(out)], check=True)
        return out

    return make


def sides(frame):
    """Width and height of the disc."""
    ys, xs = np.nonzero(frame[..., 1] > 128)
    return np.ptp(xs) + 1, np.ptp(ys) + 1


def test_width_shown():
    assert shown_width(1920, 3, 4) == 1440
    assert shown_width(720, 16, 15) == 768
    assert shown_width(1920, 1, 1) == 1920
    assert shown_width(1920, 0, 1) == shown_width(1920, 0, 0) == 1920  # the file does not say
    assert shown_width(2704, 1520, 1521) == 2704  # what a converter's rounding leaves
    assert shown_width(853, 1, 1) == 853  # square pixels: left as it is, even or not
    assert shown_width(1919, 3, 4) % 2 == 0


@pytest.mark.parametrize("sar, width", [("1/1", 320), ("3/4", 240), ("4/3", 426)])
def test_frames_have_square_pixels(film, sar, width):
    path = film(sar)
    meta = probe(path)
    assert (meta["width"], meta["height"]) == (width, H)
    for frame in (read_frame(path, 0.1), next(iter_frames(path))):
        assert frame.shape == (H, width, 3)
        w, h = sides(frame)
        assert abs(w - h) <= 3


def test_pictures_read_in_one_go_are_those_looked_up(film, monkeypatch):
    path, times = film("3/4"), [0.0, 0.08, 0.2]
    one_by_one = [read_frame(path, t) for t in times]
    assert all((a == b).all() for a, b in zip(read_frames(path, times), one_by_one, strict=True))
    assert list(read_frames(path, [])) == []
    get = Capture.get
    monkeypatch.setattr(Capture, "get", lambda self, prop: 0.0 if prop == cv2.CAP_PROP_POS_MSEC else get(self, prop))
    assert all((a == b).all() for a, b in zip(read_frames(path, times), one_by_one, strict=True))  # no clock


def test_a_turned_video(film):
    path = film("3/4", turned=90)
    frame = read_frame(path, 0.0)
    assert frame.shape[1] == probe(path)["width"]
    w, h = sides(frame)
    assert abs(w - h) <= 4


def test_capture_reads_like_opencv(film):
    cap = Capture(film("3/4"))
    assert cap.isOpened()
    assert cap.grab()
    ok, frame = cap.retrieve()
    assert ok and frame.shape == (H, 240, 3)
    ok, frame = cap.read()
    assert ok and frame.shape == (H, 240, 3)
    while ok:
        ok, frame = cap.read()
    assert frame is None
    cap.release()
    assert not cap.isOpened()


def test_a_video_written_again_keeps_its_proportions(film, tmp_path):
    out = tmp_path / "out.mp4"
    frames = list(iter_frames(film("3/4")))
    writer = VideoWriter(out, frames[0].shape[1], frames[0].shape[0], FPS)
    for frame in frames:
        writer.write(frame)
    writer.close()
    assert (probe(out)["width"], probe(out)["height"]) == (240, H)
    w, h = sides(read_frame(out, 0.0))
    assert abs(w - h) <= 3


@pytest.mark.parametrize("sound", [0.5, 6.0, None])
def test_every_picture_is_written_whatever_the_length_of_the_sound(tmp_path, sound):
    """A sound that ended first closed ffmpeg in the middle of the writing."""
    source, out = tmp_path / "source.mp4", tmp_path / "out.mp4"
    tone = ["-f", "lavfi", "-i", f"sine=d={sound}", "-c:a", "aac"] if sound else []
    picture = ["-f", "lavfi", "-i", f"color=black:s={W}x{H}:r={FPS}:d=4"]
    subprocess.run([ffmpeg_bin(), "-v", "error", "-y", *picture, *tone, "-c:v", "libx264", str(source)], check=True)
    noise = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)  # too much for the pipe to hold
    writer = VideoWriter(out, 1280, 720, FPS, audio_from=source)
    for _ in range(4 * FPS):
        writer.write(noise)
    writer.close()
    assert len(list(iter_frames(out))) == 4 * FPS
    assert probe(out)["duration_s"] == pytest.approx(4, abs=0.1)
