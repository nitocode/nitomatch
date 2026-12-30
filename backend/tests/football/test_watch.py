"""The light copy of a video made to be watched on a web page (sports/football/watch.py)."""

import shutil
import subprocess

import pytest

from nitomatch.sports.football import watch
from nitomatch.sports.football.video import SDR_FILTERS, probe

PHONE = {
    "codec": "hevc", "width": 3840, "height": 2160, "fps": 60.0, "avg_fps": 59.97, "bitrate": 60_000_000,
    "duration": 5400.0, "hdr": False,
}  # fmt: skip
LIGHT = {**PHONE, "codec": "h264", "width": 1920, "height": 1080, "fps": 25.0, "avg_fps": 25.0, "bitrate": 5_000_000}


def test_only_a_video_a_browser_struggles_with_is_copied():
    assert watch.needed(PHONE)
    assert not watch.needed(LIGHT)
    assert watch.needed({**LIGHT, "codec": "hevc"})
    assert watch.needed({**LIGHT, "bitrate": 45_000_000})  # an action camera in 1080p
    assert watch.needed({**LIGHT, "avg_fps": 60.0})
    assert watch.needed({**LIGHT, "hdr": True})
    # what is not known (no ffprobe) is copied: a copy for nothing costs less than a video that stutters
    assert watch.needed({**LIGHT, "codec": None})


def test_the_copy_keeps_a_whole_share_of_the_frames():
    assert [watch.rate(f) for f in (59.97, 60, 120, 50, 100, 25, 29.97, 24, 0)] == [
        30.0, 30.0, 30.0, 25.0, 25.0, 25, 29.97, 24, 30.0,
    ]  # fmt: skip


def test_a_long_match_stays_under_what_one_transfer_takes():
    assert watch.bitrate(600) == watch.KBPS
    for seconds in (5400, 7200, 4 * 3600):
        size = (watch.bitrate(seconds) + watch.AUDIO_KBPS) * 1000 * seconds / 8
        assert size <= watch.MAX_BYTES


def test_an_nvidia_card_does_everything_and_the_processor_is_the_last_way():
    ways = watch.commands("a.mov", "b.mp4", PHONE, "ffmpeg", "h264_nvenc")
    assert len(ways) == 3
    assert "scale_cuda" in " ".join(ways[0]) and "-pix_fmt" not in ways[0]
    assert "-hwaccel_output_format" not in ways[1] and "-hwaccel" in ways[1] and "h264_nvenc" in ways[1]
    assert "-hwaccel" not in ways[2]
    (alone,) = watch.commands("a.mov", "b.mp4", PHONE, "ffmpeg", "libx264")
    assert "-hwaccel" not in alone and "libx264" in alone
    for way in (*ways, alone):
        assert way[way.index("-g") + 1] == "30"  # a key frame a second: a jump is quick


def test_a_picture_in_high_dynamic_range_comes_back_to_ordinary_colours():
    for way in watch.commands("a.mov", "b.mp4", {**PHONE, "hdr": True}, "ffmpeg", "h264_nvenc", sdr=True):
        filters = way[way.index("-vf") + 1]
        assert filters.endswith(SDR_FILTERS)
        assert way[way.index("-pix_fmt") + 1] == "yuv420p"


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg and ffprobe")
def test_the_copy_is_light_and_lasts_as_long_as_the_video(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "hardware_encoder", lambda _ffmpeg: "libx264")
    source, copy = tmp_path / "a.mp4", tmp_path / "b.mp4"
    make = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=60:d=3"]
    subprocess.run([*make, "-f", "lavfi", "-i", "sine=d=3", "-c:v", "libx264", "-c:a", "aac", str(source)], check=True)
    assert watch.make(source, copy) == copy
    facts = probe(copy)
    assert (facts["codec"], facts["height"], facts["avg_fps"], facts["has_audio"]) == ("h264", 720, 30.0, True)
    assert facts["duration"] == pytest.approx(3.0, abs=0.1)
    # made once, it needs no copy of its own
    assert watch.make(copy, tmp_path / "c.mp4") is None
