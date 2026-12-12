import sys
import types
from pathlib import Path

import numpy as np
import pytest

from nitomatch.sports.football.check import ERROR, WARN, advice, assess, estimate_minutes, report
from nitomatch.sports.football.hardware import PROFILES, pick_profile
from nitomatch.sports.football.video import (
    SDR_FILTERS,
    concat_list,
    parse_probe,
    pieces,
    prepare_command,
    video_kbps,
)


def probe_json(
    width=1280, height=720, fps="25/1", avg="25/1", bitrate=1_930_000, audio=False, codec="h264", transfer=None
):
    streams = [
        {
            "codec_type": "video",
            "codec_name": codec,
            "width": width,
            "height": height,
            "r_frame_rate": fps,
            "avg_frame_rate": avg,
            **({"color_transfer": transfer} if transfer else {}),
        }
    ]
    if audio:
        streams.append({"codec_type": "audio", "codec_name": "aac"})
    return {"streams": streams, "format": {"duration": "300.0", "size": "72393417", "bit_rate": str(bitrate)}}


def levels(info):
    return {level for level, _ in assess(info)}


def test_parse_probe_reads_the_useful_facts():
    info = parse_probe(probe_json(audio=True))
    assert info["width"] == 1280 and info["fps"] == 25 and info["has_audio"]
    assert info["duration"] == 300 and info["bitrate"] == 1_930_000


def test_test_clips_are_usable_but_have_no_sound():
    # The two 5-minute test clips: 720p, 25 fps, ~2 Mbit/s, no audio track
    found = assess(parse_probe(probe_json()))
    assert ERROR not in {level for level, _ in found}
    assert any(level == WARN and "no sound" in message for level, message in found)


def test_too_small_or_too_slow_is_an_error():
    assert ERROR in levels(parse_probe(probe_json(width=854, height=480)))
    assert ERROR in levels(parse_probe(probe_json(fps="15/1", avg="15/1")))


def test_heavy_action_camera_file_suggests_a_working_copy():
    # GoPro 4K50 at 100 Mbit/s: ~37 GB per match
    found = assess(
        parse_probe(
            probe_json(width=3840, height=2160, fps="50/1", avg="50/1", bitrate=100_000_000, audio=True, codec="hevc")
        )
    )
    messages = " ".join(m for _, m in found)
    assert "prepare" in messages and "GB per 50-minute match" in messages


def test_variable_frame_rate_is_flagged():
    found = assess(parse_probe(probe_json(fps="30/1", avg="29.2/1", audio=True)))
    assert any("variable frame rate" in m for _, m in found)


def test_frame_times_that_slip_are_flagged():
    # a phone: 60 frames a second, 59.98 on average (786400/13111) over 262 s: five frames off at the end
    phone = parse_probe(probe_json(fps="60/1", avg="786400/13111", audio=True))
    assert phone["duration"] == 300 and abs(phone["avg_fps"] - 59.98) < 0.001
    found = assess(phone)
    assert any(level == WARN and "prepare --fps 60" in m and "6 frames off" in m for level, m in found)
    assert not any("variable frame rate" in m for _, m in found)
    assert advice(phone)["verdict"] == WARN
    # the usual 29.97 written two ways: nothing slips
    steady = parse_probe(probe_json(fps="30000/1001", avg="30000/1001", audio=True))
    assert WARN not in levels(steady) and advice(steady)["verdict"] != WARN


def test_a_picture_in_high_dynamic_range_is_flagged():
    for transfer in ("arib-std-b67", "smpte2084"):  # HLG (a phone, Dolby Vision over HLG), PQ
        phone = parse_probe(probe_json(codec="hevc", transfer=transfer, audio=True))
        assert phone["hdr"]
        assert any(level == WARN and "prepare" in m and "HDR" in m for level, m in assess(phone))
        assert any(i["level"] == WARN and "HDR" in i["title"] for i in advice(phone)["items"])
    plain = parse_probe(probe_json(transfer="bt709", audio=True))
    assert not plain["hdr"] and WARN not in levels(plain)
    assert not parse_probe(probe_json(audio=True))["hdr"]  # nothing said: an ordinary picture


def test_report_estimates_detection_time():
    minutes = estimate_minutes(300, 25)
    assert minutes["gpu"] < minutes["cpu"]
    assert "detection time" in report("clip.mp4", parse_probe(probe_json()))


def test_prepare_command_never_upscales_and_keeps_sound_by_default():
    cmd = prepare_command(Path("in.mp4"), Path("out.mp4"), height=1080, fps=25)
    vf = cmd[cmd.index("-vf") + 1]
    assert "min(1080,ih)" in vf and "fps=25" in vf
    assert cmd[cmd.index("-g") + 1] == "25" and "-an" not in cmd
    assert cmd[-1] == "out.mp4"


def test_prepare_command_options():
    cmd = prepare_command(
        Path("in.mp4"),
        Path("out.mp4"),
        height=None,
        audio=False,
        gpu=True,
        encoder="h264_nvenc",
        start=600,
        duration=300,
        keyint=50,
    )
    assert "-vf" not in cmd and "-an" in cmd and "h264_nvenc" in cmd
    assert cmd[cmd.index("-ss") + 1] == "600" and cmd[cmd.index("-t") + 1] == "300"
    assert cmd[cmd.index("-g") + 1] == "50"


def test_prepare_command_brings_a_picture_in_high_dynamic_range_back_to_ordinary_colours():
    cmd = prepare_command(Path("in.mov"), Path("out.mp4"), height=None, fps=60, sdr=True)
    filters = cmd[cmd.index("-vf") + 1]
    assert filters == f"fps=60,{SDR_FILTERS}"  # on the frames kept; nothing else changes
    assert "tonemap" in filters and "p=bt709" in filters and filters.endswith("format=yuv420p")
    smaller = prepare_command(Path("in.mov"), Path("out.mp4"), height=1080, sdr=True)
    assert smaller[smaller.index("-vf") + 1].startswith("scale=")  # converted at the size kept (quicker)
    assert "tonemap" not in " ".join(prepare_command(Path("in.mp4"), Path("out.mp4"), height=1080, fps=25))


def test_the_chapters_of_a_recording_come_in_name_order(tmp_path):
    for name in ("GH020005.MP4", "GH010005.MP4", "GH030005.mp4", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in pieces(tmp_path)] == ["GH010005.MP4", "GH020005.MP4", "GH030005.mp4"]
    alone = tmp_path / "GH020005.MP4"
    assert pieces(alone) == [alone] and pieces([alone, tmp_path / "GH010005.MP4"])[0] == alone  # the order given
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no video"):
        pieces(empty)


def test_the_list_of_pieces_says_how_long_each_picture_lasts():
    text = concat_list([Path("a b/it's.mp4"), Path("c.mp4")], [1060.8, None])
    lines = text.splitlines()
    assert lines[0] == "ffconcat version 1.0"
    assert lines[1].startswith("file '") and lines[1].endswith("a b/it'\\''s.mp4'")  # the quote is escaped
    assert lines[2] == "duration 1060.800000"  # the next piece starts right after the last frame
    assert lines[3].endswith("/c.mp4'") and len(lines) == 4  # unknown: left to ffmpeg


def test_the_bitrate_asked_fits_the_weight():
    kbps = video_kbps(2.0, 3928.0)  # 65 minutes in 2 GB
    assert 3800 < kbps < 4000
    assert (kbps + 96) * 1000 / 8 * 3928.0 < 2.0e9  # picture and sound together stay under it
    assert video_kbps(2.0, 1964.0) > 2 * kbps  # half as long: twice the picture bitrate (the sound stays)
    with pytest.raises(ValueError):
        video_kbps(2.0, 0.0)


def test_prepare_command_joins_the_pieces_frame_for_frame_at_a_given_weight():
    cmd = prepare_command(Path("list.txt"), Path("out.mp4"), height=None, joined=True, kbps=3900, keyint=60)
    assert cmd[cmd.index("-i") - 4 : cmd.index("-i")] == ["-f", "concat", "-safe", "0"]
    assert cmd[cmd.index("-fps_mode") + 1] == "passthrough"  # no frame added, none dropped
    assert cmd[cmd.index("-map") + 1] == "0:v:0" and "0:a:0?" in cmd  # not the data tracks of a GoPro
    assert cmd[cmd.index("-b:v") + 1] == "3900k" and "-crf" not in cmd and cmd[cmd.index("-preset") + 1] == "slow"
    assert cmd[cmd.index("-g") + 1] == "120"  # a key frame every two seconds
    assert "-vf" not in cmd  # the picture keeps its size


def test_detect_goes_on_from_one_piece_to_the_next(tmp_path, monkeypatch):
    """A recording in two pieces of 5 and 7 frames: the frames are numbered 0 to 11, as in the joined copy."""
    import cv2

    from nitomatch.sports.football import detect as module

    for name, count in (("b_2.avi", 7), ("a_1.avi", 5)):
        writer = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        for _ in range(count):
            writer.write(np.zeros((48, 64, 3), np.uint8))
        writer.release()

    class Boxes:
        def __init__(self, n):
            self.xyxy = np.array([[n, 1.0, n + 10.0, 21.0]])
            self.cls = types.SimpleNamespace(int=lambda: np.array([module.PERSON]))
            self.conf = np.array([0.9])

    class Detector:
        def __init__(self, model):
            pass

        def predict(self, source, vid_stride=1, **_):
            for n in range(0, module.frame_count(Path(source)), vid_stride):
                yield types.SimpleNamespace(boxes=Boxes(float(n)))

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Detector))
    out = module.detect(tmp_path, tmp_path / "detections.csv")
    rows = [line.split(",") for line in out.read_text().splitlines()[1:]]
    assert [int(r[0]) for r in rows] == list(range(12))
    assert [float(r[1]) for r in rows] == [round(n / 10.0, 3) for n in range(12)]
    assert [float(r[4]) for r in rows] == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6]  # each piece read from its start


def test_profile_follows_the_gpu():
    assert pick_profile(False, None) is PROFILES["cpu"]
    assert pick_profile(True, 4.0) is PROFILES["gpu-small"]  # GTX 1050 Ti
    assert pick_profile(True, 8.0) is PROFILES["gpu"]  # RTX 4060 laptop
    assert PROFILES["cpu"].stride == 2 and not PROFILES["cpu"].half
