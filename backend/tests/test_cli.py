"""Command line (nitobad/cli.py): options, questions and settings. No model, no graphics card."""

import io

import cv2
import numpy as np
import pytest

from nitobad import cli

CORNERS = "200,440;440,440;380,120;260,120"


@pytest.fixture
def video(tmp_path):
    """Three seconds of a grey court-less picture: enough to be probed and read."""
    path = tmp_path / "match.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for _ in range(90):
        writer.write(np.full((480, 640, 3), 90, np.uint8))
    writer.release()
    return path


def console(*answers):
    """An interactive console that reads these answers and records what it writes."""
    written, pending = [], list(answers)
    c = cli.Console(True, read=lambda _prompt: pending.pop(0), write=written.append)
    c.written, c.pending = written, pending
    return c


def args(*argv):
    return cli.parser().parse_args([str(a) for a in argv])


def test_corners_and_scores_are_parsed():
    assert cli.parse_corners("1,2; 3,4;5.5,6;7,8;") == [[1, 2], [3, 4], [5.5, 6], [7, 8]]
    assert cli.parse_score("21-15") == [21, 15] and cli.parse_score("3 : 2") == [3, 2]
    assert cli.parse_names(" Ana, Ben ,,") == ["Ana", "Ben"]
    for bad in ("1,2;3,4", "a,b;c,d;e,f;g,h", "1;2;3;4"):
        with pytest.raises(ValueError):
            cli.parse_corners(bad)
    with pytest.raises(ValueError):
        cli.parse_score("21")


def test_a_question_is_asked_again_until_the_answer_is_valid():
    c = console("", "maybe", "s")
    assert c.choose("Singles or doubles", ["singles", "doubles"], "doubles") == "doubles"
    assert c.choose("Singles or doubles", ["singles", "doubles"], "doubles") == "singles"
    assert any("choose one of" in line for line in c.written)


def test_without_a_terminal_defaults_are_taken_and_a_missing_answer_names_its_option():
    quiet = cli.Console(False, read=lambda _p: pytest.fail("nothing must be asked"))
    assert quiet.choose("Language", ["en", "fr"], "en") == "en"
    assert quiet.confirm("Go on") is True
    with pytest.raises(cli.Stop, match="--corners"):
        quiet.ask("Corners", None, cli.parse_corners, "--corners")


def test_everything_given_on_the_command_line_asks_nothing(video, tmp_path):
    out = tmp_path / "results"
    a = args(
        video,
        "--mode",
        "singles",
        "--corners",
        CORNERS,
        "--names",
        "Ana,Ben,Extra",
        "--lang",
        "fr",
        "--init-time",
        1,
        "--start",
        0.5,
        "--end",
        2.5,
        "--final-score",
        "21-18",
        "--no-shuttle",
        "--out",
        out,
        "--yes",
    )
    quiet = cli.Console(False, read=lambda _p: pytest.fail("nothing must be asked"), write=lambda _l: None)
    found, folder, settings, corners = cli.collect(a, quiet)
    assert found == video and folder == out and (out / "court_check.jpg").is_file()
    assert corners == cli.parse_corners(CORNERS)
    assert settings["mode"] == "singles" and settings["player_names"] == ["Ana", "Ben"]
    assert settings["hud"] == {"lang": "fr", "show_skeleton": False}
    assert settings["trim"] == [0.5, 2.5] and settings["score_final"] == [21, 18]
    assert settings["shuttle"] is False and settings["init_time"] == 1


def test_check_court_writes_a_preview_in_a_unicode_folder(video, tmp_path, monkeypatch):
    # Reproduce the Windows filename failure even on Linux CI.
    monkeypatch.setattr(cv2, "imwrite", lambda *args, **kwargs: False)
    out = tmp_path / "Résultats 羽球"
    assert cli.main([str(video), "--corners", CORNERS, "--out", str(out), "--check-court", "--yes"]) == 0
    data = (out / "court_check.jpg").read_bytes()
    assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape == (480, 640, 3)


def test_check_court_reports_a_failed_write(video, tmp_path, capsys):
    (tmp_path / "court_check.jpg").mkdir()  # a directory where the file should go
    assert cli.main([str(video), "--corners", CORNERS, "--out", str(tmp_path), "--check-court", "--yes"]) == 2
    error = capsys.readouterr().err
    assert "court_check.jpg" in error and str(tmp_path) not in error


def test_the_rest_is_asked_and_corners_can_be_typed(video):
    c = console("doubles", "0", CORNERS, "yes", "Ana, Ben, Cleo, Dan", "")
    found, folder, settings, _ = cli.collect(args(video, "--no-window"), c)
    assert not c.pending
    assert folder == video.with_name("match-nitomatch") and (folder / "court_frame.jpg").is_file()
    assert settings["mode"] == "doubles" and settings["player_names"] == ["Ana", "Ben", "Cleo", "Dan"]
    assert settings["hud"]["lang"] == "en" and settings["trim"] is None and settings["shuttle"] is True


def test_what_cannot_work_stops_with_a_reason(video, tmp_path):
    quiet = cli.Console(False, write=lambda _l: None)
    with pytest.raises(cli.Stop, match="video argument"):
        cli.collect(args("--yes"), quiet)
    with pytest.raises(cli.Stop, match="--corners"):
        cli.collect(args(video, "--yes"), quiet)
    with pytest.raises(cli.Stop, match="one second"):
        cli.collect(args(video, "--corners", CORNERS, "--start", 2, "--end", 2.5, "--yes"), quiet)
    text = tmp_path / "notes.txt"
    text.write_text("not a video")
    with pytest.raises(cli.Stop, match="Is it a video"):
        cli.collect(args(text, "--yes"), quiet)


def test_progress_prints_each_stage_once_per_ten_percent_when_not_on_a_terminal():
    stream = io.StringIO()
    progress = cli.Progress(stream)
    for k in range(101):
        progress("detect", k / 100)
    progress("render", 1.0)
    progress.close()
    lines = stream.getvalue().splitlines()
    assert len(lines) == 12 and "Players" in lines[0] and "HUD video" in lines[-1] and "100 %" in lines[-1]
