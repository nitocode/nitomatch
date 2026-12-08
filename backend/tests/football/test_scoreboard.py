"""Step `scoreboard`: the score of a synthetic banner, found from how its digits change (no reading)."""
import json

import numpy as np
import pytest

from nitomatch.sports.football import scoreboard as sb


def banner_cells(seconds=240, rate=2.0, away=(170, 190)):
    """Cells (T, 6, 40) of a band: two rows of pitch (always moving), then the banner: the clock (cols 16-21: the
    seconds every second, the minutes every minute), the left score (cols 4-6) changing at 50 s and 130 s, the right
    one (cols 32-34) at 90 s and while the banner is away (an advert from 170 to 190 s)."""
    rng = np.random.default_rng(1)
    T = int(seconds * rate)
    times = np.arange(T) / rate
    cells = np.full((T, 6, 40), 30.0) + rng.normal(0, 0.3, (T, 6, 40))
    cells[:, :2] = rng.uniform(40, 200, (T, 2, 40))                       # the pitch
    glyphs = rng.uniform(80, 250, (6, 4, 3))                              # a picture per digit value
    for k, t in enumerate(times):
        cells[k, 2:, 18:22] = 60 + 40 * ((int(t) * 7 + np.arange(16).reshape(4, 4)) % 5)   # seconds
        cells[k, 2:, 16] = 60 + 30 * (int(t // 60) % 4)                                      # minutes
        cells[k, 2:, 4:7] = glyphs[int(t >= 50) + int(t >= 130)]
        cells[k, 2:, 32:35] = glyphs[3 + int(t >= 90) + int(t >= 180)]
    gap = (times >= away[0]) & (times < away[1])
    cells[gap, 2:] = rng.uniform(0, 255, (int(gap.sum()), 4, 40))         # the advert
    return np.clip(cells, 0, 255).astype(np.uint8)


def test_the_digits_and_their_changes_are_found():
    sides, gaps = sb.find_sides(banner_cells(), clock_cells=(16, 2, 21, 5))
    assert len(gaps) == 1 and abs(gaps[0][0] - 170) <= 1 and abs(gaps[0][1] - 190) <= 1
    assert len(sides) == 2 and sides[0].box[0] < sides[1].box[0]
    left, right = sides
    assert len(left.changes) == 2 and all(abs(a - b) <= 1.5 for a, b in zip(left.changes, [50, 130]))
    # the goal scored during the advert is counted when the banner comes back
    assert len(right.changes) == 2 and abs(right.changes[0] - 90) <= 1.5 and abs(right.changes[1] - 190) <= 1.5


def test_no_banner_no_score():
    rng = np.random.default_rng(2)
    sides, _ = sb.find_sides(rng.uniform(0, 255, (400, 6, 40)).astype(np.uint8))
    assert sides == []


def test_a_steady_pace_is_a_clock_not_goals():
    assert sb.periodic([60.0 * k for k in range(1, 9)])
    assert not sb.periodic([50, 230, 330, 400, 480, 1430, 2045, 2445])


def score_video(path, seconds=160, fps=10.0, goals_left=(40, 100), goals_right=(70,)):
    """A small video of a complex: a pitch with people moving, a banner with the clock and the score."""
    import cv2
    rng = np.random.default_rng(3)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 180))
    for k in range(int(seconds * fps)):
        t = k / fps
        image = np.full((180, 320, 3), (40, 140, 40), np.uint8)
        for _ in range(6):
            x, y = rng.integers(10, 300), rng.integers(10, 110)
            cv2.rectangle(image, (int(x), int(y)), (int(x) + 8, int(y) + 20), (230, 230, 230), -1)
        cv2.rectangle(image, (0, 140), (320, 180), (20, 20, 20), -1)
        clock = int(600 + t)
        cv2.putText(image, f"{clock // 60:02d}:{clock % 60:02d}", (115, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
        for x, goals in ((30, goals_left), (270, goals_right)):
            cv2.putText(image, str(sum(t >= g for g in goals)), (x, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2)
        writer.write(image)
    writer.release()
    return path


def test_the_score_of_a_video(tmp_path):
    video = score_video(tmp_path / "cam1.avi")
    board = sb.read(video)
    assert board.found and board.score == [2, 1]
    left, right = board.sides
    assert all(abs(a - b) <= 2 for a, b in zip(left.changes, [40, 100])) and abs(right.changes[0] - 70) <= 2
    out = sb.write(tmp_path / "run" / "scoreboard.json", board, video, "cam1")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["found"] and data["camera"] == "cam1" and data["score"] == [2, 1]
    later = sb.load(out, offset_s=5.0)   # in match time: the camera's offset added
    assert abs(later["sides"][0]["changes"][0] - left.changes[0] - 5.0) < 1e-6


def test_a_video_without_banner(tmp_path):
    import cv2
    path = tmp_path / "plain.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 90))
    rng = np.random.default_rng(4)
    for _ in range(400):
        writer.write(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8))
    writer.release()
    board = sb.read(path)
    assert not board.found and board.score == []
    out = sb.write(tmp_path / "scoreboard.json", board, path)
    assert sb.load(out) is None


@pytest.mark.parametrize("seconds, places", [(800, [60.0, 0.0, 300.0, 400.0, 200.0]), (120, [60.0, 0.0, 30.0])])
def test_where_nothing_ticks_the_clock_is_looked_for_briefly(tmp_path, monkeypatch, seconds, places):
    """No banner: a short look at each place of the video, never the full window, never the same place twice (the
    middle of a two-minute video is its 60th second)."""
    import cv2

    from nitomatch.sports.football import sync
    path = tmp_path / "plain.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 1.0, (64, 36))
    for _ in range(seconds):
        writer.write(np.zeros((36, 64, 3), np.uint8))
    writer.release()
    looks = []
    monkeypatch.setattr(sync, "find_clock", lambda video, start, window: looks.append((start, window)))
    assert not sb.read(path).found
    assert [start for start, _ in looks] == places and all(window == sb.PROBE_S for _, window in looks)


def test_the_camera_showing_the_score_is_found(tmp_path):
    """A phone without banner first, the complex's camera second: the score is read on the second."""
    import cv2

    from nitomatch.sports.football.cli import main
    phone = tmp_path / "phone.avi"
    writer = cv2.VideoWriter(str(phone), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 90))
    rng = np.random.default_rng(7)
    for _ in range(300):
        writer.write(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8))
    writer.release()
    score_video(tmp_path / "complex.avi")
    sheet = tmp_path / "match.yaml"
    sheet.write_text("cameras:\n  - {id: phone, file: phone.avi}\n  - {id: complex, file: complex.avi, offset_s: 2}\n"
                     "teams:\n  - {id: A, name: Blancs, colour: white}\n  - {id: B, name: Autres}\n", encoding="utf-8")
    main(["scoreboard", "--match", str(sheet), "-o", str(tmp_path / "scoreboard.json")])
    data = json.loads((tmp_path / "scoreboard.json").read_text(encoding="utf-8"))
    assert data["found"] and data["camera"] == "complex" and data["score"] == [2, 1]
