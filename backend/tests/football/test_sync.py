import numpy as np

from nitomatch.sports.football.sync import find_offset


def clap_track(rate, length_s, claps):
    rng = np.random.default_rng(0)
    track = rng.normal(0, 0.01, int(rate * length_s)).astype(np.float32)
    for t in claps:
        i = int(t * rate)
        track[i:i + rate // 50] += 0.8
    return track


def test_offset_when_second_camera_started_later():
    rate = 8000
    # Same claps; camera B started 2.4 s after A, so each clap happens 2.4 s earlier in B's own timeline
    a = clap_track(rate, 30, [5.0, 9.3, 17.1])
    b = clap_track(rate, 30, [2.6, 6.9, 14.7])
    assert abs(find_offset(a, b, rate) - 2.4) < 0.02


def test_offset_when_second_camera_started_earlier():
    rate = 8000
    a = clap_track(rate, 30, [3.0, 8.0, 12.5])
    b = clap_track(rate, 30, [4.5, 9.5, 14.0])
    assert abs(find_offset(a, b, rate) + 1.5) < 0.02


def test_the_sound_of_a_whole_match_lines_up_two_cameras_started_minutes_apart():
    """No clap: kicks all along the match. Camera B was started 183.4 s before camera A and stopped after it."""
    from nitomatch.sports.football.sync import sound_offset
    rate = 2000
    rng = np.random.default_rng(1)
    kicks = np.sort(rng.uniform(0, 1500, 900))                        # seconds of camera B
    b = clap_track(rate, 1500, kicks)
    a = clap_track(rate, 1200, [t - 183.4 for t in kicks if 183.4 <= t < 1383.4])
    found = sound_offset(a, b, rate)
    assert found.sure and abs(found.offset_s + 183.4) < 0.02 and found.agreeing >= 3
    back = sound_offset(b, a, rate)
    assert back.sure and abs(back.offset_s - 183.4) < 0.02            # the other way round
    other = clap_track(rate, 1200, np.sort(rng.uniform(0, 1200, 700)))   # another match: nothing in common
    assert not sound_offset(other, b, rate).sure


def clock_video(path, clock_start_s: float, seconds: float = 30.0, fps: float = 25.0, advert_s: float = 0.0):
    """A small video: things moving on a green pitch, and a score banner with a clock (MM:SS) at the bottom;
    advert_s seconds of advert first (busy pictures, no clock)."""
    import cv2
    rng = np.random.default_rng(int(clock_start_s * 100))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 180))
    for k in range(int(seconds * fps)):
        t = k / fps
        if t < advert_s:
            writer.write(rng.integers(0, 255, (180, 320, 3), dtype=np.uint8))
            continue
        image = np.full((180, 320, 3), (40, 140, 40), np.uint8)
        for _ in range(6):   # players running around
            x, y = rng.integers(10, 300), rng.integers(10, 140)
            cv2.rectangle(image, (int(x), int(y)), (int(x) + 8, int(y) + 20), (230, 230, 230), -1)
        cv2.rectangle(image, (0, 155), (320, 180), (20, 20, 20), -1)   # the banner
        shown = int(clock_start_s + t)
        cv2.putText(image, f"{shown // 60:02d}:{shown % 60:02d}", (130, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
        writer.write(image)
    writer.release()
    return path


def test_the_clock_on_the_video_gives_the_offset(tmp_path):
    from nitomatch.sports.football.sync import clock_offset, find_clock
    # camera B started 7.36 s after camera A: its clock shows A's clock + 7.36 s at the same video time
    a = clock_video(tmp_path / "a.avi", 100.0)
    b = clock_video(tmp_path / "b.avi", 107.36)
    clock = find_clock(a, window_s=30)
    assert clock is not None and 150 <= clock.box[1] and len(clock.ticks) >= 25
    found = clock_offset(a, b, window_s=30)
    assert found is not None and abs(found.offset_s - 7.36) <= 0.05 and found.score > 0.9


def test_an_advert_first_the_clock_is_found_further_in(tmp_path):
    """Camera B's video starts with 25 s of advert: no clock at its start, the sync looks further."""
    from nitomatch.sports.football.sync import SURE_MARGIN, clock_offset, clock_offset_anywhere
    a = clock_video(tmp_path / "a.avi", 100.0, seconds=70)
    b = clock_video(tmp_path / "b.avi", 107.36, seconds=70, advert_s=25)
    first = clock_offset(a, b, window_s=30)
    assert first is None or first.margin < SURE_MARGIN
    said = []
    found = clock_offset_anywhere(a, b, window_s=30, log=said.append)
    assert found is not None and abs(found.offset_s - 7.36) <= 0.05 and found.margin >= SURE_MARGIN
    assert said[0].startswith("clock from 0 s") and len(said) >= 2


def test_no_clock_no_offset(tmp_path):
    import cv2
    from nitomatch.sports.football.sync import clock_offset
    writer = cv2.VideoWriter(str(tmp_path / "plain.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 90))
    rng = np.random.default_rng(0)
    for _ in range(25 * 15):
        writer.write(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8))
    writer.release()
    assert clock_offset(tmp_path / "plain.avi", tmp_path / "plain.avi", window_s=15) is None
