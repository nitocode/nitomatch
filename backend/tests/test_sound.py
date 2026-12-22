"""Shots heard on the sound track (nitobad/sound.py), and where they put the shots that were not seen."""

import shutil
import wave

import numpy as np
import pytest

from nitobad.events import EventAnalyzer, Hit
from nitobad.sound import RATE, Heard, sharp_sounds
from nitobad.takes import Takes

SHOTS = np.arange(2.0, 40.0, 1.1)


def write_wav(path, times, seconds=45, level=0.3):
    """A hall: a hum, a little noise, and a sharp click at each time."""
    rng = np.random.default_rng(0)
    t = np.arange(seconds * RATE) / RATE
    x = 0.2 * np.sin(2 * np.pi * 200 * t) + rng.normal(0, 0.002, len(t))
    click = level * np.exp(-np.arange(400) / 80) * rng.normal(0, 1, 400)
    for s in times:
        i = int(s * RATE)
        x[i : i + 400] += click
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_sharp_sounds_of_a_sound_track(tmp_path):
    write_wav(tmp_path / "hall.wav", SHOTS)
    times, db = sharp_sounds(tmp_path / "hall.wav", tmp_path / "sounds.npz")
    assert len(times) == len(SHOTS) and np.abs(times - SHOTS).max() < 0.02 and db.min() > 15
    kept, _ = sharp_sounds(tmp_path / "gone.wav", tmp_path / "sounds.npz")  # from the cache
    assert (kept == times).all()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_video_without_sound_says_nothing(tmp_path):
    (tmp_path / "mute.mp4").write_bytes(b"not a video")
    times, db = sharp_sounds(tmp_path / "mute.mp4")
    assert len(times) == len(db) == 0


def test_the_shots_seen_tell_the_delay_of_the_sound():
    rng = np.random.default_rng(1)
    others = rng.uniform(0, 42, 20)
    times = np.sort(np.concatenate([SHOTS[::2] + 0.12, others]))  # half of the shots are heard
    heard = Heard.trusted((times, np.full(len(times), 20.0)), SHOTS)
    assert heard.delay == pytest.approx(0.12, abs=0.03) and heard.share >= 0.5
    assert np.abs(heard.times - SHOTS[2]).min() < 0.03


def test_sounds_that_do_not_go_with_the_shots_are_not_used():
    rng = np.random.default_rng(2)
    noise = np.sort(rng.uniform(0, 42, 40))
    assert Heard.trusted((noise, np.full(40, 20.0)), SHOTS) is None
    assert Heard.trusted((SHOTS, np.full(len(SHOTS), 20.0)), SHOTS[:5]) is None  # too few shots seen to know
    assert Heard.trusted((np.zeros(0), np.zeros(0)), SHOTS) is None
    assert Heard.trusted(None, SHOTS) is None


def test_the_shot_between_two_others():
    heard = Heard(np.array([1.1, 1.5, 1.9, 2.9]), np.array([30.0, 14.0, 22.0, 30.0]), 0.0, 0.6)
    assert heard.between(1.0, 3.0) == 1.9  # louder than 1.5; 1.1 and 2.9 are those of its neighbours
    assert heard.between(1.0, 1.7) is None


def test_an_unseen_shot_is_put_on_its_sound():
    ev = EventAnalyzer.__new__(EventAnalyzer)
    ev.fps, ev._opts = 30.0, {}
    ev.a = type("A", (), {})()
    ev.a.players = [type("P", (), {"pid": pid, "side": pid, "motion": np.zeros(200)})() for pid in (0, 1)]
    ev._never_came_back = lambda f0, f1, side: False
    seen = [Hit(30, 0, 0, 1.5), Hit(90, 0, 0, 1.5)]  # the same side twice: the reply was not seen
    guess = ev._alternate(seen)
    assert [(h.frame, h.side, h.inferred, h.heard) for h in guess][1] == (60, 1, True, False)
    ev.heard = Heard(np.array([1.6]), np.array([25.0]), 0.0, 0.6)
    placed = ev._alternate(seen)
    assert [(h.frame, h.side, h.inferred, h.heard) for h in placed][1] == (48, 1, True, True)


def test_sounds_on_the_timeline_of_an_edited_video():
    takes = Takes(on_air=np.r_[np.ones(60, bool), np.zeros(30, bool), np.ones(60, bool)], cuts=[90], fps=30.0)
    frames, db = takes.pad_sounds(np.array([1.0, 2.5, 4.0, 9.0]), np.array([10.0, 11.0, 12.0, 13.0]))
    assert frames.tolist() == [30.0, takes.padded(120)]  # another camera at 2.5 s, no picture at 9 s
    assert db.tolist() == [10.0, 12.0]
