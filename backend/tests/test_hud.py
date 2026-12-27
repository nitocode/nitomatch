"""What the smash radar shows, and when; the text, whatever characters the font of the computer has."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from nitobad import hud
from nitobad.events import Hit
from nitobad.hud import SMASH_RADAR_S, TextRenderer, radar_smash

FPS = 30.0


def smash(t: float, kmh: float) -> Hit:
    return Hit(frame=int(t * FPS), pid=0, side=0, score=1.0, shot="smash", speed_kmh=kmh)


def test_radar_shows_the_last_smash_for_at_least_a_second():
    assert SMASH_RADAR_S >= 1.0
    first, second = smash(10.0, 210), smash(11.0, 250)
    hits = [first, second]
    assert radar_smash(hits, int(9.9 * FPS), FPS) is None  # nothing before the first smash
    assert radar_smash(hits, int(10.0 * FPS), FPS) is first  # from the very frame of the hit
    assert radar_smash(hits, int(10.9 * FPS), FPS) is first
    assert radar_smash(hits, int(11.0 * FPS), FPS) is second  # a new smash takes over at once
    assert radar_smash(hits, int((11.0 + SMASH_RADAR_S) * FPS) - 1, FPS) is second
    assert radar_smash(hits, int((11.0 + SMASH_RADAR_S) * FPS), FPS) is None
    assert radar_smash([], 100, FPS) is None


def test_the_separator_of_the_hud_is_not_an_empty_square():
    text = TextRenderer()
    if text.path is None:
        pytest.skip("no font of ours on this computer")
    for part, font in text._runs("Topspin  ·  62 km/h", 40, "bold"):
        assert all(hud.has_char(font, char) for char in part)


def test_a_character_the_font_does_not_have_is_drawn_with_another(monkeypatch):
    text = TextRenderer()
    other = next((p for p in hud.FALLBACK_FONTS if p != text.path and Path(p).exists()), None)
    if text.path is None or other is None:
        pytest.skip("only one font on this computer")
    ours = text.font(40, "bold")
    monkeypatch.setattr(hud, "has_char", lambda font, char: char != "·" or font is not ours)
    runs = text._runs("A · B", 40, "bold")
    assert [part for part, _ in runs] == ["A ", "·", " B"]
    assert [font is ours for _, font in runs] == [True, False, True]
    drawn = text.sprite("A · B", 40, "bold")
    assert drawn.shape[0] == text.sprite("A B", 40, "bold").shape[0]  # the line keeps its height
    first = text.sprite("A", 40, "bold")[:, :-2]
    assert np.array_equal(drawn[:, : first.shape[1]], first)  # and its baseline


def test_a_text_the_font_has_whole_is_drawn_as_before():
    text = TextRenderer()
    font = text.font(33, "semi")
    x0, _, x1, _ = font.getbbox("Elan 12")
    pad = int(np.ceil(33 * 0.22))
    picture = Image.new("L", (x1 - min(0, x0) + 2, sum(font.getmetrics()) + pad), 0)
    ImageDraw.Draw(picture).text((-min(0, x0) + 1, pad), "Elan 12", font=font, fill=255)
    assert np.array_equal(text.sprite("Elan 12", 33, "semi"), np.asarray(picture, np.float32)[pad // 2 :] / 255.0)
    assert text.sprite("", 33, "semi").shape[1] == 2
