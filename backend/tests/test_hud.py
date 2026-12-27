"""HUD logic that needs no picture: what the smash radar shows, and when; what separates two texts."""

import numpy as np
import pytest
from PIL import ImageFont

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


class NoDot:
    """A font without "·", as DIN Alternate on a Mac: it gives the same square as for any character it does not have."""

    def __init__(self, font):
        self.font = font

    def __getattr__(self, name):
        return getattr(self.font, name)

    def getmask(self, text, *args, **kw):
        return self.font.getmask(text.replace("·", "\uffff"), *args, **kw)


@pytest.mark.parametrize("wrap, drawn", [(lambda f: f, "FAULT · OUT"), (NoDot, "FAULT - OUT")])
def test_the_separator_is_a_dash_only_when_the_font_has_no_dot(monkeypatch, wrap, drawn):
    font = ImageFont.load_default(size=40)
    monkeypatch.setattr(TextRenderer, "font", lambda self, size, weight: wrap(font))
    said = TextRenderer().sprite("FAULT · OUT", 40, "semi")
    monkeypatch.setattr(TextRenderer, "separator", "·")  # what follows is drawn as it is written
    assert np.array_equal(said, TextRenderer().sprite(drawn, 40, "semi"))
