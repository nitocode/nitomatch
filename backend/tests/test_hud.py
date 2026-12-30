"""HUD logic that needs no picture: what the smash radar shows, and when; the font."""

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


def test_the_font_of_this_system_has_what_the_texts_need():
    font = TextRenderer().font(40, "semi")
    unknown = bytes(font.getmask("\uffff"))  # drawn as an empty square, without an error
    assert [c for c in "·-:/%°éÉàçôœ" if bytes(font.getmask(c)) == unknown] == []
