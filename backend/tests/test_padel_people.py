"""The four of a padel match: who is who all along, their racket hands, their energy, and what the overlay shows of them."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nitomatch.sports.padel import api, hud_sample, people
from nitomatch.sports.padel.analyse import TennisSettings
from nitomatch.sports.padel.jobs import CORRECTABLE
from nitomatch.sports.padel.players import LOOK_EVERY

SPS, N = 30, 1800
OUTFITS = np.eye(6)[:4]


def film(swapped=slice(0, 0), exchanged=slice(0, 0), alike=False):
    """Four players standing still, two an end. `swapped`: when the tracks of the near two follow each other's player;
    `exchanged`: when the pairs play from the other end."""
    x, y = np.array([3.0, 7.0, 3.0, 7.0]), np.array([5.0, 5.0, 15.0, 15.0])
    pos = np.stack([np.c_[np.full(N, x[s]), np.full(N, y[s])] for s in range(4)])
    # who is in each slot: far players stand mirrored, their first partner on the left of the picture too
    truth = np.tile(np.arange(4)[:, None], (1, N))
    truth[:, exchanged] = np.array([2, 3, 0, 1])[:, None]
    truth[:2, swapped] = truth[1::-1, swapped]
    looks = np.stack([OUTFITS[truth[s, ::LOOK_EVERY] // (4 if alike else 1)] for s in range(4)])
    pos[0, swapped, 0], pos[1, swapped, 0] = 7.0, 3.0
    box = np.stack([np.c_[pos[s] * 40, pos[s] * 40 + [30, 80]] for s in range(4)])
    seen = np.ones((4, N), bool)
    return SimpleNamespace(pos=pos, bbox=box, observed=seen, looks=looks.astype(np.float32)), truth


def points(*spans):
    return [SimpleNamespace(f0=a, f1=b) for a, b in spans]


def test_a_partner_followed_by_the_other_track_keeps_their_name():
    players, truth = film(swapped=slice(900, 1500))
    sides = np.tile([0, 1], (N, 1))
    who = people.follow(players, points((0, 800), (850, 1700)), sides, SPS, named=0.0)
    assert (who == truth).mean() > 0.98


def test_the_outfits_tell_a_change_of_ends_that_the_score_missed():
    players, truth = film(exchanged=slice(900, N))
    sides = np.tile([0, 1], (N, 1))  # the score believes in no change
    who = people.follow(players, points((0, 400), (450, 880), (920, 1300), (1350, 1780)), sides, SPS, named=0.0)
    assert (who[:, 950:] // 2 == truth[:, 950:] // 2).all()


def test_the_energy_goes_down_with_the_metres_and_the_shots_and_comes_back_at_rest():
    pace = np.zeros((4, 60 * SPS))
    pace[0, : 30 * SPS] = 3.0
    pace[1, : 30 * SPS] = 1.5
    shots = [(f * SPS, 2) for f in range(20)]
    left = people.energy(pace, shots, SPS)
    half = 30 * SPS - 1
    assert (
        left[0, half] < left[1, half] < left[3, half] == 100
    )  # twice the metres costs more; nothing done, nothing lost
    assert left[2].min() < 100
    assert left[0, -1] > left[0, half] and left[0, -1] < 100  # rest gives back, not all
    assert left.min() >= people.LEAST


def test_each_player_has_their_hand_and_a_pair_s_still_counts():
    said = people.said_hands([["left", ""], ["", "right"]], {"B": "left"})
    assert said == [("left", "given"), ("right", "default"), ("left", "given"), ("right", "given")]
    assert people.said_hands([], {}) == [("right", "default")] * 4
    assert "player_hands" in CORRECTABLE
    assert TennisSettings.from_dict({"corners": [[0, 0]] * 4}).player_hands == []
    assert api.CorrectRequest(player_hands=[["left", ""], ["", ""]]).player_hands[0][0] == "left"
    with pytest.raises(ValueError):
        api.CorrectRequest(player_hands=[["both", ""], ["", ""]])


def test_who_is_kept_as_changes():
    who = np.tile(np.arange(4)[:, None], (1, 90))
    who[:2, 30:] = [[1], [0]]
    kept = people.changes(who, SPS)
    assert kept == [[0.0, [0, 1, 2, 3]], [1.0, [1, 0, 2, 3]]]
    assert (people.read(kept, 90, SPS) == who).all()
    assert (people.read(None, 90, SPS) == -1).all()  # an analysis made before


def test_the_overlay_shows_the_halo_the_names_and_the_energy_only_when_asked(tmp_path):
    video = tmp_path / "m.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for _ in range(6):
        out.write(np.full((720, 1280, 3), 60, np.uint8))
    out.release()
    marks = [[190, 560], [1090, 560], [860, 250], [420, 250]]
    nothing = {
        k: False for k in ("scoreboard", "strip", "landings", "ending", "trail", "bounces", "shots", "halo", "tags")
    }

    def draw(**options):
        data = hud_sample.sample(video, marks, 0.1, {**nothing, **options}, ["", ""], [["Ana", "Bea"], ["", ""]])
        return cv2.imdecode(np.frombuffer(data, np.uint8), 1).astype(int)

    def changed(a, b):
        return (np.abs(a - b).max(2) > 40).sum()

    bare, tags = draw(), draw(tags=True)
    assert changed(draw(halo=True), bare) > 100
    assert changed(tags, bare) > 100
    assert changed(tags, draw(tags=True, energy=False)) > 30
    assert changed(tags, draw(tags=True, tags_pos="above")) > 100
