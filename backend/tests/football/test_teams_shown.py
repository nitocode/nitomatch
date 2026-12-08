"""Teams from what the owner shows: the turf around the feet (a fluo bib is not grass), colours given for a camera,
crops of named players, the crops measured kept for the next run. Synthetic images and video only (no GPU)."""

import numpy as np
import pytest

from nitomatch.sports.football.teams import (
    HIST_SIZE,
    Shown,
    TrackColour,
    colour_hist,
    lab_of,
    palette,
    pieces_of,
    read,
    run,
    steady,
    torso_lab,
    torso_pixels,
    turf_colour,
)
from test_teams import calibration, lab_cloud, write_scene

cv2 = pytest.importorskip("cv2")
TURF = (40, 115, 85)  # BGR: an artificial turf, hue 42 (OpenCV)
LIME = (60, 230, 200)  # a fluo yellow bib as a camera sees it: hue 35, the "green" of a turf, only brighter
RED, BLACK = (40, 40, 200), (30, 30, 30)
WARM_WHITE = (170, 215, 225)  # a white shirt under the warm light of a hall: pale yellow, not vivid


def test_a_fluo_bib_is_not_taken_for_the_turf():
    image = np.full((300, 300, 3), TURF, np.uint8)
    box = (120, 60, 180, 220)
    cv2.rectangle(image, (120, 60), (180, 220), LIME, -1)
    assert len(torso_lab(image, box)) == 0  # every yellow-green pixel taken for grass: the bib vanished
    turf = turf_colour(image, box)
    assert turf is not None and abs(turf[0] - 44.6) < 2  # the turf beside the feet
    kept = torso_lab(image, box, turf)
    assert len(kept) > 100 and np.median(kept[:, 0]) > 80  # the bib stays
    image[200:, :] = TURF  # nothing but the turf in the torso: still left out
    assert len(torso_lab(np.full((300, 300, 3), TURF, np.uint8), box, turf)) == 0


def test_a_bib_over_a_shirt_is_two_colours():
    image = np.full((200, 200, 3), TURF, np.uint8)
    box = (60, 20, 140, 180)
    cv2.rectangle(image, (60, 20), (140, 180), BLACK, -1)
    cv2.rectangle(image, (90, 40), (109, 100), LIME, -1)  # a bib on a black shirt: half the torso band
    _, hsv = torso_pixels(image, box, turf_colour(image, box))
    hist = colour_hist(hsv)
    assert hist.shape == (HIST_SIZE,) and hist.sum() == pytest.approx(1)
    assert sorted(hist)[-1] > 0.3 and sorted(hist)[-2] > 0.3  # the lime and the black, both
    assert colour_hist(np.zeros((0, 3))).sum() == 0


def hists(*parts, n=30, seed=0):
    """n crops mixing colours (BGR, share), with a little noise."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pixels = np.concatenate([np.tile(np.uint8([[bgr]]), (int(400 * share), 1, 1)) for bgr, share in parts])
        noisy = np.clip(pixels.astype(int) + rng.normal(0, 6, pixels.shape), 0, 255).astype(np.uint8)
        out.append(colour_hist(cv2.cvtColor(noisy, cv2.COLOR_BGR2HSV).reshape(-1, 3)))
    return np.array(out)


def test_crops_go_to_the_team_whose_shown_crops_they_look_like():
    shown = Shown(
        {
            "A": {"lab": np.zeros((30, 3)), "hist": hists((RED, 1.0))},
            "B": {
                "lab": np.zeros((30, 3)),
                "hist": np.vstack([hists((LIME, 0.6), (BLACK, 0.4), seed=1), hists((LIME, 0.6), (RED, 0.4), seed=2)]),
            },
        }
    )
    assert shown.ready and shown.classes == ["A", "B"]
    # a bib over a red shirt is B (a red shirt alone is A); something like nothing shown: nobody
    found, how = shown.classify(
        np.vstack(
            [
                hists((LIME, 0.6), (RED, 0.4), n=3, seed=5),
                hists((RED, 1.0), n=3, seed=6),
                hists(((200, 60, 20), 1.0), n=1),
            ]
        )
    )
    assert found == ["B", "B", "B", "A", "A", "A", None] and how[0] > 0.8
    assert not Shown({"A": {"lab": np.zeros((5, 3)), "hist": hists((RED, 1.0), n=5)}}).ready  # one team, few crops


def test_colours_given_for_a_camera_stay_put():
    samples = np.vstack([lab_cloud((35, 35, 17), 800, 4, 1), lab_cloud((62, -4, 7), 800, 4, 2)])
    # the match file says the B bibs are fluo yellow; this camera sees them grey: the colour given wins
    pal = palette(samples, [("A", None), ("B", lab_of("fluo yellow"))], seen={"B": [np.array([62.0, -4, 7])]})
    b = [k for k, n in enumerate(pal.names) if n == ("B", "player", "B")][0]
    assert np.allclose(pal.centres[b], [62, -4, 7])
    labels = pal.classify(samples)
    assert (labels[800:] == b).mean() > 0.95 and (labels[:800] != b).mean() > 0.95
    assert pal.mixed == "A"  # A wears everything else


def test_teams_learn_from_the_players_named(tmp_path):
    """The match file's colours are wrong (A in white, B anything else); the owner named a player of each team
    (names.yaml): the other players go with the one they look like. The crops are kept for the next run."""
    from nitomatch.sports.football.config import Team

    calib = calibration()
    video = write_scene(
        tmp_path, calib, {1: ((10, 8), RED), 2: ((14, 9), LIME), 3: ((20, 6), RED), 4: ((24, 12), LIME)}, frames=300
    )
    # the scene's grass is (40, 140, 40): the lime boxes would be grass without the turf around the feet
    (tmp_path / "names.yaml").write_text("Sam: [1]\nLéo: [2]\n", encoding="utf-8")
    team_of = {"Sam": "A", "Léo": "B"}.get
    teams = [Team("A", "Blancs", "white"), Team("B", "Autres")]
    done = run(tmp_path / "tracks.csv", video, calib, teams, team_of=team_of, log=lambda *_: None)
    found = {tid: pieces[0]["team"] for tid, pieces in read(tmp_path / "teams.csv").items()}
    assert done["learnt"] == ["A", "B"] and found == {1: "A", 2: "B", 3: "A", 4: "B"}
    assert (tmp_path / "colours.npz").exists()
    said = []
    again = run(tmp_path / "tracks.csv", tmp_path / "gone.avi", calib, teams, team_of=team_of, log=said.append)
    assert "not read again" in said[0] and again["counts"] == done["counts"]  # the video was not needed


def test_one_team_in_bibs_the_bib_decides():
    """B wears fluo yellow bibs, A anything. The players named in bibs wear white, black or red shirts under them:
    a white shirt of A looked like them (crops shown, median colour). What decides is the bib's hue, vivid; a bib
    seen pale for a few crops of a track is still the bib, and a colour the owner gave is never overruled."""
    samples = np.vstack([lab_cloud((84, -1, 14), 600, 3, 1), lab_cloud((72, -22, 40), 600, 4, 2)])
    pal = palette(samples, [("A", None), ("B", lab_of("fluo yellow"))])
    assert (pal.mixed, pal.bib, pal.bib_bins) == ("A", "B", (5,))  # hue 30-44, vivid
    shown = Shown(
        {
            "A": {"lab": np.zeros((30, 3)), "hist": hists((RED, 1.0))},
            "B": {
                "lab": np.zeros((60, 3)),
                "hist": np.vstack(
                    [hists((LIME, 0.5), (WARM_WHITE, 0.5), seed=1), hists((LIME, 0.6), (BLACK, 0.4), seed=2)]
                ),
            },
        }
    )

    def track(tid, *crops):
        h = np.vstack(crops)
        colour = TrackColour(
            samples=[np.array([80.0, -8, 25])] * len(h), frames=[i * 12 for i in range(len(h))], hists=list(h)
        )
        return [
            (p.team, p.first_frame, p.last_frame) for p in pieces_of(tid, np.arange(0, 12 * len(h)), colour, pal, shown)
        ]

    white = hists((WARM_WHITE, 1.0), n=20, seed=3)
    assert shown.classify(white)[0][0] == "B"  # what the crops shown say: like a bib over a white shirt
    assert track(1, white) == [("A", 0, 239)]
    bib = hists((LIME, 0.5), (WARM_WHITE, 0.5), n=20, seed=4)
    assert track(2, bib[:8], white[:5], bib[8:]) == [("B", 0, 299)]  # 5 crops without the bib: seen pale
    assert track(3, bib[:15], white) == [("B", 0, 174), ("A", 175, 419)]  # the track jumped to someone else
    assert list(steady(np.array([1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0], bool), 3)) == [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    # this camera sees the bibs grey: the colour given stays B, without any yellow
    grey = palette(samples, [("A", None), ("B", lab_of("fluo yellow"))], seen={"B": [np.array([62.0, -4, 7])]})
    b = grey.names.index(("B", "player", "B"))
    assert b in grey.given and list(grey.by_bib(np.array([b]), hists((WARM_WHITE, 1.0), n=1))) == [b]


def test_only_the_tracks_not_measured_yet_are_read_again(tmp_path):
    """A goalkeeper standing in his goal is now on the pitch: his tracks are new to `teams`. The crops measured
    before are kept, only his are read in the video."""
    from nitomatch.sports.football.teams import load_colours, save_colours

    tracks = tmp_path / "tracks.csv"
    tracks.write_text("frame,time,track_id,kind,conf,x1,y1,x2,y2\n", encoding="utf-8")
    measured = {1: TrackColour(samples=[np.array([50.0, 0.0, 0.0])], frames=[10], hists=[np.full(28, 1 / 28)])}
    save_colours(tmp_path / "colours.npz", measured, {1, 2})  # track 2 was looked at: no crop could be measured
    found, missing = load_colours(tmp_path / "colours.npz", tracks, {1, 2, 7})
    assert list(found) == [1] and missing == {7}
    assert load_colours(tmp_path / "colours.npz", tracks, {1, 2})[1] == set()
