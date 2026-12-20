"""From what the detector saw to the goalkeeper's actions: who the goalkeeper is, their body, a dive and how it
ended, the same move shown twice, the owner's corrections, the statistics and the advice."""

import json

import goalkeeper_synthetic as synth
import numpy as np
import pytest

from nitomatch.sports.football.goalkeeper import actions, advice, analyse, detect, keeper, moves, stats
from nitomatch.sports.football.goalkeeper.goal import GOALS

GOAL = GOALS["eleven"]


def read(ball: str = "held", dive_to_m: float = 1.3, pins=()) -> dict:
    data = synth.as_arrays(synth.detections(ball=ball, dive_to_m=dive_to_m))
    return actions.sequence(data, synth.item(), GOAL, synth.HEIGHT_M, pins=list(pins))


def test_the_goalkeeper_is_followed_not_the_player():
    data = synth.as_arrays(synth.detections())
    chosen = keeper.follow(data["p_frame"], data["p_box"], synth.FPS, [], data["p_shirt"])
    # the goalkeeper's boxes are the even rows
    assert len(chosen) == 150
    assert (chosen % 2 == 0).all()


def test_a_click_names_another_goalkeeper():
    data = synth.as_arrays(synth.detections())
    other = data["p_box"][61]  # the player, on frame 30
    pin = (30, float(other[0] + other[2]) / 2, float(other[1] + other[3]) / 2)
    chosen = keeper.follow(data["p_frame"], data["p_box"], synth.FPS, [pin], data["p_shirt"])
    assert 61 in chosen


def _scene(keeper_at, other_at, frames, other_shirt=(40, 40, 200), unseen=(), other_on=None):
    """Two people of a sequence, rows in frame order: the goalkeeper in red (box 70 px wide, standing at
    `keeper_at`), unseen on `unseen`, and someone else (larger, nearer the camera, at `other_at`) on the frames
    `other_on` (all of them by default)."""
    frame, box, shirt = [], [], []
    for f in range(frames):
        if f not in unseen:
            x, y = keeper_at
            frame.append(f), box.append([x - 35, y - 140, x + 35, y]), shirt.append((40, 40, 200))
        if other_on is None or f in other_on:
            x, y = other_at
            frame.append(f), box.append([x - 50, y - 200, x + 50, y]), shirt.append(other_shirt)
    return np.array(frame), np.array(box, float), np.array(shirt, float)


def test_the_path_never_teleports_to_someone_else():
    # the goalkeeper stands at the left of the picture for 100 frames, then leaves it; from then on, a player is
    # seen at the right. The path may start again once the goalkeeper was unseen for LINK_S, but only near where
    # they were: never on someone across the picture
    frame, box = [], []
    for f in range(200):
        if f < 100:
            frame.append(f), box.append([265, 260, 335, 400])
        else:
            frame.append(f), box.append([1080, 295, 1130, 400])
    frame, box = np.array(frame), np.array(box, float)
    chosen = keeper.follow(frame, box, 30.0, [], None)
    assert len(chosen) == 100
    assert (box[chosen, 0] == 265).all()


def test_someone_in_another_shirt_is_not_followed():
    # the goalkeeper in red stands in the goal, a larger player in white passes close in front of the camera
    # for 2 s: the path stays on the goalkeeper, however large the player is
    frame, box, shirt = _scene((600, 400), (680, 450), 150, other_shirt=(230, 230, 230), other_on=range(40, 100))
    chosen = keeper.follow(frame, box, 30.0, [], shirt)
    assert len(chosen) == 150
    assert ((box[chosen, 2] - box[chosen, 0]) == 70).all()


def test_body_scale_and_posture():
    found = read()
    body = found["body"]
    assert float(np.nanmedian(body.scale)) == pytest.approx(synth.PX_PER_M, rel=0.05)
    state = moves.posture(body)
    assert (state[:55] == 1).all()  # standing before the dive
    assert (state[80:95] != 1).all()  # on the ground after it
    assert (state[-20:] == 1).all()  # up again


def test_a_dive_and_a_ball_held():
    found = read("held", 1.3)["actions"]
    assert len(found) == 1
    dive = found[0]
    assert dive["kind"] == "dive"
    assert dive["side"] == "right"
    assert dive["t"] == pytest.approx(2.0, abs=0.1)
    assert dive["keeper"]["move_s"] == pytest.approx(0.5, abs=0.1)
    assert dive["keeper"]["reach_m"] == pytest.approx(1.3, abs=0.3)
    assert 0.8 <= dive["keeper"]["recovery_s"] <= 1.5
    assert dive["keeper"]["scale"] == "body"
    assert dive["keeper"]["set"] is True
    assert (dive["outcome"], dive["handling"], dive["sure"]) == ("save", "caught", True)
    # the ball was seen coming: the strike is read on it, and the first move comes after it
    assert dive["shot"]["source"] == "ball"
    assert 0.3 <= dive["keeper"]["reaction_s"] <= 0.7
    assert dive["position"] is None  # no goal marked on this view


def test_a_dive_to_the_other_side_with_no_ball_seen():
    found = read("none", -1.3)["actions"]
    assert len(found) == 1
    assert found[0]["side"] == "left"
    assert found[0]["outcome"] == "unknown"
    assert found[0]["shot"]["source"] == "estimated"
    assert "reaction_s" not in found[0]["keeper"]


def _behind(net: str | None) -> dict:
    found = synth.detections(ball="behind")
    if net is not None:
        found["stir"] = synth.stir(found, net)
    return actions.sequence(synth.as_arrays(found), synth.item(), GOAL, synth.HEIGHT_M)["actions"][0]


def test_a_ball_behind_the_goalkeeper_is_a_goal_only_when_the_net_moves():
    # the ball brushes the glove and goes on behind the goalkeeper: parried past the post, or in the net
    scored = _behind("net")
    assert (scored["outcome"], scored["ball"]["net"]) == ("goal", True)
    assert scored["sure"] is True
    # the net did not move where the ball went: past the post, most likely, which the owner confirms
    wide = _behind("still")
    assert (wide["outcome"], wide["sure"], wide["ball"]["net"]) == ("unknown", False, False)
    # the whole picture stirred (a cut, the camera jolted): that is not the net
    assert _behind("all")["outcome"] == "unknown"
    # detections written before the net was measured: never a goal from the ball behind alone
    old = _behind(None)
    assert (old["outcome"], old["ball"]["net"]) == ("unknown", None)


def test_the_picture_changing_is_measured_square_by_square(tmp_path):
    shake = detect.Shake(*synth.SIZE)
    # a picture with blotches to follow, made by enlarging a small random one
    rng = np.random.default_rng(1)
    small = rng.integers(0, 255, (18, 32, 3)).astype(np.float32)
    still = np.kron(small, np.ones((40, 40, 1))).astype(np.uint8)
    shake(still, fresh=True)
    assert not shake.stir.any()  # nothing to compare the first frame with
    moved = still.copy()
    moved[400:480, 800:880] = 255 - moved[400:480, 800:880]  # something changes in one place
    shake(moved, fresh=False)
    assert shake.stir.shape == detect.STIR_CELLS[::-1]
    row, column = np.unravel_index(np.argmax(shake.stir), shake.stir.shape)
    assert (row, column) == (5, 10)
    assert np.median(shake.stir) <= 1
    found = synth.detections(seconds=1.0)
    found["stir"] = [shake.stir] * len(found["frame"])
    path = detect.write(tmp_path / "detections.npz", found, synth.META)
    assert detect.read(path)["stir"].shape == (30, *detect.STIR_CELLS[::-1])


def test_measures_that_cannot_be_are_left_out():
    assert actions._credible(2.9, actions.REACH_MAX_M) == 2.9
    assert actions._credible(6.85, actions.REACH_MAX_M) is None
    assert actions._credible(None, actions.REACH_MAX_M) is None


def test_corrections_of_the_owner():
    found = read("none")["actions"]
    for number, action in enumerate(found, start=1):
        action["id"] = f"a{number}"
    fixed = actions.correct(found, [{"t": 2.05, "set": {"outcome": "goal", "side": "left", "height": "high"}}])
    assert (fixed[0]["outcome"], fixed[0]["side"], fixed[0]["height"]) == ("goal", "left", "high")
    assert fixed[0]["source"] == "user"
    assert found[0]["outcome"] == "unknown"  # the analysis's own reading is left as it was
    # one the analysis missed, and one that is not an action
    more = actions.correct(
        found,
        [
            {"t": 4.2, "sequence": 1, "add": {"kind": "catch", "outcome": "save", "handling": "caught"}},
            {"t": 2.0, "set": {"ignore": True}},
        ],
    )
    assert len(more) == 2
    assert [a["kind"] for a in sorted(more, key=lambda a: a["t"])] == ["dive", "catch"]
    assert len(stats.counted(more)) == 1
    # a value that means nothing is not taken
    odd = actions.correct(found, [{"t": 2.0, "set": {"outcome": "brilliant"}}])
    assert odd[0]["outcome"] == "unknown"


def folder_of(tmp_path, parts: list, views: list) -> tuple:
    """A run folder with scan.json and detections.npz: one sequence per part, each of five seconds."""
    data, items = [], []
    for number, (part, view) in enumerate(zip(parts, views), start=1):
        start = (number - 1) * 150
        data.append(synth.detections(start_frame=start, **part))
        items.append(synth.item(number, start, 150, view))
    scan = {
        "fps": synth.FPS,
        "frames": 150 * len(parts),
        "width": synth.SIZE[0],
        "height": synth.SIZE[1],
        "duration_s": 5.0 * len(parts),
        "sequences": items,
        "views": [
            {"id": v, "sequences": [i["id"] for i in items if i["view"] == v], "seconds": 5.0, "frame": 75, "at_s": 2.5}
            for v in sorted(set(views))
        ],
    }
    (tmp_path / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    detect.write(tmp_path / "detections.npz", synth.joined(*data), synth.META)
    return tmp_path, scan


def test_document_of_a_session(tmp_path):
    folder, _ = folder_of(tmp_path, [{"ball": "held"}, {"ball": "none", "dive_to_m": -1.3}], [1, 2])
    session = {"name": "Mardi", "date": "2026-12-12", "goalkeeper": {"name": "Sam", "height_m": 1.8}}
    document = analyse.results(folder, {**session, "goal": {"format": "five"}}, lambda line: None)
    assert (document["format"], document["version"], document["sport"]) == ("nitomatch.match", "0.9", "goalkeeper")
    assert document["match"]["name"] == "Mardi"
    assert document["match"]["goal"]["id"] == "five"
    assert [e["id"] for e in document["events"]] == ["a1", "a2"]
    assert [e["t"] for e in document["events"]] == sorted(e["t"] for e in document["events"])
    assert document["events"][1]["t"] == pytest.approx(7.0, abs=0.1)
    assert not any(key.startswith("_") for event in document["events"] for key in event)
    told = document["players"][0]
    assert (told["id"], told["name"], told["height_m"]) == ("goalkeeper", "Sam", 1.8)
    assert (told["stats"]["shots"], told["stats"]["saves"], told["stats"]["unknown"]) == (2, 1, 1)
    assert told["stats"]["dives"]["left"]["count"] == told["stats"]["dives"]["right"]["count"] == 1
    assert (folder / "tracks.npz").is_file()
    json.dumps(document)  # nothing in it but what JSON holds


def test_the_same_move_shown_twice_counts_once(tmp_path):
    same = {"ball": "held"}
    folder, _ = folder_of(tmp_path, [same, same], [1, 1])
    document = analyse.results(folder, {}, lambda line: None)
    first, second = document["events"]
    assert first["replay_of"] is None
    assert second["replay_of"] == first["id"]
    told = document["players"][0]["stats"]
    assert (told["shots"], told["replays"]) == (1, 1)
    # the owner says it is another save: it counts
    again = analyse.results(folder, {"corrections": [{"t": 7.0, "set": {"replay": False}}]}, lambda line: None)
    assert again["players"][0]["stats"]["shots"] == 2


def test_same_move_in_another_view_is_not_a_replay(tmp_path):
    same = {"ball": "held"}
    folder, _ = folder_of(tmp_path, [same, same], [1, 2])
    document = analyse.results(folder, {}, lambda line: None)
    assert [e["replay_of"] for e in document["events"]] == [None, None]


def action(kind="dive", outcome="save", side="left", **keeper_told) -> dict:
    return {
        "id": "x",
        "t": 1.0,
        "kind": kind,
        "outcome": outcome,
        "handling": "caught" if outcome == "save" else None,
        "side": side,
        "height": "low",
        "keeper": {"move_s": 0.6, "recovery_s": 0.9, "reach_m": 1.5, "scale": "body", "set": True, **keeper_told},
        "position": None,
        "zone": None,
        "replay_of": None,
    }


def test_statistics_count_known_outcomes_only():
    found = [
        action(outcome="save", side="left"),
        action(outcome="save", side="left"),
        action(outcome="goal", side="right"),
        action(outcome="unknown", side="right"),
        action(outcome="off_target", side="right"),
        {**action(outcome="goal"), "ignored": True},
        {**action(outcome="goal"), "replay_of": "x"},
        {**action(kind="distribution", outcome=None), "keeper": {"hold_s": 9.5, "how": "throw"}},
    ]
    told = stats.compute(found, 600.0, 8.0)
    assert (told["saves"], told["goals"], told["unknown"], told["off_target"]) == (2, 1, 1, 1)
    assert told["save_rate"] == pytest.approx(2 / 3, abs=0.001)
    assert told["replays"] == 1
    assert told["sides"]["left"]["saves"] == 2
    assert told["sides"]["right"]["goals"] == 1
    assert told["set"]["share"] == 1.0
    assert told["distribution"]["count"] == 1
    assert told["distribution"]["over_limit"] == 1
    assert told["dives"]["left"]["on_goal"] == 0


def test_advice_speaks_from_the_figures_in_two_languages():
    found = [action(outcome="save", set=False) for _ in range(6)] + [action(outcome="goal", set=True)] * 2
    told = advice.advise(stats.compute(found, 600.0, 8.0), GOAL)
    not_set = next(a for a in told if a["id"] == "not_set")
    assert not_set["good"] is False
    assert "6" in not_set["finding"]["en"] and "6" in not_set["finding"]["fr"]
    assert not_set["finding"]["en"] != not_set["finding"]["fr"]
    assert not_set["advice"]["fr"]
    # too few actions: nothing is said
    assert advice.advise(stats.compute(found[:2], 60.0, 8.0), GOAL) == []


def test_reach_is_compared_between_sides_on_a_marked_goal_only():
    def dives(scale: str) -> list:
        left = [action(side="left", reach_m=0.9, scale=scale) for _ in range(4)]
        right = [action(side="right", reach_m=2.6, scale=scale) for _ in range(4)]
        return left + right

    at_body_scale = advice.advise(stats.compute(dives("body"), 600.0, 8.0), GOAL)
    assert "reach_gap" not in [a["id"] for a in at_body_scale]
    on_goal = advice.advise(stats.compute(dives("goal"), 600.0, 8.0), GOAL)
    gap = next(a for a in on_goal if a["id"] == "reach_gap")
    assert "left" in gap["finding"]["en"] and "gauche" in gap["finding"]["fr"]
