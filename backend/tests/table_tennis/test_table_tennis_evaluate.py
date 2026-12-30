"""An analysis compared with a sheet filled in by eye: what is counted, and what is told of it."""

import hashlib
import json

import numpy as np
import pytest
import yaml
from table_tennis_rally import BEHIND, FPS, camera, film

from nitomatch import measuring
from nitomatch.sports.table_tennis import analyse, cache, evaluate
from nitomatch.sports.table_tennis.table import LENGTH, Table

SAID = {"corners": BEHIND, "corners_t": 0.0, "names": ["Ana", "Bo"], "end_at_start": "A", "level": "club"}


def score(points, history=(), ends=(0, 1)):
    return {"points": list(points), "history": [list(h) for h in history], "ends": list(ends)}


def point(t0, winner_end, hits=(), before=None, after=None, **more):
    return {"t0": t0, "winner_end": winner_end, "hits": list(hits), "score_before": before or score((0, 0)),
            "score_after": after or score((0, 0)), "server_end": 0, "how": "out", "sure": 0.9, "missed_before": 0,
            **more}  # fmt: skip


def hit(t, end, stroke="forehand", kind="drive"):
    return {"t": t, "end": end, "stroke": stroke, "kind": kind}


def compare(rallies, points, hands=None, **sheet):
    n, wrong = evaluate.compare({"analysis": "x", "rallies": rallies, **sheet}, {"points": points, "hands": hands})
    return measuring.rates(evaluate.SPORT, n), wrong


def test_what_should_be_rare_is_worse_when_its_number_and_its_rate_both_rise():
    assert measuring._word([9, 203], [9, 202], False) == "same"
    assert measuring._word([9, 130], [10, 178], False) == "same"
    assert measuring._word([9, 130], [12, 131], False) == "**worse**"
    assert measuring._word([39, 150], [9, 130], False) == "better"


def test_a_point_is_found_and_given_to_a_player():
    rallies = [{"start": 10, "winner": "near"}, {"start": 20, "winner": "far"}, {"start": 30, "winner": "far"}]
    got, wrong = compare(rallies, [point(10.4, 0), point(19.5, 0)])
    assert got == {"found": [2, 3], "winner": [1, 3], "unwarned": [1, 2], "doubted": [0, 1]}
    assert [w.split("  ")[-1] for w in wrong] == ["won by far, given to near, without a doubt", "point missed"]


def test_a_mistake_the_app_asks_to_check_is_not_one_it_hides():
    rallies = [{"start": t, "winner": "far"} for t in (10, 20, 30, 40)]
    points = [point(10, 0, sure=0.6), point(20, 0), point(30, 1, sure=0.6), point(40, 1, sure=0.8, how=None)]
    got, _ = compare(rallies, points)
    assert got["unwarned"] == [1, 1]
    assert got["doubted"] == [2, 2]


def test_the_server_and_the_end_of_a_point_are_judged_where_the_sheet_has_them():
    rallies = [
        {"start": 10, "winner": "near", "server": "near", "ending": "net"},
        {"start": 20, "winner": "near", "server": "far", "ending": "out"},
        {"start": 30, "winner": "near"},
        {"start": 40, "winner": "near", "server": "far", "ending": "net"},  # missed: that is counted elsewhere
    ]
    got, wrong = compare(rallies, [point(10, 0), point(20, 0), point(30, 0)])
    assert got["server"] == [1, 2] and got["ending"] == [1, 2]
    assert [w.split("  ")[-1] for w in wrong[:2]] == ["ended by net, read out", "served by far, given to near"]


def test_the_score_of_every_point_follows_from_the_winners():
    winners = ["near", "far", "near", "near", "far"]
    rallies = [{"start": 10.0 * i, "winner": w} for i, w in enumerate(winners)]
    games = [{"near": 2, "far": 1}, {"near": 1, "far": 1}]
    before = [score((0, 0)), score((1, 0)), score((0, 1)), score((0, 0), [(2, 1)]), score((0, 1), [(2, 1)], (1, 0))]
    points = [point(10.0 * i, 0, before=b) for i, b in enumerate(before)]
    assert compare(rallies, points, games=games, complete=True)[0]["score"] == [4, 5]
    assert "score" not in compare(rallies, points, games=games)[0]  # a point may be missing from the sheet
    # the winners do not lead to these games: players who change ends within the last one, or a sheet with a mistake
    assert "score" not in compare(rallies, points, games=[games[0], {"near": 0, "far": 2}], complete=True)[0]


GAMES = {"complete": True, "games": [{"near": 2, "far": 0}, {"near": 0, "far": 2}]}
FOUR = [{"start": t, "winner": w} for t, w in ((10, "near"), (30, "near"), (50, "far"), (70, "far"))]


def test_the_players_change_ends_after_a_game():
    shown = [score((0, 0)), score((1, 0)), score((0, 0), [(2, 0)], (1, 0)), score((1, 0), [(2, 0)], (0, 1))]
    points = [point(r["start"], 0, before=b) for r, b in zip(FOUR, shown)]
    got, wrong = compare(FOUR, points, **GAMES)
    assert got["ends"] == [3, 4]
    assert "   70.00 s  the players are at the wrong ends" in wrong
    turned = [point(r["start"], 0, before=b | {"ends": b["ends"][::-1]}) for r, b in zip(FOUR, shown)]
    assert compare(FOUR, turned, **GAMES)[0]["ends"] == [3, 4]  # nobody says who starts at the near end
    assert "ends" not in compare(FOUR, points)[0]


@pytest.mark.parametrize("numbers", [[(0, 0), (1, 0), (0, 0), (0, 1)], [(0, 0), (0, 1), (0, 0), (0, 1)]])
def test_the_board_is_judged_whichever_way_its_numbers_go(numbers):
    """The left number is the one of an end of the table, or of a player who changes ends."""
    looks = [[t - 1, a, 1.0, b, 1.0] for (a, b), t in zip(numbers, (10, 30, 50, 70))]
    points = [point(r["start"], 0, t1=r["start"] + 5) for r in FOUR]

    def judged(looks, **more):
        n, wrong = evaluate.compare(
            {"analysis": "x", "rallies": FOUR, **GAMES, **more}, {"points": points, "board": looks and np.array(looks)}
        )
        return measuring.rates(evaluate.SPORT, n).get("board"), [w.split("  ")[-1] for w in wrong]

    assert judged(looks, board=True)[0] == [4, 4]
    looks[1][1:4:2] = [7, 7]
    looks[2][1] = -1  # hidden
    rate, wrong = judged(looks, board=True)
    assert rate == [2, 4]
    assert "the board is not read" in wrong and any(w.endswith("the board read 7-7") for w in wrong)
    assert judged(None, board=True)[0] == [0, 4]
    assert judged(looks)[0] is None  # the sheet does not say there is one


def test_points_added_by_the_score_were_played_or_not():
    rallies = [{"start": 10.0 * i, "winner": "near"} for i in range(6)]
    # 1 and 2 are missed: one is told before 3, then again before a false point; 5 is told once too often
    points = [point(0, 0), point(30, 0, missed_before=1), point(34, 0, missed_before=1), point(40, 0, missed_before=0)]
    assert compare(rallies, points, complete=True)[0]["added"] == [1, 2]
    assert compare(rallies, [point(0, 0), point(30, 0, missed_before=2)], complete=True)[0]["added"] == [0, 2]


def test_a_hand_said_by_default_or_given_is_not_a_hand_read():
    rallies, true = [{"start": 10, "winner": "near"}], {"near": "right", "far": "left"}
    points = [point(10, 0, before=score((0, 0), ends=(1, 0)))]  # A starts at the far end
    read = {"A": {"hand": "left", "how": "read"}, "B": {"hand": "right", "how": "default"}}
    n, wrong = evaluate.compare({"rallies": rallies, "hands": true}, {"points": points, "hands": read})
    assert measuring.rates(evaluate.SPORT, n)["hand"] == [1, 2]
    assert "near plays with the right hand, read nothing" in wrong[0]
    read["B"]["how"] = "given"
    n, _ = evaluate.compare({"rallies": rallies, "hands": true}, {"points": points, "hands": read})
    assert measuring.rates(evaluate.SPORT, n)["hand"] == [1, 1]


def test_false_points_are_counted_only_when_the_sheet_has_every_point():
    rallies = [{"start": 10, "winner": "near"}, {"start": 20, "winner": None}]
    points = [point(10, 0), point(20, 0), point(40, 1)]
    assert "false" not in compare(rallies, points)[0]
    got, wrong = compare(rallies, points, complete=True)
    assert got["false"] == [2, 3]  # the let counted as a point, and a rally nobody played
    assert got["found"] == [1, 1]
    assert len(wrong) == 2


def test_a_point_known_to_be_somewhere_does_not_take_the_place_of_another():
    rallies = [{"start": 10, "end": 20, "winner": "far"}, {"start": 20.5, "winner": "near"}]
    for points, right in (([point(20.4, 0)], [1, 2]), ([point(15, 1), point(20.4, 0)], [2, 2])):
        got, _ = compare(rallies, points)
        assert (got["found"], got["winner"]) == (right, right)


def test_games_are_compared_by_end_though_the_players_change_ends():
    points = [
        point(1, 0, before=score((10, 7)), after=score((0, 0), [(11, 7)], (1, 0))),
        point(2, 1, before=score((10, 9), [(11, 7)], (1, 0)), after=score((0, 0), [(11, 7), (11, 9)])),
    ]
    assert evaluate.final_scores(points) == [{"near": 11, "far": 7}, {"near": 9, "far": 11}]
    games = [{"near": 11, "far": 7}, {"near": 11, "far": 9}]
    rallies = [{"start": 1, "winner": "near"}]
    assert compare(rallies, points, games=games)[0]["games"] == [1, 2]
    assert compare(rallies, points, games=games[:1])[0]["games"] == [0, 1]  # a game too many: nothing is right


def test_strokes_are_paired_in_order_and_judged():
    strokes = [
        {"t": 1.0, "player": "near", "side": "backhand", "kinds": ["serve"]},
        {"t": 1.6, "player": "far", "side": "backhand", "kinds": ["push", "block"]},
        {"t": 2.2, "player": "near", "side": "forehand", "kinds": ["topspin"]},
        {"t": 2.8, "player": "far", "side": None},
    ]
    hits = [
        hit(1.02, 0, "forehand", "serve"),  # the side of a serve is not judged
        hit(1.65, 1, "backhand", "block"),
        hit(1.9, 0),  # invented
        hit(2.21, 0, "backhand", "drive"),
        hit(9.0, 0),  # long after: another rally's
    ]
    got, wrong = compare([{"start": 1, "strokes": strokes}], [point(1, 0, hits)])
    assert got == {"strokes": [3, 4], "invented": [1, 4], "side": [1, 2], "kind": [1, 2]}
    assert [w.split("  ")[-1] for w in wrong] == [
        "stroke invented", "forehand, read backhand", "topspin, read drive", "stroke missed"]  # fmt: skip


def test_the_place_of_a_player_is_right_within_30_cm():
    strokes = [{"t": 10 + i / 2, "player": "near", "pos": [0.5, -0.8]} for i in range(3)]
    hits = [{**hit(10 + i / 2, 0), "pos": pos} for i, pos in enumerate(([0.6, -1.0], [0.5, -1.2], None))]
    got, wrong = compare([{"start": 10, "winner": "near", "strokes": strokes}], [point(10, 0, hits)])
    assert got["place"] == [1, 3]
    assert [w.split("  ")[-1] for w in wrong] == ["the player is 0.40 m away", "the player is not placed"]


def test_a_stroke_of_the_other_player_is_not_found():
    strokes = [{"t": 1.0, "player": "near", "side": "forehand", "kinds": ["drive"]}]
    got, wrong = compare([{"start": 1, "strokes": strokes}], [point(1, 0, [hit(1.0, 1)])])
    assert got == {"strokes": [0, 1], "invented": [0, 1]}
    assert "wrong player" in wrong[0]


def figures(rates, time=None, **more):
    """What --save keeps."""
    time = {video: (time or {}) for video in rates}
    return {"reread": False, "detection": "d", "rates": rates, "time": time, "mistakes": {}, "outdated": {}, **more}


def test_the_table_says_what_is_better_and_what_is_worse():
    before = {"A": {"found": [5, 10], "false": [1, 10], "invented": [1, 4], "side": [4, 4]}}
    now = {"A": {"found": [6, 10], "false": [2, 10], "invented": [1, 2], "side": [4, 4], "kind": [1, 2]}}
    lines = measuring.table(evaluate.SPORT, figures(now), figures(before)).splitlines()
    assert "| points found | 50 % | **60 %** | 🟢 **+10 pp** | 5 of 10 -> 6 of 10 |" in lines
    assert "| false points, of those shown | 10 % | **20 %** | 🔴 **+10 pp** | 1 of 10 -> 2 of 10 |" in lines
    assert "| strokes invented, of those read | 25 % | **50 %** | ⚪ **+25 pp** | 1 of 4 -> 1 of 2 |" in lines
    assert "| forehand or backhand right | 100 % | **100 %** | ⚪ **same** | 4 of 4 -> 4 of 4 |" in lines
    assert "| kind of stroke right | - | **50 %** |  | 1 of 2 |" in lines


@pytest.fixture
def match(tmp_path):
    """A sheet, and the analysis it speaks of."""
    folder = tmp_path / "data" / "abc"
    folder.mkdir(parents=True)
    (folder / "match.json").write_text(json.dumps({"points": [point(10, 0), point(20, 0)]}), encoding="utf-8")
    sheet = {
        "analysis": "abc",
        "name": "Hall",
        "rallies": [{"start": 10, "winner": "near"}, {"start": 20, "winner": "far"}],
    }
    path = tmp_path / "hall.yaml"
    path.write_text(yaml.safe_dump(sheet), encoding="utf-8")
    return path, tmp_path / "data"


def run(match, *more):
    return measuring.main(evaluate.SPORT, [str(match[0]), "--data", str(match[1]), *more])


def test_figures_are_kept_and_shown_beside_the_next_ones(match, tmp_path, capsys):
    kept = tmp_path / "before.json"
    assert run(match, "--save", str(kept), "--mistakes") == 0
    assert json.loads(kept.read_text(encoding="utf-8"))["rates"] == {
        "Hall": {"found": [2, 2], "winner": [1, 2], "unwarned": [1, 2], "doubted": [0, 1]}
    }
    assert "20.00 s  won by far, given to near" in capsys.readouterr().out
    assert run(match, "--against", str(kept)) == 0
    assert capsys.readouterr().out == "SAME\nsame   found, winner, unwarned, doubted\n"
    assert run(match, "--against", str(kept), "--table") == 0
    assert "| 50 % | **50 %** | ⚪ **same** | 1 of 2 -> 1 of 2 |" in capsys.readouterr().out


def test_what_is_worse_is_told_first_and_fails(match, tmp_path, capsys):
    kept = tmp_path / "before.json"
    run(match, "--save", str(kept))
    capsys.readouterr()
    (match[1] / "abc" / "match.json").write_text(json.dumps({"points": [point(20, 1)]}), encoding="utf-8")
    assert run(match, "--against", str(kept), "--mistakes") == 1
    assert capsys.readouterr().out.splitlines() == [
        "CAUTION measured once: a few more or a few less may be chance",
        "WORSE",
        "worse  found    -50 pp, 100 % (2 of 2) -> 50 % (1 of 2)",
        "better unwarned -50 pp, 50 % (1 of 2) -> 0 % (0 of 1)",
        "same   winner, doubted",
        "1 new mistakes, 1 gone",
        "Hall 10.00 s  point missed",
    ]
    assert run(match, "--against", str(kept), "--json") == 1
    told = json.loads(capsys.readouterr().out)
    assert (told["worse"], told["same"]) == (["found"], ["winner", "doubted"])


def test_what_the_figures_kept_do_not_have_is_new_and_not_the_same(match, tmp_path, capsys):
    kept = tmp_path / "before.json"
    run(match, "--save", str(kept))
    old = json.loads(kept.read_text(encoding="utf-8"))
    for figures in old["rates"].values():
        del figures["doubted"]
    kept.write_text(json.dumps(old), encoding="utf-8")
    capsys.readouterr()
    assert run(match, "--against", str(kept)) == 0
    assert capsys.readouterr().out.splitlines() == [
        "SAME",
        "same   found, winner, unwarned",
        "new    doubted  0 % (0 of 1)",
    ]


def test_no_more_mistakes_are_listed_than_asked(match, capsys):
    (match[1] / "abc" / "match.json").write_text(json.dumps({"points": []}), encoding="utf-8")
    run(match, "--mistakes", "1")
    assert capsys.readouterr().out.splitlines()[-3:] == ["2 mistakes", "Hall 10.00 s  point missed", "... 1 more"]


def spent(detect_s, device="GPU, 8 cores"):
    return {"detect_s": detect_s, "device": device, "video_s": 120.0}


@pytest.mark.parametrize(
    "before, now, word",
    [
        (spent(100.0), spent(110.0), "same"),  # the same code is never twice as fast to the second
        (spent(100.0), spent(150.0), "**worse**"),
        (spent(150.0), spent(100.0), "better"),
        (spent(100.0), spent(300.0, "CPU, 4 cores"), ""),  # another computer says nothing of the code
        (spent(100.0), {**spent(300.0), "busy": 9.0}, ""),  # slowed down by the other programs
        ({**spent(100.0), "busy": 0.5}, {**spent(300.0), "busy": 0.5}, "**worse**"),
        ({}, spent(100.0), ""),
        ({"read_s": 1.0}, {"read_s": 2.0}, "same"),  # a second is no slowdown
        ({"read_s": 10.0}, {"read_s": 20.0}, "**worse**"),
    ],
)
def test_a_time_is_compared_on_the_same_computer(before, now, word):
    assert measuring.pace(now, before)[1] == word


def test_a_slower_analysis_is_worse_though_as_right():
    rates = {"Hall": {"found": [2, 2]}}
    before, now = figures(rates, spent(100.0)), figures(rates, spent(200.0))
    assert measuring.changes(evaluate.SPORT, now, before) == {
        "better": [],
        "worse": ["time"],
        "same": ["found"],
        "unsure": [],
        "new": [],
    }
    assert measuring.brief(evaluate.SPORT, now, before).splitlines()[:2] == [
        "WORSE",
        "worse  time     50 -> 100 s of detection for a minute of video, GPU, 8 cores",
    ]


def test_a_time_that_cannot_be_compared_is_still_told():
    rates = {"Hall": {"found": [2, 2]}}
    now = figures(rates, {**spent(300.0), "busy": 6.0})
    assert measuring.brief(evaluate.SPORT, now, figures(rates, spent(100.0))).splitlines() == [
        "SAME",
        "same   found",
        "?      time     50 -> 150 s of detection for a minute of video, GPU, 8 cores "
        "(other programs used up to 6 cores, not compared)",
    ]


def test_the_time_of_a_match_comes_from_its_analysis(match, capsys):
    done = {"points": [point(10, 0)], "timings": {"detect_s": 60.0, "device": "GPU, 8 cores"}}
    done["video"] = {"duration_s": 30.0}
    (match[1] / "abc" / "match.json").write_text(json.dumps(done), encoding="utf-8")
    run(match)
    assert "time     120 s of detection for a minute of video, GPU, 8 cores" in capsys.readouterr().out


def test_a_change_of_the_detection_is_told_not_to_show(match, tmp_path):
    rates = {"Hall": {"found": [2, 2]}}
    before, now = figures(rates, reread=True, detection="old"), figures(rates, reread=True)
    assert "analyse the videos again" in measuring.cautions(now, before)[-1]
    assert measuring.cautions(now, now) == []
    assert measuring.cautions(figures(rates), figures(rates, detection="old")) == []  # analysed again: it shows


def test_only_figures_of_the_same_kind_are_compared(match, tmp_path, capsys):
    kept = tmp_path / "before.json"
    kept.write_text(json.dumps(figures({"Hall": {"found": [2, 2]}}, reread=True)), encoding="utf-8")
    assert run(match, "--against", str(kept)) == 2
    kept.write_text(json.dumps(figures({"Other": {"found": [2, 2]}})), encoding="utf-8")
    assert run(match, "--against", str(kept)) == 2
    kept.write_text("{}", encoding="utf-8")
    assert run(match, "--against", str(kept)) == 2
    assert "not figures kept with --save" in capsys.readouterr().err


def test_a_rate_under_its_floor_fails(match, capsys):
    assert run(match, "--floor", "winner=50", "--floor", "found=100") == 0
    assert run(match, "--floor", "winner=51") == 1
    assert run(match, "--floor", "kind=10") == 1  # nothing measures it: not a success
    assert "winner: 50.0 %, at least 51 % wanted" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stop:
        run(match, "--floor", "winer=50")
    assert stop.value.code == 2


@pytest.mark.parametrize(
    "rally, said",
    [
        ({"start": "ten", "winner": "near"}, "'start' is a time"),
        ({"start": 10, "end": 9, "winner": "near"}, "'end' a later one"),
        ({"start": 10, "winner": "left"}, "near, far or null"),
        ({"start": 10}, "nothing to compare"),
        ({"start": 10, "strokes": [{"t": 10, "player": "A"}]}, "a player, near or far"),
        ({"start": 10, "strokes": [{"t": 10, "player": "far", "side": "left"}]}, "forehand, backhand or null"),
    ],
)
def test_a_typing_error_in_a_sheet_is_told(match, capsys, rally, said):
    match[0].write_text(yaml.safe_dump({"analysis": "abc", "rallies": [rally]}), encoding="utf-8")
    assert run(match) == 2
    assert said in capsys.readouterr().err


def test_the_rallies_are_read_again_without_the_video_nor_the_corrections(tmp_path):
    cam = camera()
    cands, players, _ = film(cam, after=(0.95, LENGTH + 1.6, 0.25))
    job = analyse.TableTennisSettings.from_dict(SAID)
    meta = {"width": 1280, "height": 720, "fps": FPS, "duration_s": 30.0, "n_frames": len(cands)}
    got = {"key": analyse._events_key(job), "meta": meta, "table": Table(np.array(BEHIND)), "cam": cam,
           "players": players, "fps": FPS, "size": [1280, 720], "rallies": []}  # fmt: skip
    cache.save(tmp_path, got)
    np.savez(tmp_path / "ball.npz", cands=np.concatenate(cands), ends=np.cumsum([len(c) for c in cands]),
             read=np.ones(len(cands), bool), cuts=np.zeros(0, int), to_cur=np.zeros((0, 3, 3)))  # fmt: skip
    hidden = {"point_overrides": {"0.8": {"ignore": True}}, "game_scores": [[11, 7]]}
    (tmp_path / "job.json").write_text(json.dumps({"settings": {**SAID, **hidden}}), encoding="utf-8")
    files = {p: hashlib.sha256(p.read_bytes()).digest() for p in tmp_path.iterdir()}
    points = evaluate.reread(tmp_path)["points"]
    assert len(points) == 1
    assert [h["end"] for h in points[0]["hits"]] == [0, 1, 0, 1, 0]
    assert {p: hashlib.sha256(p.read_bytes()).digest() for p in tmp_path.iterdir()} == files


def test_a_ball_is_moved_by_little_and_always_the_same_way():
    ball = [np.array([[10.0, 20.0, 0.9, 3.0]]), np.zeros((0, 4)), np.array([[50.0, 60.0, 1.0, 4.0]] * 2)]
    assert evaluate.moved(ball, 0) is ball
    once, again, other = (evaluate.moved(ball, k) for k in (1, 1, 2))
    assert [len(c) for c in once] == [1, 0, 2]
    assert all((a == b).all() for a, b in zip(once, again)) and (once[0] != other[0]).any()
    assert 0 < np.abs(once[0][:, :2] - ball[0][:, :2]).max() < 2 and once[2][:, 2].max() <= 1.0
    assert (once[2][:, 3] == 4.0).all() and ball[0][0, 0] == 10.0


def test_an_analysis_without_its_detections_cannot_be_read_again(match, capsys):
    assert run(match, "--reread") == 2
    assert "analyse the video first" in capsys.readouterr().err


def test_the_table_proposed_is_judged_when_the_sheet_says_where_it_is(tmp_path, monkeypatch):
    from nitobad import video
    from nitomatch.sports.table_tennis import find_table

    true, rallies = [list(map(float, c)) for c in BEHIND], [{"start": 10.0, "winner": "near"}]

    def told(found):
        n, wrong = evaluate.compare(
            {"analysis": "x", "rallies": rallies, "table": true}, {"points": [point(10, 0)], "table_found": found}
        )
        got = json.loads(json.dumps(measuring.rates(evaluate.SPORT, n)))  # as --save keeps it
        return got["table"], got.get("mistable"), [w.split("  ")[-1] for w in wrong]

    found = {"corners": true[1:] + true[:1], "t": 5.0, "confidence": "high"}  # whatever corner comes first
    assert told(found) == ([1, 1], [0, 1], [])
    away = told(found | {"corners": [[x + 400, y] for x, y in true]})
    assert away[:2] == ([0, 1], [1, 1]) and "high confidence" in away[2][0]
    assert told(None) == ([0, 1], None, ["no table proposed"])

    # the video is only looked at when the sheet gives the table, and never with --reread
    (tmp_path / "job.json").write_text(json.dumps({"video": "input.mp4", "meta": {"duration_s": 60.0}}))
    monkeypatch.setattr(video, "read_frame", lambda path, t: t)
    monkeypatch.setattr(find_table, "propose", lambda img: {"corners": true, "edges": 1.0, "confidence": "high"})
    assert evaluate.from_video(tmp_path, {}) == {}
    with pytest.raises(ValueError, match="no video"):
        evaluate.from_video(tmp_path, {"table": true})
    (tmp_path / "input.mp4").touch()
    assert evaluate.from_video(tmp_path, {"table": true})["table_found"]["t"] == 5.0


def test_the_corners_of_a_sheet_are_checked(tmp_path):
    sheet = tmp_path / "s.yaml"
    sheet.write_text("analysis: x\nrallies: []\ntable: [[1, 2], [3, 4], [5, 6]]")
    with pytest.raises(ValueError, match="four corners"):
        evaluate.load_sheet(sheet)
