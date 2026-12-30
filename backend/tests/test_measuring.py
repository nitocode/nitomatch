"""A sport is measured once it has said what it counts: here a made-up one, that counts serves."""

import json
from collections import Counter

import pytest

from nitomatch import measuring
from nitomatch.measuring import Rate, Sport


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(sheet, match):
    seen = [s for s in sheet["serves"] if s in match["serves"]]
    count = Counter(serves=len(sheet["serves"]), seen=len(seen), told=len(match["serves"]))
    count["made up"] = len(match["serves"]) - len(seen)
    return count, [f"{s:8.2f} s  serve missed" for s in sheet["serves"] if s not in seen]


def reread(folder, k):
    kept = json.loads((folder / "kept.json").read_text(encoding="utf-8"))
    return {"serves": kept[k % len(kept)] if isinstance(kept[0], list) else kept}


RATES = (
    Rate("serves", "serves found", "seen", "serves"),
    Rate("serves made up", "serves nobody hit", "made up", "told", more=False),
)
DARTS = Sport("darts", RATES, load, compare, reread)


@pytest.fixture
def sheets(tmp_path):
    out = []
    for name, true, read in (("one", [1, 2, 3, 4], [1, 2, 9]), ("two", [5, 6], [5, 6])):
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        (folder / "match.json").write_text(json.dumps({"serves": read}), encoding="utf-8")
        (folder / "kept.json").write_text(json.dumps(true), encoding="utf-8")
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"analysis": name, "serves": true}), encoding="utf-8")
        out.append(str(path))
    return [*out, "--data", str(tmp_path / "data")]


def test_a_sport_that_says_what_it_counts_is_measured(sheets, tmp_path, capsys):
    before = str(tmp_path / "before.json")
    assert measuring.main(DARTS, [*sheets, "--save", before, "--mistakes"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "All:",
        "serves         67 % (4 of 6)",
        "serves made up 20 % (1 of 5)",
        "2 mistakes",
        "one 3.00 s  serve missed",
        "one 4.00 s  serve missed",
    ]
    (tmp_path / "data" / "two" / "match.json").write_text('{"serves": [5]}', encoding="utf-8")
    assert measuring.main(DARTS, [*sheets, "--against", before]) == 1
    assert capsys.readouterr().out.splitlines()[:3] == [
        "CAUTION measured once: a few more or a few less may be chance",
        "WORSE",
        "worse  serves         -17 pp, 67 % (4 of 6) -> 50 % (3 of 6); two 2 -> 1",
    ]


def test_several_videos_are_read_again_at_once(sheets, capsys):
    assert measuring.main(DARTS, [*sheets, "--reread"]) == 0
    assert "100 % (6 of 6)" in capsys.readouterr().out


def keep(tmp_path, *readings):
    """What each measure of the video "two", whose serves are 5 and 6, reads."""
    (tmp_path / "data" / "two" / "kept.json").write_text(json.dumps(readings), encoding="utf-8")


def test_the_average_of_the_measures_is_told_and_the_mistakes_most_of_them_make(sheets, tmp_path, capsys):
    keep(tmp_path, [5], [5, 6], [5], [])
    assert measuring.main(DARTS, [*sheets, "--reread", "--times", "4", "--mistakes"]) == 0
    said = capsys.readouterr().out.splitlines()
    assert said[1] == "serves         83 % (5 of 6)"
    assert said[-2:] == ["1 mistakes", "two 6.00 s  serve missed"]  # 5 is missed once only


@pytest.mark.parametrize(
    "now, verdict, line",
    [
        # more of them half of the time
        (([5], [5, 6], [5], []), "SAME", "chance serves         +25 pp, 25 % (0.5 of 2) -> 50 % (1 of 2)"),
        # more of them every time
        (([5], [5, 6], [5, 6], [5]), "BETTER", "better serves         +50 pp, 25 % (0.5 of 2) -> 75 % (1.5 of 2)"),
    ],
)
def test_a_change_no_larger_than_chance_is_neither_better_nor_worse(sheets, tmp_path, capsys, now, verdict, line):
    before = str(tmp_path / "before.json")
    again = [*sheets[1:], "--reread", "--times", "4"]
    keep(tmp_path, [], [5], [5], [])
    measuring.main(DARTS, [*again, "--save", before])
    capsys.readouterr()
    keep(tmp_path, *now)
    assert measuring.main(DARTS, [*again, "--against", before]) == 0
    said = capsys.readouterr().out.splitlines()
    assert said[0] == verdict and line in said


def test_only_as_many_measures_are_compared(sheets, tmp_path, capsys):
    before = str(tmp_path / "before.json")
    measuring.main(DARTS, [*sheets, "--reread", "--times", "2", "--save", before])
    assert measuring.main(DARTS, [*sheets, "--reread", "--times", "3", "--against", before]) == 2
    assert "not of as many measures" in capsys.readouterr().err


def test_a_sport_that_cannot_read_again_says_so(sheets, capsys):
    with pytest.raises(SystemExit) as stop:
        measuring.main(Sport("darts", RATES, load, compare), [*sheets, "--reread"])
    assert stop.value.code == 2
    assert "cannot read an analysis again" in capsys.readouterr().err


def test_two_rates_do_not_share_a_name():
    with pytest.raises(ValueError, match="same name"):
        Sport("darts", (RATES[0], RATES[0]), load, compare)
    with pytest.raises(ValueError, match="called time"):
        Sport("darts", (Rate("time", "", "a", "b"),), load, compare)
