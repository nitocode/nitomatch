from types import SimpleNamespace as NS
import pytest


from nitomatch.sports.football.indoor_v2.policy import decisions, validate, shots  # noqa: E402


def test_eleven_blocked():
    cfg = NS(teams=[NS(size=None)] * 2, cameras=[NS(follows=False)] * 2, players_per_side=11)
    with pytest.raises(ValueError):
        validate(NS(config=lambda _: cfg), "match")


@pytest.mark.parametrize("per_side", [None, 5])
@pytest.mark.parametrize("squad", [None, 5, 7])
def test_site_squads(monkeypatch, per_side, squad):
    # a match prepared on the website: no squad size without substitutes, five plus the bench with them
    from nitomatch.sports.football.indoor_v2 import policy

    monkeypatch.setattr(policy.Calibration, "load", lambda _: NS(length_m=30.8, width_m=19.8, goal_width_m=3.1))
    cfg = NS(teams=[NS(size=squad)] * 2, cameras=[NS(follows=False)] * 2, players_per_side=per_side)
    assert validate(NS(config=lambda _: cfg, calibration_path=lambda *_: "cal.json"), "match") is cfg


def test_unknown_carrier():
    # somebody of the team, nobody knows who: events.py leaves "player" out
    owners = {i: ("a", "A", True) for i in range(25, 36)}
    events = [dict(type="pass", team="B", t=3.6), dict(type="interception", team="B", t=1)]
    assert decisions(events, owners, [], 0, 6)[0][1] == {"passe"}


def test_turnover():
    e = dict(type="pass", team="B", player="b", t=3.6)
    owners = {i: ("a", "A", True) if i < 30 else ("b", "B", True) for i in range(25, 36)}
    assert decisions([e], owners, [], 0, 6)[0][1] == {"interception"}
    assert decisions([e], {}, [], 0, 6)[0][1] == {"passe"}


def test_control():
    e = dict(type="interception", t=1, team="A", player="a")
    assert not decisions([e], {10: ("a", "A", True)}, [], 0, 4)[0]
    assert decisions([e], {k: ("a", "A", False) for k in range(10, 14)}, [], 0, 4)[0][0] == {"interception"}


def test_clock():
    assert decisions([dict(type="shot", t=2)], {}, [(1.95, "cam2")], 0, 4)[0] == {1: {"tir"}}


def test_goalward(tmp_path):
    cal = NS(length_m=32, width_m=20, goal_width_m=3, to_pitch=lambda x: x)
    f = tmp_path / "ball.csv"
    for y, expected in [(10, [0.04]), (15, [])]:
        f.write_text(
            "frame,kind,conf,x1,x2,y2\n"
            + "".join(f"{i},ball,0.8,{x},{x},{y}\n" for i, x in enumerate([3.8, 4, 3.4, 2.8, 2.2]))
        )
        assert list(shots(f, cal, 25, 0)) == expected


def test_missing_weights(monkeypatch):
    from nitomatch.sports.football.indoor_v2 import weights

    monkeypatch.delenv("NITOMATCH_INDOOR_WEIGHTS", raising=False)
    with pytest.raises(RuntimeError):
        weights()
