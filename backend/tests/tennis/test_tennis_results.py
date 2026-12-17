"""What the tennis engine makes of the points: shot names (direction, depth), the advice, the settings a job takes and
what can be corrected without a new analysis, and the routes."""

import io

import numpy as np
import pytest

from nitomatch.sports.tennis import advice, shots
from nitomatch.sports.tennis.analyse import TennisSettings
from nitomatch.sports.tennis.court import LENGTH, NET_Y, WIDTH

CORNERS = [[219.9, 597.7], [1783.6, 624.6], [1149.3, 369.1], [810.1, 364.5]]


def test_direction_of_a_shot():
    # hit from the right of end A towards the left of the far half: cross-court
    assert shots.direction(np.array([WIDTH - 2, -0.5]), (2.0, LENGTH - 3), 0) == "cross"
    assert shots.direction(np.array([WIDTH - 2, -0.5]), (WIDTH - 2.5, LENGTH - 3), 0) == "line"
    assert shots.direction(np.array([WIDTH - 2, -0.5]), (WIDTH / 2, LENGTH - 3), 0) == "middle"


def test_depth_of_a_bounce():
    assert shots.depth((5.0, NET_Y + 3), 0) == "short"
    assert shots.depth((5.0, LENGTH - 1), 0) == "deep"
    assert shots.depth((5.0, NET_Y + 8), 0) == "middle"
    assert shots.depth((5.0, 1.0), 1) == "deep"  # from the far end, towards the camera


def _ratio(num, n):
    return {"value": num / n if n else None, "num": num, "n": n}


def _player(**over):
    p = {
        "points_won": 20,
        "points": 40,
        "first_serve_in": _ratio(10, 20),
        "double_faults": _ratio(1, 20),
        "aces": 0,
        "won_on_first": _ratio(6, 10),
        "won_on_second": _ratio(4, 10),
        "return_won": _ratio(10, 20),
        "winners": 5,
        "errors": 8,
        "shots": {},
        "speed": {},
        "depth": {"short": 2, "middle": 10, "deep": 8, "n": 20},
        "direction": {"cross": 10, "middle": 6, "line": 4, "angle": 0, "n": 20},
        "return_depth": {"short": 1, "middle": 5, "deep": 2, "n": 8},
        "net_clearance": {"value": 0.9, "n": 20},
        "behind_baseline": {"value": 1.0, "n": 30},
        "off_centre": {"value": 0.8, "n": 30},
        "at_net": _ratio(8, 40),
        "run_per_point": {"value": 12.0, "n": 40},
    }
    p.update(over)
    return p


def test_a_weak_first_serve_is_advised_in_both_languages():
    got = advice.for_player(_player(first_serve_in=_ratio(8, 20)), "club")
    first = [a for a in got if a["id"] == "first_serve_low"]
    assert first and first[0]["kind"] == "work"
    assert "40 %" in first[0]["fr"]["finding"] and "40%" in first[0]["en"]["finding"]


def test_no_advice_on_too_few_serves():
    got = advice.for_player(_player(first_serve_in=_ratio(1, 5)), "club")
    assert not [a for a in got if a["id"].startswith("first_serve")]


def test_flat_and_short_balls():
    got = {a["id"] for a in advice.for_player(
        _player(net_clearance={"value": 0.2, "n": 20}, depth={"short": 10, "middle": 8, "deep": 2, "n": 20}), "club"
    )}  # fmt: skip
    assert {"too_flat", "too_short"} <= got


def test_every_rule_has_its_texts():
    kb = advice.knowledge()
    for rule_id, rule in kb["rules"].items():
        for lang in ("en", "fr"):
            assert set(rule[lang]) == {"finding", "advice", "drill"}, rule_id
    for level in advice.LEVELS:
        assert set(kb["levels"][level]) >= {"first_serve_in", "double_faults", "won_on_second"}


def test_settings_are_checked():
    s = TennisSettings.from_dict({"corners": CORNERS, "format": 2, "score_start": {"games": [3, 2], "server": "B"}})
    assert s.fmt().final_tiebreak == 10
    start = s.start()
    assert all(st.games == (3, 2) and st.server == 1 for st in start)
    assert len(start) == 2  # the ends are not known: both are tried
    s = TennisSettings.from_dict({"corners": CORNERS, "near_at_start": "B"})
    assert [st.flipped for st in s.start()] == [True, True]  # the server unknown, the ends known
    with pytest.raises(ValueError):
        TennisSettings.from_dict({"corners": CORNERS[:3]})
    with pytest.raises(ValueError):
        TennisSettings.from_dict({"corners": CORNERS, "format": 9})


def test_routes(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from nitomatch.sports.tennis.api import build_router
    from nitomatch.sports.tennis.jobs import CORRECTABLE, TennisStore

    store = TennisStore(tmp_path / "tennis")
    app = FastAPI()
    app.include_router(build_router(store))
    c = TestClient(app)
    assert c.get("/api/tennis/jobs").json() == []
    r = c.post("/api/tennis/jobs", files={"file": ("notes.txt", io.BytesIO(b"x"), "text/plain")})
    assert r.status_code == 400
    assert c.get("/api/tennis/jobs/abcdef123456").status_code == 404
    assert "point_overrides" in CORRECTABLE and "corners" not in CORRECTABLE
