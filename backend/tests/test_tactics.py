"""Tactical coaching rules (nitobad/tactics.py) and the knowledge base that words them."""

from types import SimpleNamespace

import numpy as np
import yaml

from nitobad.coach import Coach, load_knowledge
from nitobad.config import KNOWLEDGE_DIR
from nitobad.court import NET_Y
from nitobad.events import Hit, Rally
from nitobad.tactics import LEVELS

N = 6000
KB = load_knowledge()


def coach(rallies, doubles=True) -> Coach:
    """A coach on four standing players (0, 1 = side A; 2, 3 = side B), without video."""
    c = Coach.__new__(Coach)
    c.kb, c.th = KB, KB["thresholds"]
    c.fps, c.n, c.doubles, c.rallies = 30.0, N, doubles, rallies

    def player(pid, name, y):
        pos = np.tile([1.5 + 3.0 * (pid % 2), y], (N, 1)).astype(float)
        return SimpleNamespace(
            pid=pid, side=pid // 2, name=name, pos=pos, observed=np.ones(N, bool), motion=np.zeros(N)
        )

    players = [
        player(0, "Ana", NET_Y - 2.3),
        player(1, "Bob", NET_Y - 5.0),
        player(2, "Cleo", NET_Y + 3.6),
        player(3, "Dan", NET_Y + 5.0),
    ]
    c.a = SimpleNamespace(players=players, team_names=["Team A", "Team B"], formations=None, mode="doubles")
    c.players = {p.pid: p for p in players}
    return c


def rally(index, shots, winner, reason="winner") -> Rally:
    """shots: (pid, shot[, extra Hit fields]); the first one is the serve."""
    start = 600 * index + 100
    hits = []
    for k, (pid, shot, *extra) in enumerate(shots):
        fields = {"hitter_depth": 2.8, **(extra[0] if extra else {})}
        hits.append(Hit(frame=start + 25 * k, pid=pid, side=pid // 2, score=1.0, shot=shot, serve=k == 0, **fields))
    return Rally(index=index, start=start, end=hits[-1].frame + 30, hits=hits, winner_side=winner, reason=reason)


def ids(items, kind):
    return [it.id for it in items if it.kind == kind]


# ------------------------------------------------------------------ start of the rally
def test_lifting_the_return_of_a_low_serve_is_a_tip():
    rallies = [
        rally(0, [(0, "serve_short"), (2, "lift"), (1, "smash")], 0),
        rally(1, [(0, "serve_short"), (2, "lift"), (1, "smash")], 0),
        rally(2, [(0, "serve_short"), (2, "net_shot"), (0, "lift")], 1),
    ]
    m, items = coach(rallies)._tactics_player(2)
    assert "serve_return" in ids(items, "tip")
    it = next(it for it in items if it.id == "serve_return")
    assert it.params["bad"] == 2 and it.params["n"] == 3
    assert len(it.evidence) == 2  # the two lifted returns, to watch again
    assert m["return_lift_share"] == 0.67


def test_returns_kept_low_are_a_strength_and_a_long_serve_does_not_count():
    rallies = [
        rally(i, [(0, "serve_short"), (2, shot), (1, "lift")], 1)
        for i, shot in enumerate(["push", "net_shot", "drive"])
    ]
    rallies.append(rally(3, [(0, "serve_long"), (2, "clear", {"hitter_depth": 5.5}), (1, "clear")], 1))
    m, items = coach(rallies)._tactics_player(2)
    assert "serve_return" in ids(items, "good")
    assert m["return_lift_share"] == 0.0


def test_receiver_standing_far_behind_the_service_line():
    rallies = [rally(i, [(0, "serve_short"), (2, "push"), (1, "lift")], 1) for i in range(3)]
    m, items = coach(rallies)._tactics_player(2)  # Cleo waits 3.6 m from the net
    assert "receive_position" in ids(items, "tip")
    assert m["receive_depth_m"] == 3.6
    m, items = coach(rallies)._tactics_player(0)  # Ana serves 2.3 m from the net: at the line
    assert "serve_position" in ids(items, "good")


def test_error_on_the_return_and_lifted_return_explain_the_point():
    c = coach([])
    lost = rally(0, [(0, "serve_short"), (2, "net_shot")], 0, reason="net")
    assert [x["id"] for x in c._start_causes(lost, 0, 1)] == ["return_fault"]
    lifted = rally(1, [(0, "serve_short"), (2, "lift"), (1, "smash")], 0)
    assert [x["id"] for x in c._start_causes(lifted, 0, 1)] == ["lifted_return"]
    # the side that won the point is not blamed for its return
    assert c._start_causes(lifted, 1, 0) == []


# ------------------------------------------------------------------ initiative
def test_the_side_that_lifts_first_and_loses():
    rallies = [
        rally(0, [(0, "serve_short"), (2, "lift"), (1, "smash")], 0),
        rally(1, [(0, "serve_short"), (3, "push"), (0, "net_shot"), (2, "lift"), (1, "smash")], 0),
        rally(2, [(2, "serve_short"), (0, "lift"), (3, "smash")], 1),
    ]
    c = coach(rallies)
    m, items = c._tactics_team(1, [])
    assert "first_lift" in ids(items, "tip") and m["first_lift_share"] == 0.67
    it = next(it for it in items if it.id == "first_lift")
    assert (it.params["mine"], it.params["n"], it.params["lost"]) == (2, 3, 2)
    assert "first_lift" in ids(c._tactics_team(0, [])[1], "good")


def test_clearing_high_shuttles_instead_of_attacking():
    up = {"contact": "overhead"}
    rallies = [
        rally(i, [(0, "serve_short"), (2, "push"), (0, "lift"), (3, "clear", up), (1, "smash")], 0) for i in range(2)
    ]
    m, items = coach(rallies)._tactics_player(3)
    assert "attack_choice" in ids(items, "tip") and m["high_attack_share"] == 0.0
    # in singles the clear builds the rally: two of two is not enough to say anything
    assert "attack_choice" not in ids(coach(rallies, doubles=False)._tactics_player(3)[1], "tip")


def test_points_lost_within_four_shots():
    rallies = [rally(i, [(0, "serve_short"), (2, "lift"), (1, "smash")], 0) for i in range(4)]
    rallies.append(rally(4, [(0, "serve_short"), (2, "push"), (0, "push"), (3, "push"), (1, "lift"), (2, "smash")], 1))
    _, items = coach(rallies)._tactics_team(1, [])
    assert "short_rallies" in ids(items, "tip")
    assert "short_rallies" not in ids(coach(rallies)._tactics_team(0, [])[1], "tip")


# ------------------------------------------------------------------ level, advice, plan
def test_level_from_the_measures():
    c = coach([])
    weak = {"smash_max_kmh": 120, "lift_depth_m": 4.0, "net_clear_m": 0.5, "error_rate": 0.2}
    strong = {"smash_max_kmh": 280, "lift_depth_m": 5.6, "net_clear_m": 0.15, "error_rate": 0.03}
    assert c._level(weak)["value"] == "beginner"
    assert c._level(strong)["value"] == "advanced"
    assert c._level({**weak, "smash_max_kmh": 280, "lift_depth_m": 5.6})["value"] == "intermediate"
    assert c._level({"smash_max_kmh": 280}) is None  # one measure says too little


def test_advice_follows_the_level():
    c = coach([])
    rule = KB["rules"]["serve_return"]
    for level in LEVELS:
        advice, levels = c._advice(rule, level, None, {})
        assert advice == levels[level] and set(levels) == set(LEVELS)
    assert len({c._advice(rule, level, None, {})[0]["fr"] for level in LEVELS}) == 3
    advice, levels = c._advice(KB["rules"]["stance_width"], "beginner", None, {})
    assert advice and levels is None  # one advice for everybody


def test_game_plan_plays_on_the_opponents_weaknesses():
    rallies = [rally(i, [(0, "serve_short"), (2, "lift"), (1, "smash")], 0) for i in range(3)]
    c = coach(rallies)
    items = c._tactics_player(2)[1] + c._tactics_team(1, [])[1]
    plan = c._plan(0, items)
    assert plan and plan[0]["kind"] == "exploit"
    text = " ".join(p["text"]["en"] for p in plan)
    assert "Cleo" in text and "{" not in text  # names the player, every placeholder filled
    # lifted returns and "lifts first" are one theme: said once
    assert len([p for p in plan if p["id"] in ("serve_return", "first_lift")]) == 1
    assert c._plan(1, items) == []  # nothing measured against side A


# ------------------------------------------------------------------ knowledge base
def _text(node) -> bool:
    return isinstance(node, dict) and all(isinstance(node.get(lang), str) and node[lang] for lang in ("fr", "en"))


def test_every_rule_is_worded_in_both_languages_and_for_every_level():
    for rid, rule in KB["rules"].items():
        assert _text(rule["title"]), rid
        said = [k for k in rule if k.split("_")[0] in ("tip", "good", "exploit", "use")]
        assert said, rid
        for key in said:
            assert _text(rule[key]), (rid, key)
        for key in [k for k in rule if k.split("_")[0] == "advice" and k != "advice_from"]:
            node = rule[key]
            if "fr" in node:
                assert _text(node), (rid, key)
            else:
                assert set(node) == set(LEVELS) and all(_text(node[lv]) for lv in LEVELS), (rid, key)
    for group in ("outcome", "causes"):
        for cid, node in KB["points"][group].items():
            assert _text(node), cid
    # causes that borrow the advice of another rule point at one that has some
    for cid, ref in KB["rules"]["loss_pattern"]["advice_from"].items():
        rid, _, case = ref.partition(".")
        assert (f"advice_{case}" if case else "advice") in KB["rules"][rid], (cid, ref)
    # every cause that can be counted as a loss pattern exists
    assert set(KB["rules"]["loss_pattern"]["causes"]) <= set(KB["points"]["causes"])
    assert set(KB["levels"]["marks"]) and all(len(v) == 2 for v in KB["levels"]["marks"].values())


def test_no_key_is_written_twice_in_the_knowledge_base():
    """YAML keeps the last of two equal keys without a word: a threshold would silently change."""

    class Strict(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
        twice = {k for k in keys if keys.count(k) > 1}
        assert not twice, f"line {node.start_mark.line + 1}: {sorted(twice)}"
        return yaml.SafeLoader.construct_mapping(loader, node, deep)

    Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    for name in ("coaching.yaml", "positioning.yaml", "shots.yaml"):
        with open(KNOWLEDGE_DIR / name, encoding="utf-8") as fh:
            yaml.load(fh, Loader=Strict)  # noqa: S506 (a SafeLoader subclass)
