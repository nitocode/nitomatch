"""What a volleyball team is told to work on: its statistics judged against knowledge/volleyball/coaching.yaml."""

import string

import pytest
import volleyball_story as story

from nitomatch.sports.volleyball import advice, score, stats


def advised(events, level="club", names=None, players=None, net=None):
    events = score.correct(events, [])
    score.count(events)
    score.results(events)
    return advice.advise(stats.teams(events), players or {}, events, level, names, net)


def rules_of(found, team):
    return [item["rule"] for item in found if item["team"] == team]


def test_a_short_video_gives_no_advice():
    assert advised(story.story()) == []
    assert advised([]) == []


def test_missed_serves_are_told_with_the_figures_in_both_languages():
    found = advised(story.weak_against_strong())
    serve = next(item for item in found if item["id"] == "A.serve_errors")
    assert (serve["rule"], serve["team"], serve["theme"], serve["good"]) == ("serve_errors", "A", "serve", False)
    assert serve["finding"]["en"].startswith(
        "Team A missed 8 serves out of 26 (31%): a team of this level misses about 12%"
    )
    assert serve["finding"]["fr"].startswith("L'équipe A a manqué 8 services sur 26 (31 %) : à ce niveau")
    assert "12 %" in serve["finding"]["fr"]
    assert serve["advice"]["en"] and serve["drill"]["fr"]
    assert set(serve) == {"id", "rule", "team", "theme", "good", "finding", "advice", "drill"}


def test_the_names_the_owner_gave_are_used():
    found = advised(story.weak_against_strong(), names={"A": "Levallois", "B": "Istanbul"})
    block = next(item for item in found if item["id"] == "A.block_absent")
    assert block["finding"]["en"] == (
        "The opponent scored on 24 of its 30 attacks (80%) and Levallois's block touched 0 balls."
    )
    assert block["finding"]["fr"].endswith("(80 %) et le contre de Levallois a touché 0 ballons.")
    assert next(item for item in found if item["id"] == "B.attack_good")["finding"]["en"].startswith("Istanbul scored")
    jumps = advised(story.two_touches(), "beginner", {"A4": "Léa"}, {"A4": {"jumps": 40}, "A5": {"jumps": 12}})
    told = next(item for item in jumps if item["rule"] == "jumps")
    assert told["finding"]["en"].startswith("Léa jumped 40 times (80 per set)")
    assert told["theme"] == "physical" and "drill" not in told


def test_points_to_work_on_first_strengths_last_and_not_too_many():
    found = advised(story.weak_against_strong())
    goods = [item["good"] for item in found]
    assert goods == sorted(goods)
    assert len({item["id"] for item in found}) == len(found)
    for team in "AB":
        mine = [item for item in found if item["team"] == team]
        assert len(mine) <= advice.KEEP
        assert sum(not item["good"] for item in mine) <= advice.KEEP_WORK
    # B scores on everything: its strengths are told, and the one thing its setter does too much
    assert set(rules_of(found, "B")) >= {"serve_aces", "side_out_good", "break_good", "attack_good", "block_good"}
    assert "one_zone" in rules_of(found, "B")
    # A: what costs most comes before what costs less
    work = rules_of(found, "A")
    assert work.index("serve_errors") < work.index("reception_errors")


def test_the_level_changes_what_is_usual():
    # 3 serves missed out of 15 (20%): too many for a club team and for professional women, usual for professional men
    events = story.match(
        [
            (3, "A", "B", "serve_error", [("A1", "serve")], 1.0),
            (12, "A", "A", "kill", [("A1", "serve"), ("B2", "reception"), ("B3", "free_ball"), ("A4", "attack")], 1.0),
        ]
    )
    assert "serve_errors" in rules_of(advised(events, None), "A")  # no level said: club
    assert "serve_errors" in rules_of(advised(events, "nonsense"), "A")
    assert "serve_errors" in rules_of(advised(events, "pro", net="women"), "A")
    assert "serve_errors" not in rules_of(advised(events, "pro", net="men"), "A")
    assert "serve_errors" not in rules_of(advised(events, "pro", net=2.43), "A")
    told = next(item for item in advised(events, "pro", net="women") if item["rule"] == "serve_errors")
    assert "about 10%" in told["finding"]["en"]


def test_beginners_are_told_to_play_in_three_touches():
    assert "three_touches" in rules_of(advised(story.two_touches(), "beginner"), "A")
    assert "three_touches" not in rules_of(advised(story.two_touches(), "club"), "A")
    # ...and nobody asks beginners to set their middle
    assert "middle_unused" in rules_of(advised(story.given_away(), "club"), "A")
    assert "middle_unused" not in rules_of(advised(story.given_away(), "beginner"), "A")


def test_a_run_is_told_with_the_score_seen_by_the_team():
    found = advised(story.given_away())
    lost = next(item for item in found if item["id"] == "A.run_against")
    assert "10 points in a row (from 0-0 to 0-10)" in lost["finding"]["en"]
    won = next(item for item in found if item["id"] == "A.run_for")
    assert "5 points de suite (de 0-10 à 5-10)" in won["finding"]["fr"]
    theirs = next(item for item in found if item["id"] == "B.run_for")
    assert "(from 0-0 to 10-0)" in theirs["finding"]["en"]


def test_points_given_are_told_after_the_errors_themselves():
    found = advised(story.given_away())
    given = next(item for item in found if item["rule"] == "given_points")
    assert "5 of the opponent's 10 points" in given["finding"]["en"]
    assert "(50 %) : 5 services, 0 attaques, 0 autres" in given["finding"]["fr"]
    work = [item for item in found if item["team"] == "A" and not item["good"]]
    assert work[-1]["rule"] == "given_points"


def test_statistics_may_come_as_they_are_in_the_file():
    events = score.correct(story.weak_against_strong(), [])
    score.count(events)
    plain = advice.advise(stats.teams(events), {}, events, "club")
    wrapped = [{"id": team, "stats": figures} for team, figures in zip("AB", stats.teams(events))]
    assert advice.advise(wrapped, {"A4": {"stats": {"jumps": None}}}, events, "club") == plain


def test_every_rule_of_the_file_can_speak(monkeypatch):
    """Three matches make every rule fire at least once: a text whose placeholder the engine does not fill would
    fail here, not in front of a user."""
    monkeypatch.setattr(advice, "KEEP", 99)
    monkeypatch.setattr(advice, "KEEP_WORK", 99)
    found = advised(story.weak_against_strong(), "club")
    found += advised(story.two_touches(), "beginner", players={"A4": {"jumps": 40}})
    found += advised(story.given_away(), "club")
    rules = stats.knowledge()["rules"]
    assert {item["rule"] for item in found} == set(rules)
    for item in found:
        assert item["theme"] == rules[item["rule"]]["theme"]
        assert item["good"] == bool(rules[item["rule"]].get("good"))
        assert ("drill" in item) == ("drill" in rules[item["rule"]])
        for part in ("finding", "advice", "drill"):
            for text in item.get(part, {}).values():
                assert text and "{" not in text and "None" not in text
                assert text[0] == text[0].upper()


def test_numbers_are_written_as_each_language_does():
    assert (advice.percent(0.314, "en"), advice.percent(0.314, "fr")) == ("31%", "31 %")
    assert (advice.number(4.25, "en"), advice.number(4.25, "fr"), advice.number(80.4, "fr", 0)) == ("4.2", "4,2", "80")
    assert advice.team_name({"A": "Levallois"}, "A", "fr") == "Levallois"
    assert (advice.team_name({}, "B", "en"), advice.team_name(None, "B", "fr")) == ("Team B", "l'équipe B")
    assert (advice.player_name({"A4": "Léa"}, "A4"), advice.player_name({}, "A4")) == ("Léa", "A4")


@pytest.mark.parametrize("part", ["finding", "advice", "drill"])
def test_the_texts_of_the_file_are_in_both_languages(part):
    for name, rule in stats.knowledge()["rules"].items():
        if part not in rule:
            continue
        fields = {lang: {f for _, f, _, _ in string.Formatter().parse(rule[part][lang]) if f} for lang in ("en", "fr")}
        # a zone is said another way in French ("à l'aile gauche", "Depuis l'aile gauche")
        same = {
            lang: {f.replace("zone_to", "zone").replace("zone_from", "zone") for f in fields[lang]} for lang in fields
        }
        assert same["en"] == same["fr"], name
