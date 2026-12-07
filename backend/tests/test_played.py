"""How a shot was played: where it went, the finer names (half smash, slices, spinning net
shot) and the HUD line that says it."""
import numpy as np

from nitobad.events import EventAnalyzer, Hit, Rally, racket_hands
from nitobad.i18n import shot_details, shot_label


class _Player:
    def __init__(self, pid):
        self.pid = pid


def analyzer(feats=None):
    ev = EventAnalyzer.__new__(EventAnalyzer)     # the rules need no video
    ev.a = type("A", (), {"players": [_Player(0), _Player(1)]})()
    ev._feat = feats or {}
    return ev


def hit(frame, shot, pid=0, **kw):
    return Hit(frame=frame, pid=pid, side=pid, score=1.0, shot=shot, **kw)


def variants(hits, feats=None):
    analyzer(feats)._variants([Rally(index=0, start=0, end=1000, hits=hits)])
    return [h.label for h in hits]


def test_course_is_read_across_the_court():
    start = np.array([1.0, 2.0])
    assert EventAnalyzer._course(start, np.array([1.8, 11.0])) == "straight"
    assert EventAnalyzer._course(start, np.array([3.2, 11.0])) == "middle"      # ends on the centre line
    assert EventAnalyzer._course(start, np.array([5.2, 11.0])) == "cross"
    assert EventAnalyzer._course(np.array([3.0, 2.0]), np.array([5.2, 9.0])) == "cross"   # from the middle to a side
    assert EventAnalyzer._course(start, None) == ""
    assert EventAnalyzer._course(start, np.array([np.nan, np.nan])) == ""


def test_side_of_the_stroke_follows_the_racket_hand_and_the_contact_height():
    ev = analyzer()
    for handed, lat, contact, height, expected in (
            ("right", 0.5, "body", "mid", "forehand"), ("right", -0.4, "body", "mid", "backhand"),
            ("right", 0.0, "low", "low", "backhand"),             # in front of the body: covered with the backhand
            ("left", -0.4, "body", "mid", "forehand"), ("left", 0.5, "low", "low", "backhand"),
            ("right", 0.1, "overhead", "high", "forehand"), ("right", -0.5, "overhead", "high", "around_head"),
            ("left", 0.5, "overhead", "", "around_head"),
            ("right", -0.5, "overhead", "mid", "backhand"),       # "overhead" by the posture, measured below the tape
            ("right", None, "overhead", "high", "")):             # the camera does not tell
        ev.handed = {0: handed}
        ev._lateral = lambda h, fl, lat=lat: lat
        ev._back_to_net = lambda h: False
        assert ev._stroke(hit(10, "drop", contact=contact, height=height), None) == expected


def test_racket_hand_is_right_unless_the_left_clearly_wins_or_the_user_chose():
    votes = {0: [6, 2], 1: [3, 0], 2: [5, 4], 3: [0, 9]}     # {pid: [left, right]}
    assert racket_hands(votes) == {0: "left", 1: "right", 2: "right", 3: "right"}
    # the user's choice wins over the votes, both ways; an unknown player or hand is ignored
    chosen = {1: "left", 0: "right", 7: "left", 3: "both"}
    assert racket_hands(votes, chosen) == {0: "right", 1: "left", 2: "right", 3: "right"}


def test_half_smash_is_slow_for_a_smash_or_for_this_player():
    # no reference yet (two smashes): only the absolute speed counts
    assert variants([hit(10, "smash", speed_kmh=140), hit(40, "smash", speed_kmh=230)]) == ["half_smash", "smash"]
    # a player whose best smashes leave at 300 km/h: 190 is a half smash for him, not for a slower hitter
    fast = [hit(10 * k, "smash", speed_kmh=v) for k, v in enumerate((300, 300, 260, 190))]
    slow = [hit(500 + 10 * k, "smash", pid=1, speed_kmh=v) for k, v in enumerate((200, 195, 190))]
    assert variants(fast + slow) == ["smash", "smash", "smash", "half_smash", "smash", "smash", "smash"]
    # a smash whose speed was not measured stays a smash
    assert variants([hit(10, "smash")]) == ["smash"]


def test_a_cross_court_drop_is_a_slice():
    over = dict(contact="overhead", course="cross")
    assert variants([hit(10, "drop", stroke="forehand", **over)]) == ["slice"]
    assert variants([hit(10, "drop", stroke="around_head", **over)]) == ["reverse_slice"]
    assert variants([hit(10, "drop", stroke="backhand", **over)]) == ["drop"]          # the picture does not tell
    assert variants([hit(10, "drop", stroke="forehand", contact="overhead", course="straight")]) == ["drop"]
    assert variants([hit(10, "drop", stroke="", **over)]) == ["drop"]                  # side of the stroke unknown


def test_a_tight_straight_net_shot_spins():
    tight = {"land": 0.9, "apex": 1.8}
    assert variants([hit(10, "net_shot", course="straight", hitter_depth=1.5)], {10: tight}) == ["net_spin"]
    assert variants([hit(10, "net_shot", course="cross", hitter_depth=1.5)], {10: tight}) == ["net_shot"]
    assert variants([hit(10, "net_shot", course="straight", hitter_depth=1.5)], {10: {"land": 2.0}}) == ["net_shot"]
    assert variants([hit(10, "net_shot", course="straight", hitter_depth=1.5)]) == ["net_shot"]   # fall not measured
    assert variants([hit(10, "net_shot", course="straight", hitter_depth=4.0)], {10: tight}) == ["net_shot"]


def test_unseen_hits_get_no_variant():
    h = hit(10, "smash", speed_kmh=120, inferred=True)
    assert variants([h]) == ["smash"]


def test_every_name_shown_has_a_label_in_both_languages():
    for name in ("half_smash", "slice", "reverse_slice", "net_spin", "net_kill", "net_shot", "block", "clear", "push"):
        for lang in ("fr", "en"):
            assert shot_label(name, lang) not in ("", "?")


def test_hud_line_says_how_the_shot_was_played():
    lift = hit(10, "lift", contact="low", stroke="backhand", course="straight", height="low")
    assert shot_details(lift, "en") == "BACKHAND · STRAIGHT · LOW CONTACT"
    assert shot_details(lift, "fr") == "REVERS · DROIT · CONTACT BAS"
    # an overhead stroke: no contact height; a smash shows the jump
    drop = hit(10, "drop", contact="overhead", stroke="around_head", course="cross", height="high")
    assert shot_details(drop, "en") == "AROUND THE HEAD · CROSS"
    smash = hit(10, "smash", contact="overhead", stroke="forehand", course="straight", height="high", jump_m=0.52)
    assert shot_details(smash, "en") == "FOREHAND · STRAIGHT · 52 CM JUMP"
    assert shot_details(smash, "fr") == "COUP DROIT · DROIT · SAUT 52 CM"
    # nothing known: nothing shown
    assert shot_details(hit(10, "drive", contact="body"), "en") == ""


# ------------------------------------------------- two hits in a row by the same side
def _track(xs):
    """An analyzer whose shuttle moves along the court (image x) as given, one value per frame;
    None: not seen. Side A is on the left of the picture, side B on the right."""
    ev = EventAnalyzer.__new__(EventAnalyzer)
    ev.fps, ev.k = 30.0, 3
    ev.a = type("A", (), {"height": 1080})()
    ev.toward_b = np.array([1.0, 0.0])
    ev.vis = np.array([x is not None for x in xs])
    ev.xy = np.array([[x if x is not None else np.nan, 500.0] for x in xs])
    return ev


def test_a_shuttle_that_never_came_back_was_not_sent_back():
    away = [300 + 12 * f for f in range(40)]                      # hit by A, flies to side B and keeps going
    assert _track(away)._never_came_back(0, 39, side=0)
    assert not _track(away)._never_came_back(0, 39, side=1)       # for side B it never left: nothing to conclude
    back = away[:20] + [away[19] - 14 * f for f in range(1, 21)]  # ... sent back by B halfway
    assert not _track(back)._never_came_back(0, 39, side=0)
    hidden = away[:12] + [None] * 14 + away[26:]                  # not watched for half a second: a reply may hide there
    assert not _track(hidden)._never_came_back(0, 39, side=0)
    still = [300 + f for f in range(40)]                          # it hardly moved along the court
    assert not _track(still)._never_came_back(0, 39, side=0)
