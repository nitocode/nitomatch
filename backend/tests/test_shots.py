"""Shot type rules (EventAnalyzer._rule): what a flight looks like for each stroke."""

from nitobad.events import EventAnalyzer, Hit, Rally

R = Rally(index=0, start=0, end=100)
EV = EventAnalyzer.__new__(EventAnalyzer)  # the rules need no video


def shot(contact, direction, f, prev=None, td=4.0, v=0.0, depth=4.0, last=False, rally=R):
    h = Hit(
        frame=10,
        pid=0,
        side=0,
        score=1.0,
        contact=contact,
        direction=direction,
        target_depth=td,
        speed_kmh=v,
        hitter_depth=depth,
    )
    nxt = None if last else Hit(frame=40, pid=2, side=1, score=1.0)
    return EV._rule(h, prev, nxt, rally, f)


def prev_shot(name, v=0.0):
    return Hit(frame=0, pid=2, side=1, score=1.0, shot=name, speed_kmh=v)


def test_what_the_owner_says_of_a_shot_wins_over_the_rules():
    from types import SimpleNamespace

    ev = EventAnalyzer.__new__(EventAnalyzer)
    ev.a = SimpleNamespace(
        players=[SimpleNamespace(side=0), SimpleNamespace(side=0), SimpleNamespace(side=1), SimpleNamespace(side=1)]
    )
    ev.hit_overrides = {
        "10": {"shot": "half_smash", "pid": None},
        "40": {"shot": None, "pid": 3},
        "70": {"shot": "not a shot", "pid": 9},
    }
    hits = [
        Hit(frame=10, pid=0, side=0, score=1.0, shot="drop", variant="slice", speed_kmh=180.0),
        Hit(frame=40, pid=2, side=1, score=1.0, shot="lift"),
        Hit(frame=70, pid=1, side=0, score=1.0, shot="smash"),
        Hit(frame=95, pid=2, side=1, score=1.0, shot="block"),
    ]
    ev._review([Rally(index=0, start=0, end=100, hits=hits)])
    a, b, c, d = hits
    # the name shown is the one given; the stroke the rules reason on follows it, the measures stay
    assert (a.label, a.shot, a.variant, a.kind, a.speed_kmh, a.reviewed) == (
        "half_smash",
        "smash",
        "half",
        "smash",
        180.0,
        True,
    )
    assert (b.pid, b.side, b.shot, b.reviewed) == (3, 1, "lift", True)  # another player, the same shot
    assert (c.pid, c.shot, c.reviewed) == (1, "smash", False)  # nothing of it can be used
    assert not d.reviewed
    assert a.to_json(30.0)["reviewed"] is True and d.to_json(30.0)["reviewed"] is False


def test_smash_is_fast_and_down():
    assert shot("overhead", "down", {"dt": 0.45, "elev": -6, "z0": 2.6, "apex": 2.6}, v=250) == "smash"


def test_flat_fast_shot_from_head_height_is_a_drive():
    assert shot("overhead", "flat", {"dt": 0.43, "elev": 9, "z0": 1.8, "apex": 2.2}) == "drive"


def test_flat_fast_overhead_shot_to_the_back_is_a_drive():
    # measured: 126 km/h, flat, played at body height 4.4 m from the net 0.67 s later
    f = {"dt": 0.67, "elev": -1.3, "z0": 3.4, "apex": 3.4, "v_fit": 126, "v_end": 30, "reply": True, "src": "3d"}
    assert shot("overhead", "flat", f, v=126, td=4.4) == "drive"


def test_drive_cut_off_at_the_net_is_still_a_drive():
    # measured (reviewed by players): a return of serve hit flat at head height from 2.9 m, 132 km/h,
    # cut off by the server 2.6 m from the net half a second later. Left alone it would have
    # come down in the rear court: where it was taken does not make it a drop.
    f = {
        "dt": 0.53,
        "elev": -1.2,
        "z0": 2.0,
        "apex": 2.0,
        "v_fit": 132,
        "v_end": 29,
        "reply": True,
        "src": "3d",
        "land": 5.4,
    }
    assert shot("overhead", "flat", f, v=132, td=2.64, depth=2.9) == "drive"


def test_fast_drop_from_the_rear_court_falls_in_the_forecourt():
    # measured: 118 km/h off the racket from the rear court, taken 3 m from the net 0.83 s later;
    # it slows down and would come down by the short service line: a (fast) drop, not a drive
    f = {
        "dt": 0.83,
        "elev": -2.8,
        "z0": 2.69,
        "apex": 2.69,
        "v_fit": 118,
        "v_end": 23,
        "reply": True,
        "src": "3d",
        "land": 2.4,
    }
    assert shot("overhead", "flat", f, v=118, td=3.0, depth=5.9) == "drop"
    # as fast and flat as a drive, but short of the middle of the court: a drop
    f = {
        "dt": 0.53,
        "elev": -1.4,
        "z0": 2.0,
        "apex": 2.0,
        "v_fit": 125,
        "v_end": 28,
        "reply": True,
        "src": "3d",
        "land": 1.8,
    }
    assert shot("overhead", "flat", f, v=125, td=2.6) == "drop"


def test_soft_shot_falling_in_the_forecourt_is_not_a_drive():
    f = {
        "dt": 0.9,
        "elev": 4.0,
        "z0": 1.3,
        "apex": 1.6,
        "v_fit": 55,
        "v_end": 20,
        "reply": True,
        "src": "3d",
        "land": 1.5,
    }
    assert shot("body", "flat", f, v=55, td=3.2, depth=4.5) == "drop"
    assert shot("body", "flat", f, v=55, td=3.2, depth=2.8) == "net_shot"
    # the same contact, fast: it carries, a drive
    f = {
        "dt": 0.5,
        "elev": 4.0,
        "z0": 1.3,
        "apex": 1.6,
        "v_fit": 120,
        "v_end": 30,
        "reply": True,
        "src": "3d",
        "land": 5.0,
    }
    assert shot("body", "flat", f, v=120, td=4.4, depth=4.5) == "drive"


def test_flat_return_that_never_climbs_is_a_drive_not_a_lift():
    # measured: return of serve at 98 km/h, leaving 13 degrees upwards, never above 1.85 m
    assert shot("body", "up", {"dt": 0.77, "elev": 12.7, "z0": 1.14, "apex": 1.85}, v=98, td=5.2) == "drive"
    # a lift leaves the same way but climbs
    assert shot("body", "up", {"dt": 0.72, "elev": 18, "z0": 1.3, "apex": 3.1}, v=160, td=4.1) == "lift"


def test_last_shot_seen_landing_at_the_net_is_a_net_shot():
    landed = Rally(index=0, start=0, end=100, floor_seen=True)
    f = {"dt": 1.37, "elev": 43, "z0": 0.34, "apex": 2.71}
    assert shot("low", "up", f, v=33, td=0.9, last=True, rally=landed) == "net_shot"
    assert shot("low", "up", f, v=33, td=4.5, last=True, rally=landed) == "lift"


def test_drop_goes_down_slowly():
    assert shot("overhead", "down", {"dt": 0.9, "elev": -6, "z0": 2.7, "apex": 2.7}, v=60) == "drop"


def test_clear_rises_well_above_the_racket():
    assert shot("overhead", "flat", {"dt": 0.7, "elev": 11, "z0": 2.0, "apex": 3.6}, td=3.5) == "clear"
    # going up but staying low: not a clear
    assert shot("overhead", "up", {"dt": 1.1, "elev": 20, "z0": 2.2, "apex": 2.4}, td=4.0) == "drop"


def test_block_is_a_soft_reply_to_a_smash():
    f = {"dt": 1.2, "elev": 7, "z0": 1.2, "apex": 1.7}
    assert shot("body", "flat", f, prev=prev_shot("smash", 250), td=6.7, v=134) == "block"
    # fast and flat after a smash: a drive
    f = {"dt": 0.95, "elev": 7, "z0": 1.6, "apex": 2.3}
    assert shot("body", "flat", f, prev=prev_shot("smash", 250), td=5.9, v=129) == "drive"


def test_lift_flies_high_net_shot_stays_low():
    assert shot("low", "up", {"dt": 1.2, "elev": 45, "z0": 0.6, "apex": 3.6}, td=3.2) == "lift"
    assert shot("low", "up", {"dt": 1.1, "elev": 50, "z0": 0.4, "apex": 1.7}, td=0.4, depth=2.0) == "net_shot"


def test_serve_short_or_long_from_its_height():
    f = {"dt": 0.9, "elev": 36, "z0": 0.6, "apex": 1.8}
    h = Hit(frame=10, pid=0, side=0, score=1.0, serve=True, contact="low", direction="up", target_depth=3.2)
    assert EV._rule(h, None, None, R, f) == "serve_short"
    assert EV._rule(h, None, None, R, dict(f, apex=2.8)) == "serve_long"


def test_unseen_shot_between_a_lift_and_a_reply_at_the_net_is_a_drop():
    lift = prev_shot("lift")
    reply = Hit(frame=60, pid=0, side=0, score=1.0, contact="low", hitter_depth=2.5)
    assert EV._rule_unseen(lift, reply) == "drop"


def test_the_app_shows_the_stroke_and_keeps_the_six_families():
    for detail, kind in (
        ("clear", "lift"),
        ("lift", "lift"),
        ("net_shot", "drop"),
        ("block", "drop"),
        ("drop", "drop"),
        ("net_kill", "smash"),
        ("push", "drive"),
        ("serve_short", "serve_short"),
    ):
        h = Hit(frame=30, pid=0, side=0, score=1.0, shot=detail)
        assert h.kind == kind  # what the smash radar and the smash speeds count
        d = h.to_json(30.0)
        assert d["shot"] == detail and d["detail"] == detail


def test_a_variant_renames_the_stroke_shown_not_the_one_the_rules_use():
    for stroke, variant, shown in (
        ("smash", "half", "half_smash"),
        ("drop", "slice", "slice"),
        ("drop", "reverse_slice", "reverse_slice"),
        ("net_shot", "spin", "net_spin"),
        ("lift", "spin", "lift"),
        ("smash", "", "smash"),
    ):
        h = Hit(frame=30, pid=0, side=0, score=1.0, shot=stroke, variant=variant)
        d = h.to_json(30.0)
        assert h.label == shown and d["shot"] == shown and d["detail"] == stroke and h.shot == stroke


def test_smash_or_drop_from_the_whole_flight():
    # fast off the racket (3D) and down: a smash, even sent deep and returned late
    f = {"dt": 0.8, "elev": -6, "z0": 2.8, "apex": 2.8, "v_fit": 261, "v_end": 18, "reply": True, "src": "3d"}
    assert shot("overhead", "down", f, v=261) == "smash"
    # returned within 0.4 s and still fast: a smash even when the speed off the racket was missed
    f = {"dt": 0.37, "elev": -5, "z0": 2.3, "apex": 2.1, "v_end": 91, "reply": True, "src": "plane"}
    assert shot("overhead", "down", f, v=0) == "smash"
    # slower, slightly arched, arriving at terminal speed after a second: a drop
    f = {"dt": 1.0, "elev": 3, "z0": 2.25, "apex": 2.34, "v_fit": 121, "v_end": 17, "reply": True, "src": "3d"}
    assert shot("overhead", "flat", f, v=121) == "drop"
    # a clear leaves the racket fast too, but upwards
    assert shot("overhead", "up", {"dt": 1.4, "elev": 25, "z0": 2.4, "apex": 4.8}, v=150, td=6.0) == "clear"
