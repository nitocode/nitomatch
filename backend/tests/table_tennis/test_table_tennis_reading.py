"""A rally made of known strokes, filmed by a known camera: the strokes, the bounces and the winner read back from the
ball's candidates."""

import numpy as np
import pytest
from table_tennis_rally import FPS, STROKES, camera, film, read

from nitomatch.sports.table_tennis import events, shots
from nitomatch.sports.table_tennis.reading import BOUNCE, HIT, SERVE, SERVED, Event, Eye
from nitomatch.sports.table_tennis.table import LENGTH, WIDTH, on_table, zone


@pytest.fixture(scope="module")
def cam():
    return camera()


def test_the_strokes_and_the_bounces_of_a_rally_are_read_back(cam):
    cands, players, times = film(cam, after=(0.95, LENGTH + 1.6, 0.25))
    got = read(cam, cands, players)
    assert len(got) == 1
    r = got[0]
    kinds = [e.kind for e in r.events][:11]
    assert kinds == [SERVE, SERVED, BOUNCE, HIT, BOUNCE, HIT, BOUNCE, HIT, BOUNCE, HIT, BOUNCE]
    for e, (t, _) in zip(r.events, times):
        assert e.f / FPS == pytest.approx(t, abs=0.05)
    places = [q for _, targets, _ in STROKES for q in targets]
    for e, q in zip([e for e in r.events if e.kind in (SERVED, BOUNCE)], places):
        assert np.hypot(*(e.p[:2] - q)) < 0.12
    assert (r.server, r.winner) == (0, 0)  # end 0 struck the last good ball


def test_a_faster_flight_gives_a_faster_stroke(cam):
    slow = [(a, q, [0.2, 0.55] if len(T) > 1 else [T[0] * 1.35]) for a, q, T in STROKES]
    speeds = []
    for strokes in (STROKES, slow):
        cands, players, _ = film(cam, strokes, after=(0.95, LENGTH + 1.6, 0.25))
        r = read(cam, cands, players)[0]
        speeds.append(np.mean([shots.speed_kmh(e) for e in r.events if e.kind == HIT and shots.speed_kmh(e)]))
    assert 20 < speeds[1] < speeds[0] < 60


def test_a_speed_nobody_can_reach_is_not_given():
    """A serve bounces on the server's half first: no one hits it like a smash."""
    kmh = {
        kind: [
            shots.speed_kmh(Event(0, kind, 0, np.zeros(3), np.zeros(2), fit=0.9, speed=v / 3.6)) for v in (45, 100, 130)
        ]
        for kind in (SERVE, HIT)
    }
    assert kmh == {SERVE: [45.0, None, None], HIT: [45.0, 100.0, None]}


def test_a_ball_that_dives_was_lifted_and_one_that_floats_was_cut(cam):
    """The same rally, its slow strokes cut and its quick ones lifted. The serve's spin is never told."""
    start, places = [s[0] for s in STROKES], [s[1] for s in STROKES]
    times = [STROKES[0][2], [0.55], [0.36], [0.6], [0.36]]
    pulls = [-9.81, -5.5, -21.0, -6.0, -19.0]
    cands, players, _ = film(cam, list(zip(start, places, times)), after=(0.95, LENGTH + 1.6, 0.25), pulls=pulls)
    r = read(cam, cands, players)[0]
    told = [shots.spin(r.events, i) for i, e in enumerate(r.events) if e.kind in (SERVE, HIT)]
    assert told == [None, "backspin", "topspin", "backspin", "topspin"]


def test_a_spin_the_flight_does_not_tell_is_not_given():
    def told(fall, kmh, fit=0.9, nxt=BOUNCE, hidden=False, kind=HIT):
        e = Event(0, kind, 0, np.zeros(3), np.zeros(2), fit=fit, speed=kmh / 3.6, fall=fall)
        return shots.spin([e, Event(20, nxt, 1, np.zeros(3), np.zeros(2), hidden=hidden)], 0)

    assert (told(-20, 60), told(-7, 20)) == ("topspin", "backspin")
    assert told(-10.2, 20) is None  # it falls as a ball without spin
    assert told(-7, 45) is None  # too fast for a cut ball: hit flat, or misread
    assert told(-20, 60, fit=0.2) is None and told(-20, 60, hidden=True) is None  # not seen well
    assert told(-20, 60, nxt=HIT) is None and told(-20, 60, kind=SERVE) is None
    assert shots.spin([Event(0, HIT, 0, np.zeros(3), np.zeros(2), fit=0.9, speed=9.0, fall=-20)], 0) is None


def test_a_ball_that_dives_was_not_pushed():
    """The name of a stroke and its spin never contradict each other."""

    def named(fall):
        e = Event(0, HIT, 0, np.array([0.7, -0.4, 0.25]), np.zeros(2), fit=0.9, speed=24 / 3.6, fall=fall)
        both = [e, Event(20, BOUNCE, 1, np.array([0.7, 2.2, 0.02]), np.zeros(2))]
        return shots.kind(both, 0, FPS), shots.spin(both, 0)

    assert named(-7.0) == ("push", "backspin") and named(-12.5) == ("stroke", "topspin")


def test_the_hand_climbs_through_a_topspin_and_stays_level_in_a_push(cam):
    pos = np.array([0.7, -0.6])
    e = Event(25, HIT, 0, np.r_[pos, 0.2], np.zeros(2), fit=0.0)
    seen = []
    for rise in (0.05, 0.55):
        poses = np.zeros((50, 17, 3))
        for f in range(50):
            body = np.zeros((17, 3)) + [*pos, 0.15]
            body[10] += [0.1, 0.3, rise * np.clip((f - 18) / 14, 0, 1)]
            poses[f] = np.c_[cam.project(body), np.ones(17)]
        seen.append(shots.climb(e, poses, pos, "right", Eye(cam), FPS))
        assert seen[-1] == pytest.approx(rise, abs=0.08)
    assert shots.climb(e, np.full((50, 17, 3), np.nan), pos, "right", Eye(cam), FPS) is None
    # the last stroke of a rally has no flight after it: the hand alone names it
    came = Event(8, HIT, 1, np.array([0.7, 2.9, 0.2]), np.zeros(2), fit=0.9, speed=6.0, fall=-8.0)
    rally = [came, Event(20, BOUNCE, 0, np.array([0.7, 0.4, 0.02]), np.zeros(2)), e]
    assert [shots.kind(rally, 2, FPS, c) for c in (*seen, None)] == ["push", "topspin", "stroke"]


def test_a_ball_given_back_after_the_point_is_no_stroke():
    def event(f, kind, end, hidden=False):
        return Event(f, kind, end, np.zeros(3), np.zeros(2), hidden=hidden)

    point = [event(0, SERVE, 0), event(4, SERVED, 0), event(12, BOUNCE, 1), event(18, HIT, 1), event(30, BOUNCE, 0)]
    given_back = [event(42, HIT, 0, hidden=True), event(52, BOUNCE, 1), event(60, HIT, 1), event(72, BOUNCE, 0)]
    assert events._until_dead(point + given_back) == point
    on = [event(80, HIT, 0), event(90, BOUNCE, 1), event(98, HIT, 1)]
    assert events._until_dead(point + given_back + on) == point + given_back + on


def test_nobody_hits_the_ball_the_table_did_not_send_them(cam):
    """The ball rolled along the floor, or carried by hand: no rally."""
    cands, players, _ = film(cam)
    for f in range(len(cands)):
        xy = cam.project(np.array([[2.4 + 0.004 * f, 0.02 * f, -0.7]]))[0]
        cands[f] = np.array([[xy[0], xy[1], 0.8]], np.float32)
    assert read(cam, cands, players) == []


def test_zones_are_seen_by_the_player_who_receives():
    assert zone(0.1, 0.1) == ("long", "left") and zone(0.1, LENGTH - 0.1) == ("long", "right")
    assert zone(WIDTH / 2, LENGTH / 2 + 0.2) == ("short", "middle")
    assert on_table(WIDTH + 0.01, 1.0) and not on_table(WIDTH + 0.05, 1.0)


def posture(cam, end, hand, drawn_back, out, at=(0.7, -0.6)):
    """The 17 joints of a player, seen by the camera: the racket's shoulder so far behind the other one, the forearm
    pointing so far outwards (metres)."""
    s = 1.0 if end == 0 else -1.0  # everything is written as the player sees it: right, forward, up
    m = 1.0 if hand == "right" else -1.0
    y = at[1] if end == 0 else LENGTH - at[1]
    body = np.zeros((17, 3))
    r, o = (1, 0) if hand == "right" else (0, 1)
    body[5 + r], body[5 + o] = [0.17 * m, -drawn_back / 2, 0.6], [-0.17 * m, drawn_back / 2, 0.6]
    body[7 + r] = body[5 + r] + [0.08 * m, 0.1, -0.25]
    body[9 + r] = body[7 + r] + [out * m, 0.18, 0.05]
    body[7 + o], body[9 + o] = body[5 + o] + [0, 0.05, -0.25], body[5 + o] + [0, 0.25, -0.3]
    seen = cam.project(np.array([at[0], y, 0]) + body * [s, s, 1])
    return np.c_[seen, np.ones(17)].astype(np.float32), np.array([at[0], y])


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("end", [0, 1])
def test_the_body_tells_a_forehand_from_a_backhand(cam, end, hand):
    eye = Eye(cam)
    for side, drawn_back, out in (("forehand", 0.15, 0.12), ("backhand", -0.08, -0.08)):
        kp, pos = posture(cam, end, hand, drawn_back, out)
        poses = np.repeat(kp[None], 50, axis=0)
        # the ball is seen in the same place for both: it does not tell
        e = Event(25, HIT, end, np.r_[pos, 0.3], kp[9, :2])
        assert shots.side_of(e, poses, pos, hand, eye, FPS) == side
    assert shots.side_of(e, np.full((50, 17, 3), np.nan), pos, hand, eye, FPS) is None


@pytest.mark.parametrize("end", [0, 1])
def test_a_forehand_that_has_crossed_the_body_at_the_contact_is_one_still(cam, end):
    before, pos = posture(cam, end, "right", 0.05, 0.12)
    after, _ = posture(cam, end, "right", -0.05, -0.12)
    e = Event(25, HIT, end, np.r_[pos, 0.3], after[9, :2])
    poses = np.repeat(before[None], 50, axis=0)
    poses[25:] = after
    assert shots.side_of(e, poses, pos, "right", Eye(cam), FPS) == "forehand"
