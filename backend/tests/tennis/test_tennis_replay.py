"""The 3D scene of a point (replay.py), on a point made up: two players who stand still, filmed by a known camera."""

import numpy as np
import pytest

from nitomatch.sports.tennis import replay
from nitomatch.sports.tennis.court import CORNERS, NET_Y, WIDTH

FPS = 30.0
W, H, F = 1920, 1080, 1500.0
FEET = {0: np.array([6.5, -0.5]), 1: np.array([4.0, 24.2])}
# a player standing, in their own space: to their right, forward, up
BODY = np.array(
    [
        [0, 0.1, 1.62], [-0.04, 0.1, 1.66], [0.04, 0.1, 1.66], [-0.08, 0, 1.64], [0.08, 0, 1.64],
        [-0.2, 0, 1.42], [0.2, 0, 1.42], [-0.28, 0.05, 1.13], [0.28, 0.05, 1.13], [-0.25, 0.25, 1.0],
        [0.25, 0.25, 1.0], [-0.12, 0, 0.93], [0.12, 0, 0.93], [-0.14, 0, 0.5], [0.14, 0, 0.5],
        [-0.15, 0, 0.09], [0.15, 0, 0.09],
    ]
)  # fmt: skip


def look_at(eye, target):
    z = np.subtract(target, eye).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def picture(points):
    eye = np.array([5.5, -11.0, 5.0])
    p = (np.asarray(points, float) - eye) @ look_at(eye, [5.5, 9.0, 0]).T
    return p[:, :2] / p[:, 2:] * F + [W / 2, H / 2]


def body(end):
    turn = 1 if end == 0 else -1
    return BODY * [turn, turn, 1] + [*FEET[end], 0]


def shot(t, slot, kind, bounce, t_bounce, start_z=1.0, ok=True, **more):
    start = np.array([*(FEET[slot] + [0.4, 0.5 if slot == 0 else -0.5]), start_z])
    T, dt = t_bounce - t, 0.05
    s = np.arange(0, T + dt, dt)
    path = replay.arc(start, [*bounce, replay.R], s, T)
    flight = {"ok": ok, "path": path.tolist(), "path_dt": dt, "bounce": bounce, "bounce_t": t_bounce}
    return {
        "t": t, "slot": slot, "end": slot, "side": slot, "pos": FEET[slot].tolist(), "kind": kind, "stroke": None,
        "speed_kmh": 90.0, "flight": flight, **more,
    }  # fmt: skip


@pytest.fixture
def scene(tmp_path):
    def make(hits, outcome="in", hide=None, **point):
        n = 240
        kpts = np.zeros((2, n, 17, 3), np.float16)
        for end in (0, 1):
            kpts[end, :, :, :2], kpts[end, :, :, 2] = picture(body(end)), 0.9
        pos = np.stack([np.tile(FEET[e], (n, 1)) for e in (0, 1)]).astype(np.float32)
        if hide:
            slot, a, b = hide
            kpts[slot, a:b] = np.nan
        np.savez(tmp_path / "tracks.npz", pos=pos, kpts=kpts, side=np.array([0, 1]))
        score = {"labels": ["15", "0"], "games": [3, 2], "sets": [1, 0], "history": [[6, 4]]}
        match = {
            "mode": "singles",
            "names": ["Ana", "Bo"],
            "video": {"width": W, "height": H, "samples_per_s": FPS},
            "court": {"corners": picture(np.hstack([CORNERS, np.zeros((4, 1))])).tolist()},
            "camera": {"f": F},
            "hands": {"B": {"hand": "left"}},
            "points": [
                {
                    "id": 7, "t0": hits[0]["t"], "t1": 5.5, "server": 0, "server_end": 0, "winner": 0, "how": "winner",
                    "score_before": score, "score_after": {**score, "labels": ["30", "0"]},
                    "rallies": [{"t0": hits[0]["t"], "t1": 5.5, "outcome": outcome, "hits": hits}], **point,
                }
            ],
        }  # fmt: skip
        return replay.build(tmp_path, match, 0)

    return make


def rally():
    return [
        shot(2.0, 0, "serve", [3.0, 17.0], 2.7, start_z=2.7, serve=True),
        shot(3.3, 1, "return", [7.0, 4.0], 4.3),
        shot(4.8, 0, "forehand", [2.0, 20.0], 5.4),
    ]


def ball(s, t):
    return s["shuttle"][round((t - s["t0"]) * s["fps"])]


def test_the_ball_follows_the_flights_then_goes_to_the_next_racket(scene):
    s = scene(rally())
    k = [round((t - s["t0"]) * s["fps"]) for t in (2.3, 3.0, 5.6)]
    assert [s["shuttle_src"][i] for i in k] == [replay.SRC_FIT, replay.SRC_ROUGH, replay.SRC_INTERP]
    assert ball(s, 2.7) == pytest.approx([3.0, 17.0, replay.R], abs=0.35)
    # no jump: a ball at 200 km/h does not cover two metres in a picture
    way = np.array([p for p in s["shuttle"] if p])
    assert np.linalg.norm(np.diff(way, axis=0), axis=1).max() < 1.9
    assert way[:, 2].min() >= replay.R - 1e-3
    assert [b["t"] for b in s["bounces"]] == [2.7, 4.3]
    assert (s["rallies"][0]["landing"], s["rallies"][0]["landing_in"]) == ([2.0, 20.0], True)


def test_who_plays_where_and_the_score(scene):
    s = scene(rally(), slots={"0": [1], "1": [0]}, server_end=1)
    assert [(p["name"], p["end"], p["hand"]) for p in s["players"]] == [("Bo", 0, "left"), ("Ana", 1, "right")]
    r = s["rallies"][0]
    assert (r["score_before"], r["score_after"], r["sets_before"]) == (["15", "0"], ["30", "0"], "6-4 3-2")


def test_the_bodies_stand_where_they_were_seen(scene):
    s = scene(rally())
    for p in s["players"]:
        j = np.array(p["joints"][10]).reshape(17, 3)
        assert np.abs(j - body(p["end"]))[:, [0, 2]].max() < 0.15


def test_an_arm_lost_in_the_blur_goes_up_to_serve(scene):
    s = scene(rally(), hide=(0, 52, 68))
    wrist = [np.array(j).reshape(17, 3)[10, 2] for j in s["players"][0]["joints"]]
    at = round((2.0 - s["t0"]) * s["fps"])
    assert wrist[at] > 1.85
    assert wrist[at - 12] < 1.2 and wrist[at + 12] < 1.2


def test_a_player_not_seen_for_long_is_not_drawn(scene):
    s = scene(rally(), hide=(1, 60, 200))
    assert s["players"][1]["joints"][round((4.3 - s["t0"]) * s["fps"])] is None
    assert s["players"][0]["joints"][round((4.3 - s["t0"]) * s["fps"])] is not None


def test_without_a_flight_the_ball_is_estimated_and_a_missed_shot_leaves_a_gap(scene):
    hits = rally()
    hits[1]["flight"] = {"ok": False}
    s = scene(hits)
    assert s["shuttle_src"][round((4.0 - s["t0"]) * s["fps"])] == replay.SRC_ROUGH
    hits[1]["end"] = 0  # twice in a row from the same end: a shot was missed between them
    assert ball(scene(hits), 4.0) is None


def test_a_ball_in_the_net_stays_on_its_side(scene):
    hits = [shot(2.0, 0, "serve", [WIDTH / 2, 15.0], 2.7, start_z=2.7, serve=True)]
    s = scene(hits, outcome="net")
    after = np.array([p for p in s["shuttle"][round((2.5 - s["t0"]) * s["fps"]) :] if p])
    assert after[:, 1].max() < NET_Y
    assert after[-1, 2] == pytest.approx(replay.R, abs=0.01)
    assert s["rallies"][0]["landing"] is None


def test_the_camera_of_the_video_view(scene):
    c = scene(rally())["camera"]
    assert c["position"] == pytest.approx([5.5, -11.0, 5.0], abs=0.1)
    assert c["fov"] == pytest.approx(np.degrees(2 * np.arctan(H / 2 / F)), abs=0.1)
