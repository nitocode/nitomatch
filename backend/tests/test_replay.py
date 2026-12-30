"""3D replay geometry (nitobad/replay.py): bodies and shuttle with a known camera."""

import numpy as np

from nitobad.camera import Camera
from nitobad.replay import DEFAULT_REL, body_3d, bridge, build, lift_keypoints


def look_at(centre, target, f=1400.0, w=1920, h=1080) -> Camera:
    z = np.asarray(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)  # image y points down
    R = np.stack([x, y, z])
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    return Camera(K=K, R=R, t=-R @ centre, width=w, height=h)


CAM = look_at(np.array([3.05, -6.0, 5.0]), [3.05, 6.7, 0.0])


def test_lift_keypoints_round_trip():
    feet = np.array([2.0, 3.0])
    # points on the vertical plane through the feet that faces the camera
    h = np.array([feet[0], feet[1], 0.0]) - CAM.center
    h[2] = 0
    h /= np.linalg.norm(h)
    side = np.array([-h[1], h[0], 0.0])
    pts = np.array([[feet[0], feet[1], z] for z in np.linspace(0.05, 1.7, 17)]) + np.outer(
        np.linspace(-0.3, 0.3, 17), side
    )
    uv = CAM.project(pts)
    kpts = np.concatenate([uv, np.ones((17, 1))], axis=1)[None]
    out = lift_keypoints(CAM, kpts, feet[None])
    assert np.allclose(out[0], pts, atol=1e-6)


def test_lift_keypoints_skips_low_confidence():
    kpts = np.zeros((1, 17, 3))
    kpts[0, :, :2] = CAM.project(np.array([[2.0, 3.0, 1.0]]))[0]
    kpts[0, :, 2] = 0.1
    out = lift_keypoints(CAM, kpts, np.array([[2.0, 3.0]]))
    assert np.isnan(out).all()


def test_shuttle_on_the_hitting_plane():
    # a cross-court shot: its plane is well seen from the camera behind the court
    a, b = np.array([0.5, 3.0]), np.array([5.5, 10.0])
    true = np.array([0.0, 6.5, 2.4])  # x set below: on the segment's vertical plane
    u = (true[1] - a[1]) / (b[1] - a[1])
    true[0] = a[0] + u * (b[0] - a[0])
    p = CAM.point_on_vertical_plane(CAM.project(true[None])[0], a, b)
    assert p is not None and np.allclose(p, true, atol=1e-6)


def test_shot_along_the_camera_axis_is_not_guessed():
    # plane almost containing the viewing rays: depth undefined, no estimate
    a, b = np.array([3.0, 2.0]), np.array([3.1, 11.0])
    p = CAM.point_on_vertical_plane(CAM.project(np.array([[3.05, 6.5, 2.0]]))[0], a, b)
    assert p is None


# ------------------------------------------------------------------ bodies
def standing(cam: Camera, feet, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(n, 17, 3) pixel keypoints of a player standing at `feet` facing +y, and the true joints."""
    truth = np.array([feet[0], feet[1], 0.93]) + DEFAULT_REL
    k = np.concatenate([cam.project(truth), np.ones((17, 1))], axis=1)
    return np.repeat(k[None], n, axis=0), truth


def test_body_is_complete_and_steady_through_a_gap_and_a_glitch():
    n = 60
    kpts, truth = standing(CAM, [2.0, 3.0], n)
    kpts[20:35] = np.nan  # the player is not detected for half a second
    kpts[45, 9, :2] += 300  # one wrist jumps to another player for a frame
    joints, seen = body_3d(CAM, kpts, np.tile([2.0, 3.0], (n, 1)), side=0, fps=30.0)
    assert np.isfinite(joints).all()  # a body on every frame, the gap included
    assert seen.sum() == n - 15
    # one camera: what points towards it (hands held in front of the body) stays flat, which
    # also shifts its height a little; across the picture the body is right
    err = np.abs(joints - truth).max(axis=(0, 1))
    assert err[0] < 0.05 and err[1] < 0.2 and err[2] < 0.1
    assert np.abs(np.diff(joints, axis=0)).max() < 0.03  # nothing jumps from one frame to the next


def test_shoulders_seen_edge_on_get_their_depth_back():
    # a camera at the side of the court: a player facing the net shows it a profile
    side_cam = look_at(np.array([-8.0, 4.0, 2.5]), [3.05, 4.0, 1.0])
    n = 30
    kpts, _ = standing(side_cam, [3.0, 4.0], n)
    joints, _ = body_3d(side_cam, kpts, np.tile([3.0, 4.0], (n, 1)), side=0, fps=30.0)
    width = joints[n // 2, 6, 0] - joints[n // 2, 5, 0]  # right shoulder minus left, across the court
    assert 0.25 < width < 0.5  # flat on the camera's plane it would be about 0
    # ... and the picture seen from the camera has not changed
    assert np.abs(side_cam.project(joints[n // 2]) - kpts[0, :, :2]).max() < 3.0


def test_player_never_seen_has_no_body():
    kpts = np.full((30, 17, 3), np.nan)
    joints, seen = body_3d(CAM, kpts, np.tile([2.0, 3.0], (30, 1)), side=1, fps=30.0)
    assert np.isnan(joints).all() and not seen.any()


# ------------------------------------------------------------------ shuttle
def test_bridge_is_a_free_flight_between_two_contacts():
    p0, p1 = np.array([2.0, 3.0, 2.6]), np.array([4.0, 11.5, 1.2])
    path = bridge(p0, p1, 36, 30.0)  # a clear: 1.2 s
    assert path is not None and len(path) == 37
    assert np.allclose(path[0], p0) and np.linalg.norm(path[-1] - p1) < 0.03
    assert path[:, 2].max() > 3.0  # it has to go up to stay 1.2 s in the air
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert (np.diff(steps[:10]) < 0).all()  # the shuttle slows down from the racket on
    # nobody sends a shuttle 8.8 m in a tenth of a second
    assert bridge(p0, p1, 3, 30.0) is None


# ------------------------------------------------------------------ what the viewer gets
def test_the_viewer_is_told_the_racket_hand_and_the_side_of_a_shot(tmp_path):
    n = 30
    kpts, _ = standing(CAM, (3.05, 3.0), n)
    np.savez(tmp_path / "tracks.npz", pos=np.full((2, n, 2), (3.05, 3.0)), kpts=np.stack([kpts, kpts]))
    np.savez(
        tmp_path / "scene.npz",
        **{"K": CAM.K, "R": CAM.R, "t": CAM.t, "width": CAM.width, "height": CAM.height},
        shuttle=np.full((n, 3), np.nan),
        shuttle_src=np.zeros(n, np.int8),
    )
    hit = {"t": 0.5, "pid": 1, "side": 1, "shot": "drive", "stroke": "backhand", "speed_kmh": 90, "inferred": False}
    rally = {"index": 0, "start_t": 0.2, "end_t": 0.9, "score_after": [1, 0], "hits": [hit]}
    stats = {
        "fps": 30,
        "n_frames": n,
        "players": [{"pid": k, "name": f"P{k}", "side": k, "color": "#fff"} for k in (0, 1)],
        "events": {"players": {"1": {"handed": "left"}}, "rallies": [rally]},
    }
    scene = build(tmp_path, stats, 0.0, 1.0)
    # not told by an older analysis: right-handed
    assert [p["hand"] for p in scene["players"]] == ["right", "left"]
    assert scene["hits"][0]["stroke"] == "backhand"
