"""A goalkeeper made of numbers, for the tests of the goalkeeper analysis: a skeleton of 17 points that stands,
dives and gets up again, a player further away, the ball that comes at the goalkeeper, and the detections the
analysis reads (what detect.py writes from a real video)."""

import numpy as np

FPS = 30.0
SIZE = (1280, 720)
PX_PER_M = 150.0  # how large the goalkeeper is in the picture
HEIGHT_M = 1.80
GROUND_Y = 600.0  # the row of the picture the goalkeeper's feet are on
HIP = np.array([0.0, 0.964])

# the goalkeeper standing, seen from behind (their left is the left of the picture): metres, x to the right of
# the picture, y up from the ground. The order of the 17 points is the pose detector's.
STANDING = np.array(
    [
        [0.0, 1.68],  # nose
        [-0.03, 1.72],  # eyes
        [0.03, 1.72],
        [-0.07, 1.70],  # ears
        [0.07, 1.70],
        [-0.20, 1.482],  # shoulders
        [0.20, 1.482],
        [-0.27, 1.20],  # elbows
        [0.27, 1.20],
        [-0.30, 0.95],  # wrists
        [0.30, 0.95],
        [-0.13, 0.964],  # hips
        [0.13, 0.964],
        [-0.14, 0.523],  # knees
        [0.14, 0.523],
        [-0.15, 0.08],  # ankles
        [0.15, 0.08],
    ]
)


def pose(x_m: float, lowered: float = 0.0, turned_deg: float = 0.0, arms_up: bool = False) -> np.ndarray:
    """The 17 points in metres for a goalkeeper whose hips are `x_m` to the right, `lowered` metres under where
    they are standing, the body turned `turned_deg` (90: lying, head to the right of the picture)."""
    points = STANDING.copy()
    if arms_up:
        points[[7, 8]] = [[-0.24, 1.75], [0.24, 1.75]]
        points[[9, 10]] = [[-0.22, 2.05], [0.22, 2.05]]
    angle = -np.radians(turned_deg)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return (points - HIP) @ turn.T + HIP + [x_m, -lowered]


def to_pixels(points_m: np.ndarray, centre_px: float = 640.0, px_per_m: float = PX_PER_M) -> np.ndarray:
    return np.c_[centre_px + points_m[:, 0] * px_per_m, GROUND_Y - points_m[:, 1] * px_per_m]


def box_of(pixels: np.ndarray, margin: float = 12.0) -> np.ndarray:
    return np.r_[pixels.min(axis=0) - margin, pixels.max(axis=0) + margin]


def smooth(a: float) -> float:
    a = float(np.clip(a, 0.0, 1.0))
    return a * a * (3 - 2 * a)


def dive_at(t: float, start: float = 2.0, to_m: float = 1.3) -> tuple[float, float, float]:
    """Where the goalkeeper's hips are (metres to the right), how far they are lowered and how far the body is
    turned at `t`: standing until `start`, on the ground half a second later for 0.8 s, up again 0.6 s after."""
    down, up, stood = start + 0.5, start + 1.3, start + 1.9
    if t <= start:
        return 0.0, 0.0, 0.0
    if t <= down:
        a = smooth((t - start) / (down - start))
        return to_m * a, 0.72 * a, 90.0 * a
    if t <= up:
        return to_m, 0.72, 90.0
    if t <= stood:
        a = 1 - smooth((t - up) / (stood - up))
        return to_m, 0.72 * a, 90.0 * a
    return to_m, 0.0, 0.0


def detections(seconds: float = 5.0, ball: str = "held", dive_to_m: float = 1.3, start_frame: int = 0) -> dict:
    """What the detector would have written for one sequence: the goalkeeper dives at 2 s (to the right of the
    picture for a positive `dive_to_m`), a player stands further away in another shirt. `ball`: "held" (it
    comes and stays in the hands), "none" (never seen), "behind" (it comes, brushes the hands at the end of the
    dive and goes on behind the goalkeeper, nearer the camera, from BEHIND_S)."""
    rng = np.random.default_rng(3)
    n = int(round(seconds * FPS))
    found = {k: [] for k in ("frame", "shake", "p_frame", "p_box", "p_conf", "p_points", "p_shirt")}
    found.update({k: [] for k in ("b_frame", "b_box", "b_conf")})
    for i in range(n):
        t = i / FPS
        frame = start_frame + i
        found["frame"].append(frame)
        found["shake"].append((0.0, 0.0))
        x, lowered, turned = dive_at(t, to_m=abs(dive_to_m))
        side = 1.0 if dive_to_m >= 0 else -1.0
        metres = pose(x, lowered, turned)
        metres[:, 0] *= side
        if side < 0:  # a mirrored body keeps its left on the left of the picture
            metres = metres[[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
        pixels = to_pixels(metres) + rng.normal(0, 0.4, (17, 2))
        found["p_frame"].append(frame)
        found["p_box"].append(box_of(pixels))
        found["p_conf"].append(0.9)
        found["p_points"].append(np.c_[pixels, np.full(17, 0.9)])
        found["p_shirt"].append((40.0, 200.0, 240.0))  # the goalkeeper's own colour
        # a player twelve metres further away, walking: smaller, another shirt
        other = to_pixels(pose(0.0), centre_px=300.0 + 20.0 * t, px_per_m=55.0)
        other[:, 1] -= 150.0
        found["p_frame"].append(frame)
        found["p_box"].append(box_of(other, 5.0))
        found["p_conf"].append(0.8)
        found["p_points"].append(np.c_[other, np.full(17, 0.8)])
        found["p_shirt"].append((200.0, 40.0, 40.0))
        if ball == "held" and 1.45 <= t:
            hands = pixels[[9, 10]].mean(axis=0)
            if t <= 2.45:  # it comes from far (small, high in the picture) to the hands
                a = (t - 1.45) / 1.0
                at_dive_end = to_pixels(pose(abs(dive_to_m), 0.72, 90.0) * [side, 1.0])[[9, 10]].mean(axis=0)
                centre = np.array([640.0 - 200.0 * side, 260.0]) * (1 - a) + at_dive_end * a
                width = 12.0 + (0.22 * PX_PER_M - 12.0) * a
            else:
                centre, width = hands + [0.0, -6.0], 0.22 * PX_PER_M
            found["b_frame"].append(frame)
            found["b_box"].append(np.r_[centre - width / 2, centre + width / 2])
            found["b_conf"].append(0.8)
        if ball == "behind" and 1.45 <= t <= BEHIND_S + 0.8:
            centre, width = behind_ball(t, side)
            found["b_frame"].append(frame)
            found["b_box"].append(np.r_[centre - width / 2, centre + width / 2])
            found["b_conf"].append(0.8)
    return found


BEHIND_S = 2.6  # the ball of `detections(ball="behind")` is behind the goalkeeper from then


def behind_ball(t: float, side: float = 1.0) -> tuple[np.ndarray, float]:
    """Where the ball of `detections(ball="behind")` is at `t` (its middle and width, pixels): from far up the
    pitch to the hand at the end of the dive (2.45 s), then on past the goalkeeper's side, ever larger."""
    hand = to_pixels(pose(1.3, 0.72, 90.0) * [side, 1.0])[[9, 10]].mean(axis=0)
    if t <= 2.45:
        a = (t - 1.45) / 1.0
        return np.array([640.0 - 200.0 * side, 260.0]) * (1 - a) + hand * a, 12.0 + (0.22 * PX_PER_M - 12.0) * a
    a = min((t - 2.45) / 0.15, 1.0)
    return hand + np.array([side * (60.0 + 80.0 * a), 40.0 * a]), 0.22 * PX_PER_M * (1.0 + 0.8 * a)


def stir(found: dict, net: str = "still", side: float = 1.0) -> np.ndarray:
    """What detect.py would have measured of the picture changing (detect.STIR_CELLS squares) for `found` with
    a ball "behind": "still" (the players' usual stir only), "net" (the squares around the ball strongly from
    BEHIND_S, the net moving), "all" (every square strongly then, as a cut or a jolt)."""
    columns, rows = 16, 9
    frames = len(found["frame"])
    out = np.full((frames, rows, columns), 4, np.uint8)  # one grey level, in detect.STIR_UNIT
    ys, xs = np.mgrid[0:rows, 0:columns] + 0.5
    for i in range(frames):
        t = i / FPS
        if not BEHIND_S <= t <= BEHIND_S + 0.6:
            continue
        if net == "all":
            out[i] = 60
        elif net == "net":
            centre, width = behind_ball(t, side)
            x, y = centre[0] / SIZE[0] * columns, centre[1] / SIZE[1] * rows
            out[i][np.hypot(xs - x, ys - y) <= 2.0] = 60
    return out


META = {"fps": FPS, "width": SIZE[0], "height": SIZE[1], "stride": 1}


def as_arrays(found: dict) -> dict:
    """The detections as detect.read gives them."""
    return {
        "frame": np.asarray(found["frame"], np.int32),
        "shake": np.asarray(found["shake"], np.float32).reshape(-1, 2),
        "p_frame": np.asarray(found["p_frame"], np.int32),
        "p_box": np.asarray(found["p_box"], np.float32).reshape(-1, 4),
        "p_conf": np.asarray(found["p_conf"], np.float32),
        "p_points": np.asarray(found["p_points"], np.float32).reshape(-1, 17, 3),
        "p_shirt": np.asarray(found["p_shirt"], np.float32).reshape(-1, 3),
        "b_frame": np.asarray(found["b_frame"], np.int32),
        "b_box": np.asarray(found["b_box"], np.float32).reshape(-1, 4),
        "b_conf": np.asarray(found["b_conf"], np.float32),
        "meta": dict(META),
        **({"stir": np.asarray(found["stir"], np.uint8)} if "stir" in found else {}),
    }


def joined(*parts: dict) -> dict:
    """Several sequences one after the other in one detections dict."""
    return {key: [value for part in parts for value in part[key]] for key in parts[0]}


def item(number: int = 1, start: int = 0, frames: int = 150, view: int | None = 1) -> dict:
    """A sequence as scan.json describes it."""
    return {
        "id": number,
        "start": start,
        "end": start + frames,
        "start_s": round(start / FPS, 3),
        "end_s": round((start + frames) / FPS, 3),
        "skip": False,
        "view": view,
    }
