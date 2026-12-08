"""Physical stats per tracked player, on the pitch in metres: distance, top speed, sprints, high-intensity
distance, time in goal and heatmap. Definitions: docs/match-format.md; the thresholds used are
written in match.json (`definitions`), so an app knows what a "sprint" meant for this file.

People whose feet are mostly off the pitch (neighbouring pitches, benches, spectators) are left out.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .pitch import Calibration

MAX_SPEED = 10.0  # m/s: faster jumps are tracking errors, not sprints (Usain Bolt peaks around 12.4)
DEFINITIONS = {
    "sprint_kmh": 18.0,  # a sprint: faster than this...
    "sprint_min_s": 1.0,  # ...for at least this long
    "high_intensity_kmh": 15.0,  # distance covered faster than this
    "top_speed_window_s": 1.0,  # top speed = best average over this window
    "heatmap_cell_m": 1.0,
    "goal_zone_m": [4.0, 8.0],  # in goal = within this depth from a goal line, this wide around the goal...
    "goalkeeper_min_s": 20.0,  # ...for at least this long (then left out of the heatmap)
    "on_pitch_share": 0.5,  # a track with less of its time on the pitch is someone else
    "position_smoothing_s": 0.4,  # moving average of the positions (about 1 Hz) against box jitter
}
SPEED_S = 0.5  # moving average of the speed before looking for sprints
GAP_S = 0.5  # a longer hole in a track breaks a run (no sprint across it)
SEEN_GAP_S = 1.5  # a longer hole is a player unseen by the camera: not time seen, positions not smoothed across


def load_frames(path: Path) -> dict[int, np.ndarray]:
    """Rows per player track: columns frame, time, foot_x, foot_y (bottom centre of the box = where they stand)."""
    tracks = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["kind"] != "person" or int(row["track_id"]) < 0:
                continue
            x = (float(row["x1"]) + float(row["x2"])) / 2
            tracks[int(row["track_id"])].append((int(row["frame"]), float(row["time"]), x, float(row["y2"])))
    return {tid: np.array(sorted(rows), float) for tid, rows in tracks.items()}


def load_tracks(path: Path) -> dict[int, np.ndarray]:
    """Rows per player track: columns time, foot_x, foot_y."""
    return {tid: rows[:, 1:] for tid, rows in load_frames(path).items()}


GOAL_BACK_M = 3.0  # a goalkeeper standing in his goal is measured up to this far behind the goal line: far from a
#                     low camera a pixel is 30 cm or more (23 Nov match: the far goalkeeper was "off the pitch",
#                     so nobody, 9 minutes out of 54)


def on_pitch(
    metres: np.ndarray, length_m: float, width_m: float, margin: float = 1.0, goal_width_m: float | None = None
) -> np.ndarray:
    """True where the feet are on the pitch (NaN = above the horizon = not on it). With `goal_width_m`, in a goal
    too: behind a goal line between the posts, up to GOAL_BACK_M."""
    with np.errstate(invalid="ignore"):
        inside = (
            (metres[:, 0] > -margin)
            & (metres[:, 0] < length_m + margin)
            & (metres[:, 1] > -margin)
            & (metres[:, 1] < width_m + margin)
        )
        if goal_width_m:
            inside |= (
                (np.abs(metres[:, 1] - width_m / 2) < goal_width_m / 2 + margin)
                & (metres[:, 0] > -GOAL_BACK_M)
                & (metres[:, 0] < length_m + GOAL_BACK_M)
            )
    return inside


def _samples(times: np.ndarray, seconds: float) -> int:
    """How many samples make `seconds` at this track's rate (1 frame out of 1 or 2...)."""
    steps = np.diff(times)
    steps = steps[steps > 0]
    return max(1, int(round(seconds / float(np.median(steps))))) if len(steps) else 1


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average, edges padded; works on (N,) and (N, k)."""
    if window <= 1 or len(values) < window:
        return values
    flat = values.reshape(len(values), -1)
    kernel = np.ones(window) / window
    padded = np.pad(flat, ((window // 2, window - 1 - window // 2), (0, 0)), mode="edge")
    out = np.stack([np.convolve(padded[:, j], kernel, "valid") for j in range(flat.shape[1])], axis=1)
    return out.reshape(values.shape)


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) index pairs, end excluded, of the runs of True."""
    edges = np.diff(np.r_[0, flags.astype(int), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def in_goal(
    times: np.ndarray, metres: np.ndarray, length_m: float, width_m: float, definitions: dict = DEFINITIONS
) -> np.ndarray:
    """True on the samples of a goalkeeper period: in the same goal zone for at least goalkeeper_min_s.
    Provisional rule until `teams` knows each player's own goal and the clicked penalty area."""
    depth, wide = definitions["goal_zone_m"]
    near = np.abs(metres[:, 1] - width_m / 2) <= wide / 2
    zone = np.where(near & (metres[:, 0] <= depth), 1, np.where(near & (metres[:, 0] >= length_m - depth), 2, 0))
    out = np.zeros(len(times), bool)
    for goal in (1, 2):
        for start, end in _runs(zone == goal):
            if times[end - 1] - times[start] >= definitions["goalkeeper_min_s"]:
                out[start:end] = True
    return out


def heatmap(times: np.ndarray, metres: np.ndarray, length_m: float, width_m: float, cell: float = 1.0):
    """Share of the time spent in each cell (rows along y, columns along x); None when no time at all."""
    weights = np.minimum(np.diff(times, append=times[-1]), GAP_S)
    nx, ny = int(np.ceil(length_m / cell)), int(np.ceil(width_m / cell))
    grid, _, _ = np.histogram2d(
        np.clip(metres[:, 1], 0, width_m - 1e-6),
        np.clip(metres[:, 0], 0, length_m - 1e-6),
        bins=(ny, nx),
        range=((0, ny * cell), (0, nx * cell)),
        weights=weights,
    )
    total = grid.sum()
    return grid / total if total > 0 else None


def track_stats(
    times: np.ndarray, metres: np.ndarray, length_m: float, width_m: float, definitions: dict = DEFINITIONS
) -> dict:
    """Stats of one track. `heatmap` (array or None) is kept apart from the scalar stats by the export."""
    empty = {
        "distance_m": 0.0,
        "top_speed_kmh": 0.0,
        "time_seen_s": 0.0,
        "sprints": 0,
        "high_intensity_distance_m": 0.0,
        "time_in_goal_s": 0.0,
        "heatmap": None,
    }
    inside = on_pitch(metres, length_m, width_m)
    times, metres = times[inside], metres[inside]
    if len(times) < 2:
        return empty
    # smoothed piece by piece: a player unseen for a while (several pieces joined by `identify`) is not averaged
    # across the hole
    cuts = np.flatnonzero(np.diff(times) > SEEN_GAP_S) + 1
    metres = np.concatenate(
        [
            smooth(m, _samples(t, definitions["position_smoothing_s"]))
            for m, t in zip(np.split(metres, cuts), np.split(times, cuts))
        ]
    )
    dt = np.diff(times)
    step = np.linalg.norm(np.diff(metres, axis=0), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dt > 0, step / dt, np.inf)
    ok = (dt > 0) & (speed <= MAX_SPEED)
    seen = ok & (dt <= SEEN_GAP_S)  # a longer hole counts for the distance (at least that), not as time seen
    goal = in_goal(times, metres, length_m, width_m, definitions)
    # speeds, smoothed inside each continuous stretch (a hole or an impossible jump breaks it)
    smoothed = np.zeros(len(dt))
    best = 0.0
    for start, end in _runs(ok & (dt <= GAP_S)):
        part = speed[start:end]
        smoothed[start:end] = smooth(part, _samples(times[start : end + 1], SPEED_S))
        window = _samples(times[start : end + 1], definitions["top_speed_window_s"])
        if len(part) >= window:
            best = max(best, float(np.convolve(part, np.ones(window) / window, "valid").max()))
    sprints = sum(
        dt[s:e].sum() >= definitions["sprint_min_s"] - 1e-9
        for s, e in _runs(ok & (smoothed > definitions["sprint_kmh"] / 3.6))
    )
    fast = ok & (smoothed > definitions["high_intensity_kmh"] / 3.6)
    field = ~goal
    return {
        "distance_m": round(float(step[ok].sum()), 1),
        "top_speed_kmh": round(best * 3.6, 1),
        "time_seen_s": round(float(dt[seen].sum()), 1),
        "sprints": int(sprints),
        "high_intensity_distance_m": round(float(step[fast].sum()), 1),
        "time_in_goal_s": round(float(dt[seen & goal[:-1] & goal[1:]].sum()), 1),
        "heatmap": heatmap(times[field], metres[field], length_m, width_m, definitions["heatmap_cell_m"])
        if field.sum() >= 2
        else None,
    }


def compute(
    tracks_csv: Path, calibration: Calibration, min_seen_s: float = 5.0, definitions: dict = DEFINITIONS
) -> tuple[dict[int, dict], dict]:
    """Stats per track kept, and how many tracks were kept or left out (off the pitch, too short)."""
    from .drift import follow

    calibration = follow(calibration, tracks_csv.parent)  # the camera may have turned since it was calibrated
    out, counts = {}, {"kept": 0, "off_pitch": 0, "short": 0}
    for tid, rows in load_tracks(tracks_csv).items():
        metres = calibration.to_pitch(rows[:, 1:3], rows[:, 0])  # NaN above the horizon: off the pitch
        if on_pitch(metres, calibration.length_m, calibration.width_m).mean() < definitions["on_pitch_share"]:
            counts["off_pitch"] += 1  # neighbouring pitch, bench, spectators
            continue
        stats = track_stats(rows[:, 0], metres, calibration.length_m, calibration.width_m, definitions)
        if stats["time_seen_s"] < min_seen_s:
            counts["short"] += 1  # fleeting tracks: false detections, bits of a hidden player
            continue
        out[tid] = stats
        counts["kept"] += 1
    return out, counts


def compute_players(
    tracks_csv: Path, calibration: Calibration, players: list[dict], definitions: dict = DEFINITIONS
) -> dict[str, dict]:
    """Stats per player of players.json (written by `identify`): all their pieces of tracks, in time order."""
    from .drift import follow

    calibration = follow(calibration, tracks_csv.parent)
    rows = load_frames(tracks_csv)
    out = {}
    for player in players:
        parts = [
            rows[tid][(rows[tid][:, 0] >= first) & (rows[tid][:, 0] <= last)]
            for tid, first, last in player["pieces"]
            if tid in rows
        ]
        if not parts:
            continue
        joined = np.concatenate(parts)
        joined = joined[np.argsort(joined[:, 1], kind="stable")]
        joined = joined[np.r_[True, np.diff(joined[:, 1]) > 0]]  # two pieces overlapping a few frames: one row
        metres = calibration.to_pitch(joined[:, 2:4], joined[:, 1])
        out[player["id"]] = track_stats(joined[:, 1], metres, calibration.length_m, calibration.width_m, definitions)
    return out


def draw_heatmaps(players: list[dict], length_m: float, width_m: float, px_per_m: int = 8):
    """One small pitch per player of match.json, warmer where they spent more time (preview image)."""
    import cv2

    tiles = []
    h, w = int(round(width_m * px_per_m)), int(round(length_m * px_per_m))
    for player in players:
        share = (player.get("heatmap") or {}).get("share")
        tile = np.full((h + 24, w + 8, 3), 30, np.uint8)
        if share:
            grid = np.array(share, float)
            level = np.uint8(255 * np.sqrt(grid / grid.max()))
            tile[20 : 20 + h, 4 : 4 + w] = cv2.applyColorMap(
                cv2.resize(level, (w, h), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_INFERNO
            )
        cv2.rectangle(tile, (4, 20), (4 + w - 1, 20 + h - 1), (200, 200, 200), 1)
        cv2.line(tile, (4 + w // 2, 20), (4 + w // 2, 20 + h - 1), (200, 200, 200), 1)
        stats = player["stats"]
        label = f"{player.get('name') or player['id']}  {stats['distance_m']:.0f} m  {stats['sprints']} sprints"
        cv2.putText(tile, label, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return None
    columns = min(4, len(tiles))
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 30))
    return np.concatenate([np.concatenate(tiles[i : i + columns], axis=1) for i in range(0, len(tiles), columns)])
