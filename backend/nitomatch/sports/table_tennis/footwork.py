"""Footwork from cached poses. Sample at about 8 Hz, independent of video frame rate."""

import numpy as np


def measure(players, slot, start, stop, fps):
    stride = max(1, round(fps / 8))
    sample = slice(start, stop, stride)
    pos = players.pos[slot, sample]
    if len(pos) < 5:
        return None
    ankles = players.kpts[slot, sample, 15:17]
    boxes = players.bbox[slot, sample]
    height = boxes[:, 3] - boxes[:, 1]
    valid = (
        np.isfinite(pos).all(axis=1)
        & np.isfinite(ankles).all(axis=(1, 2))
        & (ankles[:, :, 2] >= 0.5).all(axis=1)
        & (height > 30)
    )
    dt = stride / fps
    # Reject tracking jumps and avoid comparing across missing observations.
    travel = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    pairs = valid[:-1] & valid[1:]
    if pairs.mean() < 0.7 or np.any(travel[pairs] > 6 * dt):
        return None
    # Either ankle moving faster than 0.35 apparent body heights/s.
    motion = np.linalg.norm(np.diff(ankles[:, :, :2], axis=0), axis=2).max(axis=1)
    moving = motion[pairs] > 0.35 * height[:-1][pairs] * dt
    low, high = np.percentile(pos[valid], [5, 95], axis=0)
    return (high - low) * 100, moving.sum() * dt, moving.size * dt, start / fps


def summary(samples):
    if not samples:
        return None
    ranges, active, duration, times = zip(*samples)
    lateral, depth = np.median(ranges, axis=0)
    # A quiet rally to review, not a verdict on the quality of that point.
    quiet = int(np.argmin(np.divide(active, duration)))
    return {
        "n": len(samples),
        "moving": round(float(sum(active) / sum(duration)) * 100),
        "lateral_cm": round(float(lateral)),
        "depth_cm": round(float(depth)),
        "review_s": float(times[quiet]),
    }
