"""Calibrated agreement between independent temporal peaks before path selection."""

import csv
import numpy as np
from scipy.spatial import cKDTree


def support(query, other):
    # x,y are the projected bottom of a candidate on the pitch. Aerial
    # trajectories may not agree, so never discard a monocular detection.
    out = np.zeros(len(query))
    if not len(other) or not len(query):
        return out
    scale = np.array([1 / 0.055, 1 / 1.35, 1 / 1.35])
    valid = np.isfinite(other).all(1) & (other[:, 3] >= 0.16)
    keep = np.isfinite(query).all(1)
    if not valid.any() or not keep.any():
        return out
    candidates = other[valid]
    dist, idx = cKDTree(candidates[:, :3] * scale).query(query[keep, :3] * scale, distance_upper_bound=1.0)
    ok = np.isfinite(dist)
    out[np.flatnonzero(keep)[ok]] = np.sqrt(candidates[idx[ok], 3]) * (1 - dist[ok] ** 2)
    return out


def confirm(app, match, job):
    from nitomatch.sports.football.pitch import Calibration

    cfg = app.config(match)
    views = []
    for cam in cfg.cameras:
        cal = Calibration.load(app.calibration_path(cfg, cam))
        path = app.run_dir(cfg) / cam.id / "detections.csv"
        with path.open(newline="") as f:
            rows = list(csv.reader(f))
        indices = [i for i, row in enumerate(rows) if row[2] == "ball"]
        data = np.array([rows[i][1:2] + rows[i][3:] for i in indices], float).reshape(-1, 6)
        points = np.empty((len(indices), 4))
        if len(indices):
            points[:, 0] = data[:, 0] + cam.offset_s
            points[:, 1:3] = cal.to_pitch(np.c_[(data[:, 2] + data[:, 4]) / 2, data[:, 5]])
            points[:, 3] = data[:, 1]
        views.append((path, rows, indices, points))
    for k, (path, rows, indices, points) in enumerate(views):
        agreement = support(points, views[1 - k][-1])
        for i, s in zip(indices, agreement):
            conf = float(rows[i][3])
            rows[i][3] = str(round(conf + (1 - conf) * 0.72 * s, 3))
        tmp = path.with_suffix(".part")
        with tmp.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        path.replace(path.with_name("monocular.csv"))
        tmp.replace(path)
        job.say(f"{path.parent.name} {np.count_nonzero(agreement)}/{len(indices)} cross-view matches")
