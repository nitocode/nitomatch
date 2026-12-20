"""Five-a-side laboratory action policy. No annotations or test timestamps."""

from collections import defaultdict
import csv
from itertools import product
import numpy as np
from nitomatch.sports.football.pitch import Calibration

CLOSE = "frappe rapprochée"  # the reason written for a close-range strike, followed by its camera


def validate(app, match):
    cfg = app.config(match)
    if (
        len(cfg.teams) != 2
        or (cfg.players_per_side or 5) != 5
        or len(cfg.cameras) != 2
        or any(c.follows for c in cfg.cameras)
    ):
        raise ValueError("Indoor needs five a side and two fixed cameras")
    for cam in cfg.cameras:
        cal = Calibration.load(app.calibration_path(cfg, cam))
        if not (20 <= cal.length_m <= 50 and 10 <= cal.width_m <= 30 and cal.goal_width_m <= 4):
            raise ValueError("Outside indoor pitch limits")
    return cfg


def shots(path, cal, fps, offset):
    """When a camera's detections file shows a close-range strike."""
    with path.open() as stream:
        marks = [
            (int(r["frame"]), float(r["conf"]), (float(r["x1"]) + float(r["x2"])) / 2, float(r["y2"]))
            for r in csv.DictReader(stream)
            if r["kind"] == "ball"
        ]
    return close_range(marks, cal, fps, offset)


def close_range(marks, cal, fps, offset):
    """The same from ball marks already read: (frame, confidence, x, foot y) in the picture."""
    marks = [m for m in marks if m[1] >= 0.16]
    if not marks:
        return
    xy = cal.to_pitch(np.array([m[2:] for m in marks]))
    by = defaultdict(list)
    for (frame, conf, _, _), pt in zip(marks, xy):
        if np.isfinite(pt).all():
            by[frame].append((pt, conf))
    step = max(1, round(0.04 * fps))
    for f in sorted(by):
        if not all(j in by for j in (f - step, f + step, f + 2 * step, f + 3 * step)):
            continue
        for a, score in by[f]:
            if score < 0.6:
                continue
            goal = np.array([0 if a[0] < cal.length_m / 2 else cal.length_m, cal.width_m / 2])
            dist = np.linalg.norm(goal - a)
            if not 1.5 < dist < 8:
                continue
            if not any(
                0.06 < np.linalg.norm(prev - a) < 1.1 and (a - prev) @ (goal - a) <= 0 for prev, _ in by[f - step]
            ):
                continue
            for seq in product(*(by[f + i * step] for i in [1, 2, 3])):
                b, c, d = [p for p, _ in seq]
                if max(s for _, s in seq) < 0.30:
                    continue
                v = d - a
                travel = np.linalg.norm(v)
                if not 10 < travel * fps / (3 * step) < 35 or abs(v[0]) < 0.3 * travel or v[0] * (goal[0] - a[0]) <= 0:
                    continue
                if abs(a[1] + (goal[0] - a[0]) * v[1] / v[0] - goal[1]) > cal.goal_width_m / 2 + 1.6:
                    continue
                if np.linalg.norm(d - goal) >= dist - 1:
                    continue
                if (
                    all((q - p) @ v > 0 for p, q in [(a, b), (b, c), (c, d)])
                    and sum(np.linalg.norm(q - p) for p, q in [(a, b), (b, c), (c, d)]) < 1.12 * travel
                ):
                    yield f / fps + offset
                    break


def control(path):
    points = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            points[round(float(row["time"]) * 10)][row["player"]] = (
                row["team"],
                np.array([float(row["x_m"]), float(row["y_m"])]),
                row["cameras"],
            )
    owners = {}
    for k, frame in points.items():
        if "ball" not in frame or not frame["ball"][2]:
            continue
        b = frame["ball"][1]
        nearby = sorted(
            (np.linalg.norm(p - b), pid, team) for pid, (team, p, _) in frame.items() if pid != "ball" and team
        )
        if nearby and nearby[0][0] <= 1.2:
            _, pid, team = nearby[0]
            owners[k] = (pid, team, any(t != team and dist < 1.6 for dist, _, t in nearby))
    return owners


def decisions(events, owners, origins, start, end):
    bins = defaultdict(set)
    why = defaultdict(list)

    def record(t, label, note):
        if start <= t < end:
            i = int((t - start) // 2)
            bins[i].add(label)
            why[i].append(f"{t:.2f} {note}")

    for e in events:
        t = e["t"]
        k = round(t * 10)
        if e["type"] == "shot":
            record(t, "tir", "tir natif")
        if e["type"] == "interception":
            # Require possession sustained past the first touch, or a contested recovery.
            if any(
                x["type"] == "interception"
                and x["team"] != e["team"]
                and abs(x["t"] - t) <= 0.5
                and np.hypot(x["x_m"] - e["x_m"], x["y_m"] - e["y_m"]) > 5
                for x in events
            ):
                continue
            touches = [owners[j] for j in range(k, k + 6) if j in owners and owners[j][0] == e.get("player")]
            if len(touches) >= 4 or (len(touches) >= 2 and any(d for _, _, d in touches)):
                record(t, "interception", "contrôle confirmé")
        if e["type"] == "pass":
            # A pass engine can merge a ball won in a tackle with a later clearance.
            # Require stable possession on both sides of the contested change.
            # an unknown carrier's pass has no "player" (events.py, since the team-only actions)
            player = e.get("player")
            if any(x["type"] == "goal" and x.get("keeper") == player and 0 <= t - x["t"] < 0.5 for x in events):
                continue
            duel = False
            for j in range(k - 8, k - 2):
                if j not in owners or owners[j][0] != player:
                    continue
                prior = [owners[q] for q in range(j - 5, j) if q in owners]
                after = [owners[q] for q in range(j, j + 5) if q in owners]
                if (
                    sum(t2 != e["team"] and contest for _, t2, contest in prior) >= 3
                    and sum(pid == player for pid, _, _ in after) >= 4
                ):
                    record(j / 10, "interception", "duel puis prise de contrôle")
                    duel = True
                    break
            if not duel:
                record(t, "passe", "passe native")
    for t, cam in origins:
        if not any(e["type"] == "shot" and abs(e["t"] - t) < 0.6 for e in events):
            record(t, "tir", f"{CLOSE} {cam}")
    return bins, why


def revise(app, match, doc):
    cfg = validate(app, match)
    run = app.run_dir(cfg)
    start = max(cfg.known.start or 0, *(c.offset_s for c in cfg.cameras))
    end = doc["end"]
    origins = []
    for c in cfg.cameras:
        info = doc["cameras"][c.id]
        cal = Calibration.load(app.calibration_path(cfg, c))
        for t in shots(run / c.id / "detections.csv", cal, info["fps"], info["offset"]):
            if not any(abs(t - u) < 0.6 for u, _ in origins):
                origins.append((t, c.id))
    bins, notes = decisions(app.actions(match), control(run / "positions.csv"), origins, start, end)
    for row in doc["items"]:
        i = row["id"]
        for label in set(row["suggested"]) - set(row["initial"]) - {"rien", "interception"}:
            bins[i].add(label)
        row["seconds"] = start + 2 * i + 1
        row["suggested"] = sorted(bins[i]) or ["rien"]
        row["reasons"] = notes[i] + row["reasons"]
    doc.update(engine="Indoor 5 · v1", start=start)
    return doc
