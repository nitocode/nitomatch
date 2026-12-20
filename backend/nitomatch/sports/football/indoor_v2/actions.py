"""Local postprocessor for locked Indoor V1. No annotations."""

import csv
from collections import defaultdict
import numpy as np
from .policy import control, validate, Calibration


def process(app, doc):
    cfg = validate(app, doc["match"])
    run = app.run_dir(cfg)
    owner = control(run / "positions.csv")
    with (run / "positions.csv").open() as stream:
        ball = {
            round(float(r["time"]) * 10): np.array([float(r["x_m"]), float(r["y_m"])])
            for r in csv.DictReader(stream)
            if r["player"] == "ball" and r["cameras"]
        }
    raw = defaultdict(list)
    for c in cfg.cameras:
        cal = Calibration.load(app.calibration_path(cfg, c))
        info = doc["cameras"][c.id]
        with (run / c.id / "detections.csv").open() as stream:
            pts = [
                (int(r["frame"]) / info["fps"] + info["offset"], (float(r["x1"]) + float(r["x2"])) / 2, float(r["y2"]))
                for r in csv.DictReader(stream)
                if r["kind"] == "ball" and float(r["conf"]) >= 0.25
            ]
        if pts:
            for (t, _, _), xy in zip(pts, cal.to_pitch(np.array(pts)[:, 1:])):
                if -1 < xy[0] < cal.length_m + 1 and 0 < xy[1] < cal.width_m:
                    raw[round(t * 10)].append((c.id, xy))
    length = cal.length_m
    mid = cal.width_m / 2
    events = app.actions(doc["match"])
    by = defaultdict(list)
    for e in events:
        by[round(e["t"] * 10)].append(e)

    def near(k, a, b):
        return [e for j in range(k + a, k + b) for e in by.get(j, ())]

    def held(j):
        return owner.get(j, ("", "", False))

    def goal(p):
        return min(p[0], length - p[0])

    def distance(p):
        return np.hypot(goal(p), p[1] - mid)

    out = []
    for row in doc["items"]:
        k = round((row["seconds"] - 1) * 10)
        v = set(row["suggested"]) - {"rien"}
        labels = set(v)
        notes = []
        es = near(k, 0, 20)
        passes = [e for e in es if e["type"] == "pass"]
        shots = [e for e in es if e["type"] == "shot"]

        def tick(e):
            return round(e["t"] * 10)

        def received_by_opponent(e):
            return any(
                x["type"] == "interception"
                and x["team"] != e["team"]
                and np.hypot(x["x_m"] - e["x_to_m"], x["y_m"] - e["y_to_m"]) < 1
                and sum(held(q)[0] == x.get("player") for q in range(tick(x), tick(x) + 6)) >= 3
                for x in near(tick(e), 1, 26)
            )

        def transfer(e):
            j = tick(e)
            if any(
                x["type"] == "save" or (x["type"] == "shot" and not e.get("success"))
                for x in near(j, -6, 1)
                if x["type"] != "save" or j - tick(x) <= 3
            ):
                return False
            if not e.get("success") and not 0 < e["y_m"] < cal.width_m:
                return False
            path = [ball[q] for q in range(j + 1, j + 8) if q in ball]
            if e.get("success"):
                return True
            if np.hypot(e["x_m"] - e["x_to_m"], e["y_m"] - e["y_to_m"]) > 15 and received_by_opponent(e):
                return True
            if len(path) < 3 or np.hypot(e["x_m"] - e["x_to_m"], e["y_m"] - e["y_to_m"]) > 15:
                return False
            return max(np.linalg.norm(p - path[0]) for p in path) > 1.8

        if "passe" in v and passes and not any(map(transfer, passes)):
            labels.discard("passe")
            notes.append("transmission non confirmée")
        if "interception" in v:
            confirmed = any(
                e["type"] == "pass"
                and e.get("success")
                and any(x["type"] == "interception" and x["team"] != e["team"] for x in near(tick(e), -20, 0))
                for e in passes
            )
            for e in es:
                if e["type"] != "interception":
                    continue
                j = tick(e)
                if any(
                    x["type"] == "pass" and x["team"] != e["team"] and not x.get("success") and received_by_opponent(x)
                    for x in near(j, -25, -14)
                ):
                    confirmed = True
                prior = near(j, -14, 0)
                opposition = any(x.get("team") != e["team"] and x["type"] in ("pass", "interception") for x in prior)
                stable = sum(held(q)[0] == e.get("player") for q in range(j, j + 7)) >= 3
                if (
                    stable
                    and opposition
                    and any(held(q)[1] and held(q)[1] != e["team"] for q in range(j - 10, j))
                    and not any(x["type"] == "pass" and x.get("team") == e["team"] for x in prior)
                ):
                    confirmed = True
            if not confirmed:
                labels.discard("interception")
                notes.append("changement de contrôle incertain")
                if any(e.get("success") and transfer(e) for e in passes):
                    labels.add("passe")
        for e in es:
            if e["type"] == "interception" and any(
                x["type"] == "shot" and x["team"] != e["team"] for x in near(tick(e), -6, 0)
            ):
                if sum(held(q)[0] == e.get("player") for q in range(tick(e), tick(e) + 5)) >= 2:
                    labels.add("interception")
                    notes.append("tir coupé par un adversaire")
        if "tir" in v:
            if not shots and passes and not any(distance(ball[q]) < 4 for q in range(k, k + 24) if q in ball):
                labels.discard("tir")
                notes.append("frappe isolée sans approche confirmée")
            for e in shots:
                j = tick(e)
                if min(e["x_m"], length - e["x_m"]) > 12 and not any(
                    distance(ball[q]) < 4 for q in range(j, j + 12) if q in ball
                ):
                    labels.discard("tir")
                    labels.add("passe")
                    notes.append("ballon transversal loin du but")
        if not v and not any(e["type"] == "pass" and e.get("success") for e in near(k, -8, 0)):
            # Sustained free flight ending at a player or after a restart.
            for j in range(k, k + 14):
                if not all(q in ball for q in range(j, j + 7)):
                    continue
                delta = np.diff([ball[q] for q in range(j, j + 7)], axis=0)
                flight = np.linalg.norm(ball[j + 6] - ball[j])
                if (
                    flight > 4
                    and sum(np.linalg.norm(delta, axis=1)) < flight * 1.25
                    and sum(not held(q)[0] for q in range(j + 1, j + 6)) >= 4
                    and max(np.linalg.norm(delta, axis=1)) < 2.6
                ):
                    labels.add("passe")
                    notes.append("vol libre régulier")
                    break
        # A shot near goal can disappear from the fused track during the strike.
        if "tir" not in v and not passes and "passe" not in labels and not (out and "tir" in out[-1]["actions"]):
            for j in range(k, k + 18):
                if j not in ball or not 2.5 < distance(ball[j]) < 6:
                    continue
                if not any(held(q)[0] for q in range(j - 2, j + 3)):
                    continue
                support = {cam for q in range(j + 1, j + 6) for cam, p in raw.get(q, ()) if distance(p) < 2.2}
                if (
                    support
                    and any(distance(ball[q]) < 2.6 for q in range(j + 1, j + 6) if q in ball)
                    and distance(ball[j]) > 3.5
                ):
                    labels.add("tir")
                    notes.append("accélération vers le but")
                    break
        quality = sum(j in ball for j in range(k, k + 20))
        if quality < 10:
            notes.append("suivi incomplet")
        # Prioritize unresolved signals instead of every corrected decision.
        risks = []
        if quality < 10:
            risks.append("suivi incomplet")
        if "interception" in labels:
            risks.append("contrôle adverse à confirmer")
        if "passe" in labels and passes and not any(e.get("success") for e in passes):
            risks.append("réception incertaine")
        if "passe" in labels and not passes:
            risks.append("transmission déduite")
        if not labels:
            track = [ball[q] for q in range(k, k + 20) if q in ball]
            if track and max(np.linalg.norm(p - track[0]) for p in track) > 4:
                risks.append("déplacement sans action")
            if any(distance(p) < 5 for p in track):
                risks.append("proximité du but")
        out.append(dict(id=row["id"], actions=sorted(labels), review=bool(risks), reasons=notes + risks))
    return out
