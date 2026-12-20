"""Shots read from the strike itself (indoor V2.1). Reads tracks, raw detections and native events only.

A shot is struck hard: the ball blurs, the detector sees it faintly or not at all, and the fused path
guesses a height that bends it away from the goal. The native engine then reads "a pass nobody got, then
an interception by an opponent". Two readings bring those shots back, and a third removes shots that were
never struck:

A. `stopped`: a failed pass that ends in front of the goal its team attacks, in an opponent's feet, without
   the ball having been seen sharp on its way, nor again where it was struck. A pass rolls and stays sharp;
   a shot does not.
B. `flights`: a fast straight run of faint detections leaving the player who had the ball, towards that
   goal, while the ball is seen nowhere else. A shot, whatever came next (blocked, back to the shooter).
C. `decoys`: a mark on the pitch that the detector takes for a ball, at the same place all match long.
   Next to a ball held near it, it made a "close-range strike" out of nothing.

No annotation is read here. The reasons written in the result are in French, like the profile's others.
"""

import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .policy import CLOSE, Calibration, close_range, control, validate

P = {
    "far_m": 17.0,  # a shot leaves at most this far from the goal line it goes to (just past halfway)
    "front_m": 6.5,  # "in front of the goal": at most this far from that goal line...
    "wide_m": 2.0,  # ...and at most this far outside a post (the native engine's margin for a shot)
    "gain_m": 3.0,  # the ball got this much nearer to the goal line
    "cone_deg": 25.0,  # the ball's way, at most this far off the line from the striker to the goal's centre
    "wait_s": 2.2,  # A: the opponent has it at most this long after the strike
    "sharp": 0.6,  # a ball "seen sharp": detected with this confidence at least
    "seen": 0.5,  # ...and "seen", if not sharp, from this one
    "fast_ms": 11.0,  # B: a struck ball goes at least this fast (40 km/h, as the native engine's shots)
    "top_ms": 70.0,  # ...and one camera alone overrates a ball in the air: no more than this
    "run_m": 2.5,  # B: the faint detections line up over this distance at least
    "firm": 0.3,  # B: ...and one of them at least is this sure: fainter marks alone line up by chance
    "elsewhere_m": 2.0,  # B: a sharp ball this far from the run, while it runs, is the real ball
    "keeper_m": 3.0,  # stopped this close to the goal line, in front of the goal: the goalkeeper's save
    "faint": 0.2,  # a sighting counts from this confidence (B takes every detection: a blurred ball is faint)
}
BEAT = 25  # sightings are counted by 25ths of a second, whatever the camera's rate


class Scene:
    """What one run saw: the fused ball and players (10 per second) and each camera's ball detections.
    `cameras`: each camera's `fps`, `offset`, `frames` and `width` (the result's `cameras`)."""

    def __init__(self, run: Path, calibrations: dict, cameras: dict):
        cal = next(iter(calibrations.values()))
        self.length, self.width, self.goal_width = cal.length_m, cal.width_m, cal.goal_width_m
        self.centre = self.width / 2
        self.owner = control(run / "positions.csv")
        self.ball, sides = {}, defaultdict(lambda: defaultdict(list))
        with (run / "positions.csv").open() as stream:
            for r in csv.DictReader(stream):
                k = round(float(r["time"]) * 10)
                if r["player"] == "ball":
                    if r["cameras"]:
                        self.ball[k] = np.array([float(r["x_m"]), float(r["y_m"])])
                elif r["team"]:
                    sides[r["team"]][k // 100].append(float(r["x_m"]))
        # where each team stands, by stretches of 10 s: the team further back defends that goal
        self.sides = {team: {b: float(np.median(v)) for b, v in bins.items()} for team, bins in sides.items()}
        self.sight, self.frames = {}, {}
        for cam, cal in calibrations.items():
            info = cameras[cam]
            rows = []
            with (run / cam / "detections.csv").open() as stream:
                for r in csv.DictReader(stream):
                    if r["kind"] == "ball":
                        rows.append([float(r[k]) for k in ("frame", "conf", "x1", "y1", "x2", "y2")])
            a = np.array(rows).reshape(-1, 6)
            xy = cal.to_pitch(np.column_stack([(a[:, 2] + a[:, 4]) / 2, a[:, 5]])) if len(a) else np.zeros((0, 2))
            ok = np.isfinite(xy).all(axis=1)
            ok &= (xy[:, 0] > -2) & (xy[:, 0] < self.length + 2) & (xy[:, 1] > -2) & (xy[:, 1] < self.width + 2)
            cell = info["width"] / 180
            cells = np.column_stack([(a[:, 2] + a[:, 4]) / 2 // cell, (a[:, 3] + a[:, 5]) / 2 // cell]).astype(int)
            decoy = self._decoys(a[:, 0], a[:, 1], cells, info["frames"])
            keep = ok & ~decoy
            self.sight[cam] = {
                "t": a[keep, 0] / info["fps"] + info["offset"],
                "xy": xy[keep],
                "conf": a[keep, 1],
                "rows": a[keep],
            }
            self.frames[cam] = (info["fps"], info["offset"])

    @staticmethod
    def _decoys(frames, conf, cells, total):
        """C. Detections on a spot of the picture where something faint is "seen" all match long (1 % of the
        frames, half of them under 0.4). A ball lying still is seen sharp: it stays."""
        seen, scores = defaultdict(set), defaultdict(list)
        for f, c, cell in zip(frames, conf, map(tuple, cells)):
            seen[cell].add(f)
            scores[cell].append(c)
        bad = {cell for cell, fs in seen.items() if len(fs) >= max(25, total / 100) and np.median(scores[cell]) < 0.4}
        near = {(x + i, y + j) for x, y in bad for i in (-1, 0, 1) for j in (-1, 0, 1)}
        return np.array([tuple(cell) in near and c < 0.6 for c, cell in zip(conf, map(tuple, cells))], dtype=bool)

    def depth(self, x, goal):
        return x if goal == 0 else goal - x

    def in_front(self, point, goal, depth):
        """Is a point in front of that goal: at most `depth` from its line, no further than `wide_m` past a post?"""
        wide = abs(point[1] - self.centre) - self.goal_width / 2
        return self.depth(point[0], goal) <= depth and wide <= P["wide_m"]

    def attacked(self, team, t):
        """The goal line (x) a team attacks at t, from where both teams stood within two minutes of it."""
        if team not in self.sides or len(self.sides) != 2:
            return None
        b = int(t // 10)
        mean = {}
        for name, bins in self.sides.items():
            near = [x for k, x in bins.items() if abs(k - b) <= 12]
            if not near:
                return None
            mean[name] = np.median(near)
        other = next(n for n in mean if n != team)
        if abs(mean[team] - mean[other]) < 1.0:
            return None
        return self.length if mean[team] < mean[other] else 0.0

    def cone(self, start, way, goal):
        """Angle (degrees) between a ball's way and the line from where it starts to the goal's centre."""
        to_goal = np.array([goal, self.centre]) - start
        cos = float(way @ to_goal) / max(1e-6, np.linalg.norm(way) * np.linalg.norm(to_goal))
        return math.degrees(math.acos(max(-1.0, min(1.0, cos))))

    def seen(self, cam, a, b, least=0.0):
        s = self.sight[cam]
        pick = (s["t"] > a) & (s["t"] <= b) & (s["conf"] >= least)
        return s["t"][pick], s["xy"][pick], s["conf"][pick]


def _segment(points, a, b):
    """Distance of points to the segment a-b."""
    ab = b - a
    u = np.clip(((points - a) @ ab) / max(1e-6, ab @ ab), 0, 1)
    return np.linalg.norm(points - (a + u[:, None] * ab), axis=1)


def _stop(events, e):
    """The opponent's interception that ends a failed pass, where the pass ended."""
    for x in events:
        if x["type"] != "interception" or x.get("team") in (None, e["team"]):
            continue
        if 0 < x["t"] - e["t"] <= P["wait_s"] and np.hypot(x["x_m"] - e["x_to_m"], x["y_m"] - e["y_to_m"]) <= 1.5:
            return x
    return None


def stopped(scene: Scene, events: list) -> list:
    """A. Failed passes that were shots stopped in front of the goal."""
    found = []
    for e in events:
        if e["type"] != "pass" or e.get("success") or not e.get("team") or e.get("x_m") is None:
            continue
        goal = scene.attacked(e["team"], e["t"])
        stop = _stop(events, e)
        if goal is None or stop is None:
            continue
        start, end = np.array([e["x_m"], e["y_m"]]), np.array([e["x_to_m"], e["y_to_m"]])
        d0, d1 = scene.depth(start[0], goal), scene.depth(end[0], goal)
        if d0 > P["far_m"] or d0 - d1 < P["gain_m"] or not scene.in_front(end, goal, P["front_m"]):
            continue
        if scene.cone(start, end - start, goal) > P["cone_deg"]:
            continue
        # the strike: the last time a camera saw the ball sharp at the passer's feet (events tick 10 a second)
        t0 = e["t"]
        for cam in scene.sight:
            ts, xy, _ = scene.seen(cam, e["t"] - 0.15, e["t"] + 0.25, P["sharp"])
            at_feet = ts[np.linalg.norm(xy - start, axis=1) <= 1.0] if len(ts) else ts
            if len(at_feet):
                t0 = max(t0, float(at_feet.max()))
        # between the strike and the stop, the ball of a shot is seen sharp only where it was stopped
        way = end - start
        arrival, rolled, stayed = stop["t"], set(), set()
        for cam in scene.sight:
            ts, xy, conf = scene.seen(cam, t0 + 0.08, stop["t"], P["faint"])
            if not len(ts):
                continue
            near = ts[np.linalg.norm(xy - end, axis=1) <= 2.5]
            if len(near):
                arrival = min(arrival, float(near[0]))
            before_end = ((xy - start) @ way) / (way @ way) < 0.75
            on_way = (_segment(xy, start, end) <= 3.0) & before_end & (conf >= P["sharp"])
            rolled |= set(np.round(ts[on_way] * BEAT))
            back = (np.linalg.norm(xy - start, axis=1) <= 1.5) & (ts >= t0 + 0.3) & (conf >= P["seen"])
            stayed |= set(np.round(ts[back] * BEAT))
        if len(rolled) >= 2 or len(stayed) >= 2:
            continue  # seen sharp on its way: it rolled, a pass; seen again where it was struck: it never left
        found.append(
            {
                "t": round(t0, 2),
                "arrival": round(arrival, 2),
                "kind": "A",
                "player": e.get("player"),
                "team": e["team"],
                "goal": goal,
                "pass": e,
                "note": "frappe arrêtée devant le but, ballon jamais vu net en chemin",
            }
        )
    return found


def flights(scene: Scene) -> list:
    """B. Fast straight runs of faint detections leaving the player who had the ball, towards the goal he
    attacks, while the ball is seen sharp nowhere else."""
    hits = []
    for k in sorted(scene.owner):
        player, team, _ = scene.owner[k]
        if k not in scene.ball:
            continue
        t, start = k / 10, scene.ball[k]
        goal = scene.attacked(team, t)
        if goal is None or scene.depth(start[0], goal) > P["far_m"]:
            continue
        for cam in scene.sight:
            ts, xy, conf = scene.seen(cam, t, t + 0.6)
            if len(ts) < 3:
                continue
            # only what left the player towards that goal
            pick = (np.linalg.norm(xy - start, axis=1) >= 1.5) & (
                scene.depth(start[0], goal) - scene.depth(xy[:, 0], goal) >= 0.5
            )
            ts, xy, conf = ts[pick], xy[pick], conf[pick]
            best = None
            for i in range(len(ts)):
                for j in range(i + 1, len(ts)):
                    dt = ts[j] - ts[i]
                    if dt < 0.03:
                        continue
                    v = (xy[j] - xy[i]) / dt
                    speed = float(np.linalg.norm(v))
                    if not P["fast_ms"] <= speed <= P["top_ms"]:
                        continue
                    # it left the player: its line passes at his feet, when he had the ball
                    off = xy[i] - start
                    left = ts[i] - float(off @ v) / speed**2
                    if not t - 0.2 <= left <= t + 0.3 or abs(float(off[0] * v[1] - off[1] * v[0])) / speed > 1.5:
                        continue
                    on = np.linalg.norm(xy - (xy[i] + (ts - ts[i])[:, None] * v), axis=1) <= 1.0
                    frames = sorted(set(np.round(ts[on] * BEAT)))
                    if len(frames) < 3:
                        continue
                    first, last = xy[on][np.argmin(ts[on])], xy[on][np.argmax(ts[on])]
                    if np.linalg.norm(last - first) < P["run_m"]:
                        continue
                    if scene.depth(start[0], goal) - scene.depth(last[0], goal) < P["gain_m"]:
                        continue
                    if scene.cone(start, v, goal) > P["cone_deg"]:
                        continue
                    score = (len(frames), float(conf[on].sum()))
                    if best is None or score > best["score"]:
                        best = {
                            "t": round(left, 2),
                            "arrival": round(float(ts[on].max()), 2),
                            "kind": "B",
                            "player": player,
                            "team": team,
                            "goal": goal,
                            "score": score,
                            "first": (float(ts[i]), xy[i]),
                            "v": v,
                            "span": (float(ts[on].min()), float(ts[on].max())),
                            "sharp": float(np.median(conf[on])),
                            "firm": float(conf[on].max()),
                            "note": f"vol rapide vers le but vu par {cam} ({len(frames)} images, {speed * 3.6:.0f} km/h au sol)",
                        }
            if best:
                # the real ball, seen sharp somewhere else while this runs: at the player's feet, as a rule
                t1, p1 = best["first"]
                best["elsewhere"] = 0
                for other in scene.sight:
                    us, uxy, _ = scene.seen(other, best["span"][0] - 0.02, best["span"][1] + 0.02, P["sharp"])
                    if len(us):
                        away = np.linalg.norm(uxy - (p1 + (us - t1)[:, None] * best["v"]), axis=1) > P["elsewhere_m"]
                        best["elsewhere"] += len(set(np.round(us[away] * BEAT)))
                hits.append(best)
    # one strike, seen from several instants and cameras: keep its best sighting
    hits.sort(key=lambda h: h["t"])
    found = []
    for h in hits:
        if found and h["t"] - found[-1]["t"] <= 0.8:
            if h["score"] > found[-1]["score"]:
                found[-1] = h
        else:
            found.append(h)
    return found


def struck(h: dict, events: list) -> bool:
    """Is a fast run a strike: not a ball seen sharp most of its way (it rolled: a pass), not a run of faint
    marks alone or while the ball is seen sharp elsewhere, and no team-mate got it."""
    if h["sharp"] >= P["sharp"] or h["firm"] < P["firm"] or h["elsewhere"] >= 2:
        return False
    return not any(
        e["type"] == "pass" and e.get("success") and e.get("player") == h["player"] and abs(e["t"] - h["t"]) <= 0.4
        for e in events
    )


def strikes(scene: Scene, events: list) -> list:
    """Every shot read from the strike, once, with the failed pass the engine made of it when it did.
    `seen` tells whether a fast run was seen (B) or the shot only follows from an unseen flight (A alone)."""
    found = stopped(scene, events)
    # B needs every camera watching: one sampled under the engine's 10 a second cannot tell the ball is elsewhere
    watching = min(fps for fps, _ in scene.frames.values()) >= 10
    for h in flights(scene) if watching else []:
        if not struck(h, events):
            continue
        same = [s for s in found if abs(h["t"] - s["t"]) <= 0.8]
        for s in same:
            s["seen"] = True
        if same:
            continue
        h["seen"] = True
        h["pass"] = next(
            (
                e
                for e in events
                if e["type"] == "pass"
                and not e.get("success")
                and e.get("player") == h["player"]
                and abs(e["t"] - h["t"]) <= 0.4
            ),
            None,
        )
        found.append(h)
    native = [e["t"] for e in events if e["type"] == "shot"]
    return sorted((s for s in found if not any(abs(s["t"] - t) <= 0.8 for t in native)), key=lambda s: s["t"])


def still_close(scene: Scene, cal, t: float, cam: str) -> bool:
    """C. Is the profile's close-range strike at t on that camera still there without the decoys?"""
    fps, offset = scene.frames[cam]
    marks = [
        (int(frame), conf, (x1 + x2) / 2, y2)
        for frame, conf, x1, _, x2, y2 in scene.sight[cam]["rows"]
        if abs(frame / fps + offset - t) <= 1.0
    ]
    return any(abs(u - t) <= 0.05 for u in close_range(marks, cal, fps, offset))


def improve(app, doc: dict, rows: list) -> list:
    """The profile's rows (`actions.process`) with the shots read from the strike, and what follows from a
    shot the engine took for a failed pass: that pass is no pass, the goalkeeper who stopped it intercepted
    nothing (a save), a defender who blocked it away from the line did. `rows` is left as it is."""
    cfg = validate(app, doc["match"])
    by_id = {c.id: c for c in cfg.cameras}
    calibrations = {cam: Calibration.load(app.calibration_path(cfg, by_id[cam])) for cam in doc["cameras"]}
    scene = Scene(app.run_dir(cfg), calibrations, doc["cameras"])
    events = app.actions(doc["match"])
    start = doc["start"]
    count = len(rows)

    def window(t):
        return int((t - start) // 2)

    labels = [set(r["actions"]) for r in rows]
    notes = [list(r["reasons"]) for r in rows]
    evidence = [[] for _ in rows]
    doubt = [False] * count
    by = defaultdict(list)
    for e in events:
        by[window(e["t"])].append(e)

    # C. close-range strikes that only a decoy made
    for i, item in enumerate(doc["items"][:count]):
        claims = [re.fullmatch(rf"([\d.]+) {CLOSE} (.+)", n) for n in item["reasons"]]
        claims = [(float(m[1]), m[2]) for m in claims if m and m[2] in scene.sight]
        if not claims or "tir" not in labels[i] or any(e["type"] == "shot" for e in by[i]):
            continue
        if not any(still_close(scene, calibrations[cam], t, cam) for t, cam in claims):
            labels[i].discard("tir")
            notes[i].append("frappe rapprochée née d’un leurre fixe")

    for s in strikes(scene, events):
        i = window(s["t"])
        # struck in the last instants of a window and stopped in the next: the action is seen in the next
        if window(s["arrival"]) == i + 1 and start + 2 * (i + 1) - s["t"] <= 0.25:
            i += 1
        if not 0 <= i < count:
            continue
        labels[i].add("tir")
        evidence[i].append((s["t"], s["note"]))
        doubt[i] |= not s.get("seen")
        e = s["pass"]
        if e is None:
            continue
        j = window(e["t"])
        if 0 <= j < count and not any(x["type"] == "pass" and x is not e for x in by[j]):
            labels[j].discard("passe")
        stop = _stop(events, e)
        j = window(stop["t"]) if stop else -1
        if not 0 <= j < count:
            continue
        if scene.in_front(np.array([e["x_to_m"], e["y_to_m"]]), s["goal"], P["keeper_m"]):
            if not any(x["type"] == "interception" and x is not stop for x in by[j]):
                labels[j].discard("interception")
            if j != i and "accélération vers le but" in rows[j]["reasons"]:
                labels[j].discard("tir")  # the same shot, read late from the ball lying at the goalkeeper's feet
        else:
            labels[j].add("interception")
    return [
        dict(
            r,
            actions=sorted(labels[i]),
            review=r["review"] or doubt[i],
            reasons=notes[i] + [f"{t:.2f} {n}" for t, n in evidence[i]] + ["tir déduit sans vol vu"] * doubt[i],
        )
        for i, r in enumerate(rows)
    ]
