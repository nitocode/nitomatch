"""Adapt native NitoMatch trajectories to Contacts V1 without resampling the input videos."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from itertools import groupby

import cv2
import numpy as np

from .contacts_v1 import predict
from ..fuse import read_positions
from ..pitch import Calibration

TYPES = {"shot": "tir", "pass": "passe", "interception": "interception"}


def video_info(path, offset):
    cap = cv2.VideoCapture(str(path))
    try:
        w, h, fps, n = [cap.get(k) for k in (3, 4, 5, 7)]
    finally:
        cap.release()
    if not all(math.isfinite(x) and x > 0 for x in (w, h, fps, n)):
        raise ValueError(f"Vidéo illisible · {path.name}")
    return dict(
        width=int(w),
        height=int(h),
        fps=fps,
        frames=int(n),
        offset=offset,
        duration=n / fps,
        bytes=path.stat().st_size,
        mtime=path.stat().st_mtime_ns,
    )


def table(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def contact_ticks(folder, info, teams, cancel):
    # Every detected source frame votes. Preserve the closest observed contact
    # inside each 100 ms cell instead of choosing one frame out of six.
    identities = defaultdict(list)
    for r in table(folder / "teams.csv"):
        if r["team"] in teams:
            identities[int(r["track_id"])].append((int(r["first_frame"]), int(r["last_frame"]), teams.index(r["team"])))
    balls = {int(r["frame"]): r for r in table(folder / "ball.csv")}
    choices = [{}, {}]
    count = 0
    for frame, group in groupby(table(folder / "tracks.csv"), lambda r: int(r["frame"])):
        if cancel():
            raise RuntimeError("Analyse interrompue")
        if frame not in balls:
            continue
        row = balls[frame]
        bx = (float(row["x1"]) + float(row["x2"])) / 2
        by = (float(row["y1"]) + float(row["y2"])) / 2
        t = float(row["time"]) + info["offset"]
        tick = round(t * 10)
        people = []
        for r in group:
            if r["kind"] != "person":
                continue
            pid = int(r["track_id"])
            colour = next((k for a, b, k in identities.get(pid, ()) if a <= frame <= b), None)
            if colour is None:
                continue
            x = (float(r["x1"]) + float(r["x2"])) / 2
            y = float(r["y2"])
            height = max(1, y - float(r["y1"]))
            dist = math.hypot(bx - x, by - y) / height
            if dist < 0.45:
                people.append((dist, pid, colour))
        if not people:
            continue
        people.sort()
        dist, pid, colour = people[0]
        if len(people) > 1 and people[1][0] - dist < 0.065:
            continue
        count += 1
        for mode, limit in enumerate((0.4, 0.28)):
            if dist > limit:
                continue
            # Closest foot vs most reliable ball observation.
            cost = dist if not mode else 1 - float(row["conf"]) + 0.25 * dist
            if tick not in choices[mode] or cost < choices[mode][tick][0]:
                choices[mode][tick] = (cost, pid, colour, [bx * 960 / info["width"], by * 540 / info["height"]], t)
    info.update(ball_frames=len(balls), contact_frames=count, contact_ticks=len(choices[0]))
    return choices


def camera_window(choices, center):
    result = []
    for ticks in choices:
        track = {}
        runs = []
        for j in range(36):
            point = ticks.get(center + j - 18)
            if point is None:
                continue
            _, pid, team, xy, _ = point
            track[str(j)] = xy
            if not runs or runs[-1][0] != pid or runs[-1][2] != team or j - runs[-1][1][-1] > 2:
                runs.append((pid, [], team))
            runs[-1][1].append(j)
        result.append(dict(runs=[r for r in runs if len(r[1]) >= 2], track=track))
    return result


def field_tracks(path, length, teams):
    found = read_positions(path, ball=True)
    if "ball" not in found:
        raise ValueError("Aucune trajectoire de ballon exploitable")
    ball = {round(t * 10): np.array([x, y]) / length for t, x, y in found["ball"]["rows"]}
    people = defaultdict(list)
    for player in found.values():
        if player["team"] not in teams:
            continue
        team = teams.index(player["team"])
        for t, x, y in player["rows"]:
            people[round(t * 10)].append((np.array([x, y]) / length, team))
    return ball, people


def field_window(ball, people, center):
    path = {}
    runs = []
    duel = 0
    for j in range(36):
        k = center + j - 18
        if k not in ball:
            continue
        pos = ball[k]
        path[j] = pos
        near = sorted((math.hypot(*(p - pos)), u) for p, u in people.get(k, ()))
        if not near:
            continue
        dist, team = near[0]
        if dist < 0.075 and any(u != team and d < 0.055 for d, u in near):
            duel += 1
        if dist > 0.044 or any(u != team and d < dist + 0.007 for d, u in near):
            continue
        if not runs or j - runs[-1][-1][0] > 2 or team != runs[-1][-1][1]:
            runs.append([])
        runs[-1].append((j, team))
    runs = [r for r in runs if len(r) >= 2]
    turn = brake = 0
    for left, right in zip(runs, runs[1:]):
        a, u = left[-1]
        b, v = right[0]
        if u == v or b - a > 12 or a > 28 or b < 8:
            continue
        dist = np.linalg.norm(path[b] - path[a])
        turn = max(turn, min(1, len(left) / 3, len(right) / 3) * min(1, dist / 0.13) * min(1, dist / (b - a) / 0.025))
        if b - 2 in path and b + 2 in path:
            brake = max(
                brake,
                min(1, np.linalg.norm(path[b] - path[b - 2]) / 0.1)
                * max(0, 1 - np.linalg.norm(path[b + 2] - path[b]) / 0.08),
            )
    return dict(ball=path, runs=runs, duel=duel, turn=turn, brake=brake)


def stoppages(ball, length, width):
    # Only use observed exits beyond a field edge followed by a quiet placement.
    pauses = []
    out = None
    for tick, pos in sorted(ball.items()):
        x, y = pos * length
        if min(x, y, length - x, width - y) < -0.25:
            if out is None:
                out = tick
        if out is None:
            continue
        if tick - out > 200:
            out = None
            continue
        if tick - out < 10 or tick - 3 not in ball or tick + 2 not in ball:
            continue
        if np.linalg.norm(pos - ball[tick - 3]) * length < 0.4 and np.linalg.norm(pos - ball[tick + 2]) * length > 1:
            pauses.append((out * 2.5, tick * 2.5, "auto"))
            out = None
    return pauses


def windows(start, end):
    if end <= start:
        raise ValueError("Les deux vidéos n’ont aucune durée commune")
    for i in range(math.ceil((end - start) / 2)):
        yield start + 2 * i + 1


def analyse(app, match, job):
    config = app.config(match)
    run = app.run_dir(config)
    if len(config.cameras) != 2:
        raise ValueError("Deux caméras sont nécessaires")
    teams = [t.id for t in config.teams]
    offsets = json.loads((run / "players.json").read_bytes())["offsets_s"]
    info = {c.id: video_info(Path(c.file), offsets[c.id]) for c in config.cameras}
    start = max(config.known.start or 0, *(v["offset"] for v in info.values()))
    end = min(
        config.known.end if config.known.end is not None else math.inf,
        *(v["duration"] + v["offset"] for v in info.values()),
    )
    centers = list(windows(start, end))
    cal = Calibration.load(app.calibration_path(config, config.cameras[0]))
    ball, people = field_tracks(run / "positions.csv", cal.length_m, teams)
    pauses = stoppages(ball, cal.length_m, cal.width_m)
    cameras = []
    for n, (name, v) in enumerate(info.items()):
        job.say(f"{name} · {v['width']} × {v['height']} · {v['fps']:.3f} i/s")
        cameras.append(contact_ticks(run / name, v, teams, lambda: job.cancelled))
        job.steps[-1].progress = (n + 1) * 0.35
    events = defaultdict(set)
    for e in app.actions(match):
        if e["type"] in TYPES and start <= e["t"] < end:
            events[int((e["t"] - start) // 2)].add(TYPES[e["type"]])
    items = []
    for i, t in enumerate(centers):
        if job.cancelled:
            raise RuntimeError("Analyse interrompue")
        tick = round(t * 10)
        q = field_window(ball, people, tick)
        pair = [camera_window(x, tick) for x in cameras]
        original = sorted(events[i])
        result, why = predict(dict(time=t, v5=original), q, pair, original, pauses, "PIR")
        items.append(
            dict(
                id=i, seconds=t, suggested=result or ["rien"], initial=original, reasons=why, limit=min(4, 3 + end - t)
            )
        )
        job.steps[-1].progress = 0.7 + 0.3 * (i + 1) / len(centers)
    return dict(
        match=match,
        title=config.name,
        cameras=info,
        start=start,
        end=end,
        items=items,
        engine="Contacts V1 · NitoMatch",
        stops=len(pauses),
    )
