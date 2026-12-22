"""The match's figures, per player (side 0 = player A, side 1 = player B; a doubles team in doubles), from the
points read (events.py), the score decoded (scoring.py) and the shots named (shots.py).

Every figure counts what was seen: a serve or a bounce the camera missed is left out of a ratio rather than
guessed, and each ratio comes with the number it is out of (`n`), so that the advice (advice.py) does not judge on
three serves.
"""

from __future__ import annotations

import numpy as np

from .court import LENGTH, NET_Y, WIDTH

GRID_M = 1.0  # heat map cells
GROUND = ("forehand", "backhand", "groundstroke")


def _ratio(num: int, den: int) -> dict:
    return {"value": round(num / den, 3) if den else None, "num": int(num), "n": int(den)}


def _mean(vals: list[float]) -> dict:
    return {"value": round(float(np.mean(vals)), 2) if vals else None, "n": len(vals)}


def _top(vals: list[float]) -> float | None:
    return round(float(np.max(vals)), 1) if vals else None


def compute(points: list[dict], hits_by_point: list[list], players, sps: float, pps: int = 1) -> dict:
    """`points`: the points as match.json gives them (sides decoded); `hits_by_point`: their hits (events.Hit with
    `side` set); `players`: the slots' positions."""
    out = {}
    for side in (0, 1):
        s = {
            "points_won": 0,
            "points": 0,
            "serve_points": 0,
            "first_in": 0,
            "first_seen": 0,
            "double_faults": 0,
            "aces": 0,
            "won_first": 0,
            "played_first": 0,
            "won_second": 0,
            "played_second": 0,
            "return_points": 0,
            "return_won": 0,
            "winners": 0,
            "errors": 0,
        }
        kinds: dict[str, int] = {}
        speeds: dict[str, list[float]] = {}
        depth = {"short": 0, "middle": 0, "deep": 0}
        direction = {"cross": 0, "middle": 0, "line": 0, "angle": 0}
        clear: list[float] = []
        behind: list[float] = []
        off_centre: list[float] = []
        at_net = 0
        run: list[float] = []
        return_depth = {"short": 0, "middle": 0, "deep": 0}
        for p, hits in zip(points, hits_by_point):
            if p.get("ignored"):
                continue
            s["points"] += 1
            won = p.get("winner") == side
            s["points_won"] += int(won)
            serving = p.get("server") == side
            if serving:
                s["serve_points"] += 1
                if p.get("serve_seen"):
                    s["first_seen"] += 1
                    if not p.get("first_fault"):
                        s["first_in"] += 1
                        s["played_first"] += 1
                        s["won_first"] += int(won)
                    else:
                        s["played_second"] += 1
                        s["won_second"] += int(won)
                if p.get("how") == "double_fault":
                    s["double_faults"] += 1
                if p.get("how") == "ace":
                    s["aces"] += 1
            elif p.get("server") is not None:
                s["return_points"] += 1
                s["return_won"] += int(won)
            last_side = hits[-1].side if hits else None
            if p.get("how") in ("winner", "ace") and last_side == side:
                s["winners"] += 1
            if p.get("how") == "error" and last_side == side:
                s["errors"] += 1
            near_net = False
            for h in hits:
                if h.side != side:
                    continue
                kinds[h.kind] = kinds.get(h.kind, 0) + 1
                sp = h.detail.get("speed_kmh")
                if sp is not None:
                    key = h.kind if h.kind != "serve" else ("serve_second" if h.detail.get("second") else "serve_first")
                    speeds.setdefault(key, []).append(sp)
                if h.kind in GROUND or (h.kind in ("return", "lob", "drop") and h.detail.get("stroke")):
                    if "depth" in h.detail:
                        depth[h.detail["depth"]] += 1
                    if "direction" in h.detail:
                        direction[h.detail["direction"]] += 1
                    if "net_clearance" in h.detail:
                        clear.append(h.detail["net_clearance"])
                if h.kind == "return" and "depth" in h.detail:
                    return_depth[h.detail["depth"]] += 1
                y = float(h.pos[1])
                from_base = -y if h.end == 0 else y - LENGTH
                if h.kind not in ("serve",):
                    behind.append(from_base)
                if abs(y - NET_Y) < 5.0:
                    near_net = True
            at_net += int(near_net)
            # distance run during the point, by the slot this side stood in
            slots = p.get("slots", {}).get(str(side), [])
            f0, f1 = int(p["t0"] * sps), int(p["t1"] * sps) + 1
            d = 0.0
            for slot in slots:
                tr = players.pos[slot, f0:f1]
                ok = np.isfinite(tr[:, 0])
                if ok.sum() > 2:
                    steps = np.linalg.norm(np.diff(tr[ok], axis=0), axis=1)
                    d += float(steps[steps < 1.0].sum())
            if slots:
                run.append(d / len(slots))
            # recovery: how far from the middle of the baseline area the player is when the opponent hits
            for h in hits:
                if h.side == side or not slots:
                    continue
                x = players.pos[slots[0], h.f, 0]
                if np.isfinite(x):
                    off_centre.append(abs(float(x) - WIDTH / 2))
        groundstrokes = sum(depth.values())
        out[str(side)] = {
            "points_won": s["points_won"],
            "points": s["points"],
            "first_serve_in": _ratio(s["first_in"], s["first_seen"]),
            "double_faults": _ratio(s["double_faults"], s["serve_points"]),
            "aces": s["aces"],
            "won_on_first": _ratio(s["won_first"], s["played_first"]),
            "won_on_second": _ratio(s["won_second"], s["played_second"]),
            "return_won": _ratio(s["return_won"], s["return_points"]),
            "winners": s["winners"],
            "errors": s["errors"],
            "shots": kinds,
            "speed": {k: {"mean": round(float(np.mean(v)), 1), "max": _top(v), "n": len(v)} for k, v in speeds.items()},
            "depth": {**depth, "n": groundstrokes},
            "direction": {**direction, "n": sum(direction.values())},
            "return_depth": {**return_depth, "n": sum(return_depth.values())},
            "net_clearance": _mean(clear),
            "behind_baseline": _mean(behind),
            "off_centre": _mean(off_centre),
            "at_net": _ratio(at_net, s["points"]),
            "run_per_point": _mean(run),
        }
    rally_len = [len(h) for p, h in zip(points, hits_by_point) if not p.get("ignored") and h]
    out["match"] = {
        "points": sum(1 for p in points if not p.get("ignored")),
        "rally_mean": round(float(np.mean(rally_len)), 1) if rally_len else None,
        "rally_max": int(max(rally_len)) if rally_len else None,
        "short_rallies": _ratio(sum(1 for n in rally_len if n <= 4), len(rally_len)),
    }
    return out


def heatmap(players, sides_by_sample: np.ndarray, pps: int = 1) -> dict:
    """Where each side stood, on its own half seen from its baseline (the halves folded onto end A): counts per
    GRID_M cell, x across (-3 .. WIDTH + 3), y from the net back to 7 m behind the baseline."""
    nx = int(np.ceil((WIDTH + 6) / GRID_M))
    ny = int(np.ceil((NET_Y + 7) / GRID_M))
    grids = {"0": np.zeros((ny, nx), int), "1": np.zeros((ny, nx), int)}
    k = players.pos.shape[0]
    n = players.pos.shape[1]
    for slot in range(k):
        end = int(players.side[slot])
        pos = players.pos[slot]
        ok = np.isfinite(pos[:, 0]) & (sides_by_sample[:, end] >= 0)
        idx = np.flatnonzero(ok)[:: max(1, n // 20000)]
        for i in idx:
            x, y = pos[i]
            if end == 1:  # fold: seen from its own baseline
                x, y = WIDTH - x, LENGTH - y
            gx = int((x + 3) / GRID_M)
            gy = int((NET_Y - y) / GRID_M)
            if 0 <= gx < nx and 0 <= gy < ny:
                grids[str(int(sides_by_sample[i, end]))][gy, gx] += 1
    return {"cell_m": GRID_M, "x0": -3.0, "rows_from_net": True, "grids": {s: g.tolist() for s, g in grids.items()}}
