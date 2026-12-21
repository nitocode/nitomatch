"""Team reading, for a scout or a coach: each team as a whole, from positions.csv (`fuse`) and the spells of
possession of events.json (`events`). `stats` writes it into match.json as `team_reading`.

- where the players of each team were, with the ball and without it (heat maps of the team);
- the possession, period by period, and where the ball was while each team had it (thirds along the pitch, lanes
  across it);
- the zones each team controls: every place of the pitch goes to the team of the nearest player seen there, with the
  ball and without it;
- what the cameras showed: a camera that follows play shows a third to a half of an eleven-a-side pitch at a time,
  so every map comes with where and how long the pitch was in view, and the control is read only where it was.

Every map of a team is turned so that the team attacks towards +x (the right of the plan): after half time its
second half is turned half a turn, and the two halves add up. Thirds go from its own goal to the other one, lanes
from its left to its right (y runs from the "top" touchline: facing +x, that touchline is on the left).
"""

from pathlib import Path

import numpy as np

DEFINITIONS = {
    "cell_m": 2.0,  # the side of a cell of the maps
    "step_s": 0.5,  # the match is read every step_s
    "control_min_players": 3,  # the control is read at the moments each team has at least this many players seen
    "map_min_s": 5.0,  # a cell of a control map seen less than this long (in that state of play) stays empty
    "periods_s": [30, 60, 120, 300, 600, 900],  # possession per period: the shortest of these lengths that makes...
    "periods_max": 10,  # ...at most this many periods
    "player_cell_m": 5.0,  # the side of a cell of a player's maps (fewer moments than a team: larger cells)
    "off_pitch_m": 0.5,  # a player's place this far beyond a line is off the pitch (staff, public: a wrong track;
    # the positions themselves stop about 2 m beyond the lines)
}
RASTER_M = 0.5  # what a camera shows is drawn on the pitch at this size, then read at the centre of each cell
FAR_M = 1000.0  # a point of a picture's border this far from the pitch lies (almost) on the horizon: left out
BORDER = 32  # points along each side of a picture, to draw on the pitch what it shows
CHUNK = 64  # moments read together (memory: cells x players x CHUNK distances)


def _grid(length_m: float, width_m: float, cell: float) -> tuple[int, int]:
    """(rows along y, columns along x) of a map: those of the players' heat maps."""
    return int(np.ceil(width_m / cell)), int(np.ceil(length_m / cell))


def _centres(length_m: float, width_m: float, cell: float) -> np.ndarray:
    """(cells, 2) the middle of each cell of a map, row by row, clipped to the pitch (the last cells may be cut)."""
    ny, nx = _grid(length_m, width_m, cell)
    x = np.minimum((np.arange(nx) + 0.5) * cell, length_m - 1e-6)
    y = np.minimum((np.arange(ny) + 0.5) * cell, width_m - 1e-6)
    gx, gy = np.meshgrid(x, y)
    return np.c_[gx.ravel(), gy.ravel()]


def _turned(xy: np.ndarray, turn, length_m: float, width_m: float) -> np.ndarray:
    """Points (..., 2) turned half a turn about the middle of the pitch where `turn` is True."""
    turn = np.asarray(turn, bool)[..., None]
    return np.where(turn, np.array([length_m, width_m]) - xy, xy)


def _binned(xy: np.ndarray, weights: np.ndarray, length_m: float, width_m: float, cell: float) -> np.ndarray:
    """Time per cell of a map (rows along y); points NaN left out, those just off the pitch on its edge cells."""
    ny, nx = _grid(length_m, width_m, cell)
    known = ~np.isnan(xy).any(axis=1)
    grid, _, _ = np.histogram2d(
        np.clip(xy[known, 1], 0, ny * cell - 1e-6),
        np.clip(xy[known, 0], 0, nx * cell - 1e-6),
        bins=(ny, nx),
        range=((0, ny * cell), (0, nx * cell)),
        weights=weights[known],
    )
    return grid


def _share(grid: np.ndarray) -> list | None:
    total = grid.sum()
    return _rounded(grid / total) if total > 0 else None


def _rounded(grid: np.ndarray, digits: int = 4) -> list:
    """A map for JSON: NaN cells are null."""
    return [[None if np.isnan(v) else round(float(v), digits) for v in row] for row in grid]


def _periods(start: float, end: float, d: dict) -> list[tuple[float, float]]:
    length = max(end - start, 0.0)
    step = next((s for s in d["periods_s"] if np.ceil(length / s) <= d["periods_max"]), d["periods_s"][-1])
    edges = list(np.arange(start, end, step)) + [end]
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def cameras_of(run_dir: Path, config, calibration=None, offsets: dict | None = None) -> list[tuple]:
    """(camera, calibration following its movement, offset_s) of each camera of the match file whose calibration
    can be read; `calibration` alone (offset 0) without a match file."""
    from .drift import follow
    from .pitch import Calibration

    offsets = offsets or {}
    out = []
    for camera in getattr(config, "cameras", None) or []:
        path = camera.calibration or Path(config.path).parent / "calib" / f"{camera.id}.json"
        try:
            calib = Calibration.load(Path(path))
        except (OSError, ValueError, KeyError):
            continue
        offset = offsets.get(camera.id, camera.offset_s)
        out.append((camera.id, follow(calib, Path(run_dir) / camera.id), float(offset or 0.0)))
    if not out and calibration is not None:
        out.append((calibration.camera, follow(calibration, Path(run_dir) / calibration.camera), 0.0))
    return out


def _frame(calibration) -> tuple[float, float]:
    """The size of the camera's pictures: that of the movement measured for a camera following play (its
    calibration's `model` is then a level camera, not a picture of the video)."""
    drift = calibration.drift
    if drift is not None and getattr(drift, "follows", False) and drift.size:
        return float(drift.size[0]), float(drift.size[1])
    return float(calibration.model.width), float(calibration.model.height)


def in_view(cameras: list[tuple], times: np.ndarray, points: list[np.ndarray], length_m: float, width_m: float):
    """For each of `points` ((n, 2) places on the pitch), (T, n) True where a camera showed that place at the match
    `times`: the border of each picture, sent onto the pitch, gives the piece of pitch it shows (the part under the
    horizon). None without a camera placed on the pitch."""
    import cv2

    if not cameras:
        return None
    rows, cols = int(np.ceil(width_m / RASTER_M)) + 1, int(np.ceil(length_m / RASTER_M)) + 1
    at = [
        (
            np.clip(np.floor(p[:, 1] / RASTER_M).astype(int), 0, rows - 1),
            np.clip(np.floor(p[:, 0] / RASTER_M).astype(int), 0, cols - 1),
        )
        for p in points
    ]
    out = [np.zeros((len(times), len(p)), bool) for p in points]
    middle = np.array([length_m / 2, width_m / 2])
    for _, calibration, offset in cameras:
        w, h = _frame(calibration)
        side = np.linspace(0.0, 1.0, BORDER, endpoint=False)
        border = np.r_[
            np.c_[side * (w - 1), np.zeros(BORDER)],
            np.c_[np.full(BORDER, w - 1), side * (h - 1)],
            np.c_[(1 - side) * (w - 1), np.full(BORDER, h - 1)],
            np.c_[np.zeros(BORDER), (1 - side) * (h - 1)],
        ]
        for a in range(0, len(times), 256):
            when = np.asarray(times[a : a + 256], float) - offset  # the camera's own clock
            metres = calibration.to_pitch(np.tile(border, (len(when), 1)), np.repeat(when, len(border)))
            metres = metres.reshape(len(when), len(border), 2)
            for k in range(len(when)):
                ground = metres[k]
                with np.errstate(invalid="ignore"):
                    ok = np.isfinite(ground).all(axis=1) & (np.abs(ground - middle).max(axis=1) < FAR_M)
                if ok.sum() < 3:
                    continue
                hull = cv2.convexHull((ground[ok] / RASTER_M - 0.5).astype(np.float32))
                shown = np.zeros((rows, cols), np.uint8)
                cv2.fillPoly(shown, [np.round(hull * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
                for mask, (r, c) in zip(out, at):
                    mask[a + k] |= shown[r, c].astype(bool)
    return out


def read(
    run_dir: Path,
    length_m: float,
    width_m: float,
    goal_width_m: float | None = None,
    cameras: list[tuple] | None = None,
    actions: dict | None = None,
    event_definitions: dict | None = None,
    players_per_side: int | None = None,
    d: dict = DEFINITIONS,
) -> dict | None:
    """The `team_reading` of match.json; None without two teams on the pitch. `cameras` = cameras_of(...): what
    they showed (None or []: the whole pitch counts as seen, and `seen.pitch_share` is null). `actions` =
    events.json: its `spells` say who had the ball (without them, they are read again from the positions)."""
    from . import events as ev

    m = ev.load(Path(run_dir), length_m, width_m, goal_width_m)
    return reading(m, cameras, actions, event_definitions or ev.DEFINITIONS, players_per_side, d)


def holders(m, actions: dict | None, event_definitions: dict) -> np.ndarray:
    """(T,) the index of the team (in sorted order) that has the ball at each instant of `m`, -1 when nobody."""
    from . import events as ev

    names = sorted({t for t in m.teams if t})
    out = np.full(len(m.times), -1)
    if actions and actions.get("spells") is not None:
        found = [(a, b, team) for a, b, team in actions["spells"]]
    else:  # an events.json from before the spells were written: read again from the positions
        found = [
            (float(m.times[a]), float(m.times[b]) + 1 / ev.RATE, team)
            for a, b, team in ev.spells(m, ev.possessions(m, event_definitions))
        ]
    for start, end, team in found:
        if team not in names:
            continue
        a = max(0, int(round((start - m.times[0]) * ev.RATE)))
        b = min(len(m.times), int(round((end - m.times[0]) * ev.RATE)))
        out[a:b] = names.index(team)
    return out


def ball_moments(m, actions: dict | None, event_definitions: dict) -> dict[str, list]:
    """Each player's moments with the ball, [start, end) in seconds of the match: events.json's `held` (read again
    from the positions without it)."""
    from . import events as ev

    if actions and actions.get("held") is not None:
        found = actions["held"]
    else:
        found = [
            [round(float(m.times[p.start]), 2), round(float(m.times[p.end]) + 1 / ev.RATE, 2), m.ids[p.player]]
            for p in ev.possessions(m, event_definitions)
        ]
    out = {}
    for start, end, pid in found:
        if not ev.unknown(pid):
            out.setdefault(pid, []).append([start, end])
    return out


def reading(
    m,
    cameras: list[tuple] | None,
    actions: dict | None,
    event_definitions: dict,
    players_per_side: int | None = None,
    d: dict = DEFINITIONS,
) -> dict | None:
    """`read` on a match already loaded (events.Match)."""
    from . import events as ev

    names = sorted({t for t in m.teams if t})
    if len(names) != 2 or not len(m.times):
        return None
    L, W, cell = m.length_m, m.width_m, d["cell_m"]
    rate = ev.RATE
    team_of = np.array([names.index(t) if t in names else -1 for t in m.teams], int)
    has = holders(m, actions, event_definitions)
    defends = ev.defended_goal(m, event_definitions)
    # turned[k] (T,): team k defends the goal at x = length (it attacks towards -x): its maps are turned
    turned = np.stack([np.asarray(defends[t], float) > L / 2 for t in names])

    every = max(1, int(round(d["step_s"] * rate)))
    picked = np.arange(0, len(m.times), every)
    step = every / rate
    times = m.times[picked]
    players = m.players[:, picked]  # (P, S, 2)
    held = has[picked]
    seen = ~np.isnan(players[..., 0])  # (P, S)
    counts = np.stack([(seen & (team_of == k)[:, None]).sum(axis=0) for k in range(2)])  # (2, S)

    # what the cameras showed: on the cells of the plan, and on the cells of a map turned half a turn
    centres = _centres(L, W, cell)
    shape = _grid(L, W, cell)
    views = in_view(cameras or [], times, [centres, _turned(centres, True, L, W)], L, W)
    known_view = views is not None
    if not known_view:
        views = [np.ones((len(times), len(centres)), bool)] * 2

    out_teams = {}
    states = {"with_ball": lambda k: held == k, "without_ball": lambda k: held == 1 - k}
    # the control: every cell to the team of the nearest player seen, where both teams have enough players seen
    enough = (counts >= d["control_min_players"]).all(axis=0)
    owner = [np.full((len(times), len(centres)), -1, np.int8) for _ in range(2)]  # per orientation of the cells
    for a in range(0, len(times), CHUNK):
        part = slice(a, a + CHUNK)
        where = np.transpose(players[:, part], (1, 0, 2))  # (s, P, 2)
        usable = ~np.isnan(where[..., 0]) & (team_of >= 0)[None]
        for o, points in enumerate((centres, _turned(centres, True, L, W))):
            gap = ((points[None, :, None, :] - where[:, None, :, :]) ** 2).sum(axis=-1)  # (s, cells, P)
            gap = np.where(usable[:, None, :], gap, np.inf)
            nearest = np.argmin(gap, axis=2)
            owner[o][part] = np.where(enough[part, None], team_of[nearest], -1)

    keepers = np.array([k in m.keepers for k in range(len(m.ids))], bool)
    weights_of = np.full(len(times), step)
    for k, team in enumerate(names):
        mine = (team_of == k) & ~keepers
        flip = turned[k, picked]
        xy = _turned(players[mine], flip[None, :], L, W)  # (p, S, 2)
        heat = {}
        for state, when in [("all", np.ones(len(times), bool)), *[(s, f(k)) for s, f in states.items()]]:
            w = np.where(when, weights_of, 0.0)
            heat[state] = _share(_binned(xy.reshape(-1, 2), np.tile(w, len(xy)), L, W, cell)) if len(xy) else None

        # what was in view, on this team's map: the plan's cells where it attacks towards +x, the turned ones else.
        # With the ball and without it apart: a camera following play looks where the ball is
        shown = np.where(flip[:, None], views[1], views[0])  # (S, cells)
        view_maps = {}
        for state, when in [("all", np.ones(len(times), bool)), *[(s, f(k)) for s, f in states.items()]]:
            view_maps[state] = _rounded(shown[when].mean(axis=0).reshape(shape), 3) if when.any() else None
        owned = np.where(flip[:, None], owner[1], owner[0])
        control = {"seen_s": round(float(enough.sum() * step), 1)}
        thirds = np.minimum((centres[:, 0] // (L / 3)).astype(int), 2)  # own third, middle, other third
        valid = enough[:, None] & shown & (owned >= 0)
        for state, when in [("all", np.ones(len(times), bool)), *[(s, f(k)) for s, f in states.items()]]:
            here = valid & when[:, None]
            mine_ = here & (owned == k)
            total = here.sum()
            key = "share" if state == "all" else state
            control[key] = round(float(mine_.sum() / total), 3) if total else None
            if state == "all":
                control["thirds"] = [
                    round(float(mine_[:, thirds == j].sum() / here[:, thirds == j].sum()), 3)
                    if here[:, thirds == j].sum()
                    else None
                    for j in range(3)
                ]
            else:
                seen_s = here.sum(axis=0) * step
                with np.errstate(invalid="ignore", divide="ignore"):
                    grid = np.where(seen_s >= d["map_min_s"], mine_.sum(axis=0) * step / seen_s, np.nan)
                control[f"map_{state}"] = _rounded(grid.reshape(shape), 3)

        # where the ball was while this team had it, on 3 x 3 zones (lanes x thirds) of its map
        mine_ball = (has == k) & ~np.isnan(m.ball[:, 0])
        ball = _turned(m.ball[mine_ball], turned[k, mine_ball], L, W)
        lanes = np.clip((ball[:, 1] // (W / 3)).astype(int), 0, 2)
        cols = np.clip((ball[:, 0] // (L / 3)).astype(int), 0, 2)
        zones = np.zeros((3, 3))
        np.add.at(zones, (lanes, cols), 1 / rate)
        out_teams[team] = {
            "players_seen": round(float(counts[k].mean()), 1),
            "seen_share": round(float((counts[k] > 0).mean()), 3),
            "held_s": round(float((has == k).sum() / rate), 1),
            "heatmap": heat,
            "view": view_maps if known_view else None,
            "control": control,
            "possession_zones_s": [[round(float(v), 1) for v in row] for row in zones],
        }

    # each player on his team's map, for a scout: where he was with the ball and without it, his average place
    # there (where he was filmed: a camera following play shows him mostly near the ball), his moments with the ball
    moments = ball_moments(m, actions, event_definitions)
    out_players = {}
    for p, pid in enumerate(m.ids):
        k = int(team_of[p])
        if k < 0 or ev.unknown(pid):
            continue
        xy = _turned(players[p], turned[k, picked], L, W)  # (S, 2)
        there = ~np.isnan(xy[:, 0])
        edge = d["off_pitch_m"]

        def beyond(points):
            return (
                (points[:, 0] < -edge) | (points[:, 0] > L + edge) | (points[:, 1] < -edge) | (points[:, 1] > W + edge)
            )

        off = there & beyond(np.nan_to_num(xy))
        known = ~np.isnan(m.players[p, :, 0])  # the share off the pitch: on every position, not only those read
        off_share = float(beyond(m.players[p, known]).mean()) if known.any() else None
        heat, place, seen_s = {}, {}, {}
        for state, when in [("all", np.ones(len(times), bool)), *[(s, f(k)) for s, f in states.items()]]:
            use = when & there & ~off  # his maps and places: on the pitch only
            seen_s[state] = round(min(float(use.sum() * step), len(m.times) / rate), 1)  # read every step_s
            weights = np.full(int(use.sum()), step)
            heat[state] = _share(_binned(xy[use], weights, L, W, d["player_cell_m"])) if use.any() else None
            place[state] = [round(float(v), 1) for v in xy[use].mean(axis=0)] if use.any() else None
        out_players[pid] = {
            "team": names[k],
            "goalkeeper": p in m.keepers,
            "seen_s": seen_s,
            # share of the moments seen off the pitch: high, the track is not (only) a player of the match
            "off_pitch_share": None if off_share is None else round(off_share, 3),
            "heatmap": heat,
            "place": place,
            "ball": moments.get(pid, []),
        }

    periods = []
    for start, end in _periods(float(m.times[0]), float(m.times[-1]) + 1 / rate, d):
        span = (m.times >= start - 1e-9) & (m.times < end - 1e-9)
        periods.append(
            {
                "start_s": round(start, 1),
                "end_s": round(end, 1),
                "held_s": {team: round(float((has[span] == k).sum() / rate), 1) for k, team in enumerate(names)},
            }
        )
    whole = views[0].mean(axis=0).reshape(shape) if len(times) else np.zeros(shape)
    return {
        "definitions": dict(d),
        "oriented": "each team's maps and zones: attacking towards +x",
        "players_per_side": players_per_side,
        "seen": {
            "duration_s": round(len(m.times) / rate, 1),
            "pitch_share": round(float(views[0].mean()), 3) if known_view else None,
            "view": _rounded(whole, 3) if known_view else None,
            "ball_known_share": round(float(np.mean(~np.isnan(m.ball[:, 0]))), 3),
            "held_share": round(float(np.mean(has >= 0)), 3),
        },
        "periods": periods,
        "teams": out_teams,
        "players": out_players,
    }
