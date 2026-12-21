"""Step `events`: the actions of the match, from the ball and the players on the pitch (positions.csv written by
`fuse`). Who has the ball, passes (completed or not), shots (on target or not), goals and assists, interceptions,
saves. Rules on the trajectories (told in docs/football.md and docs/match-format.md): no image, fast, explainable,
testable.

    football events runs/<match> --match data/matches/<match>/match.yaml      -> runs/<match>/events.json

`stats` then puts the counts and the list of actions in match.json.

How it reads the match, 10 times a second:
- the nearest player to the ball, if close enough for long enough, has it (a touch), where a camera saw the ball
  there; touches of one player in a row make one possession;
- between two possessions the ball was released, then received: by a team-mate (completed pass), by an opponent
  (the pass failed, the opponent intercepted), or it went fast towards a goal (a shot: on target if its line
  crosses the goal line between the posts; with a camera at each end, if it goes in or the goalkeeper stops it);
- a released ball that reaches the goal mouth is a goal; a shot on target that the defending goalkeeper receives
  is a save. When the score is known (match.yaml, known.score), only that many goals are kept, the clearest ones;
- what the owner saw when he looked at the actions (match.yaml, known.corrections) comes last, and wins.
The ball is the weak point (found about 80 % of the time, placed to a metre or two when it is in the air): these
are first estimates, to check in the video (the web interface lists them with a jump to the moment). The owner
checked two matches action by action: the 23 Nov match on the side near its camera, the 30 Nov match (a camera at
each end) all over. What he found wrong is behind most of the rules on touches, shots, saves, scorers, assists
and kick-offs below (decided on the matches of 23 and 30 Nov 2026).
"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 10.0  # instants per second, as in positions.csv
DEFINITIONS = {
    "possession_m": 1.2,  # the nearest player this close to the ball has it (1 m was planned: fused positions
    # are about 1 m off, as measured on the test clips)
    "touch_min_s": 0.2,  # ...for at least this long
    "pass_min_m": 2.0,  # a pass: the ball goes at least this far from a player to another
    "pass_max_s": 4.0,  # ...in at most this long (longer: the ball was out of sight, no action)
    "shot_min_kmh": 40.0,  # a shot: the ball leaves the player at least this fast towards a goal...
    "shot_max_m": 20.0,  # ...from at most this far from that goal line
    "shot_wide_m": 2.0,  # ...its line crossing the goal line at most this far outside a post
    "shot_close_m": 8.0,  # ...or, from this close to the goal line, at shot_close_kmh at least with its line
    "shot_close_kmh": 20.0,  # between the posts (a finish from close range is not hit hard)
    "shot_end_m": 7.0,  # ...and it gets this close to that goal line (a fast ball forward that stops in midfield
    # is a pass somebody cut)
    "goal_margin_m": 0.2,  # on target: crossing between the posts, with this margin (0.5 until the 23 Nov match:
    # two shots that came back off the boards beside a post were "on target, saved")
    "goal_mouth_m": 0.8,  # a goal: the released ball gets this close to the goal line, between the posts
    "assist_max_s": 10.0,  # an assist: the scorer got the ball from a team-mate's pass at most this long before
    "save_reach_m": 2.5,  # a save: a shot on target turned back in front of the goal, the goalkeeper the
    # nearest player within this (a dive, and his position near the goal is ~1 m off)
    "save_zone_m": 5.0,  # ...at most this far from the goal line, at most 2 m outside a post
    "save_off_line_m": 1.2,  # with a camera at each end, a shot is on target when it goes in or the goalkeeper
    # stops it: he turns it away this far in front of his line at least (the boards, a
    "save_wide_m": 1.0,  # post, the net beside the goal send it back from the line itself), the line from the
    # kick to there meeting the goal line at most this far outside a post, the nearest
    "save_far_m": 3.0,  # player to it and at most this far (save_reach_m is too short for a goalkeeper half
    # out of the picture of the camera next to his goal: his feet are not seen)...
    "save_hold_s": 0.5,  # ...or he then has the ball for this long (caught)
    "side_kickoff_weight": 10.0,  # which goal a team defends: where its outfield players stand, the instants with
    # the ball on the centre spot (kick-offs) counting this many times more
    # without a score shown on the video nor goal times in the match file, a ball entering a goal mouth is a goal
    # when 3 of these 4 follow (measured on 80 entries of a 53-minute match, 16 of them goals: 9 found, 9 wrong;
    # the old rule "followed by a kick-off" found 6 for 9 wrong):
    "goal_stay_s": 2.5,  # the ball stays this long near that goal line in the next 10 s (in the net)
    "goal_slow": 0.9,  # the players run slower than this share of their usual pace 3 to 20 s after
    "goal_lineup": 0.92,  # within 50 s, for 2 s, this share of the players stand in their own half (kick-off)
    "goal_pause": 0.6,  # within 40 s, for 5 s, the players run slower than this share of their usual pace
    # play stopped and started again (a free kick after a foul, a kick-off after a goal): the ball lies still
    "still_s": 1.0,  # the ball lying still: for this long...
    "still_m": 0.8,  # ...within this distance
    "kickoff_m": 4.5,  # a kick-off: the ball lying still this close to the centre spot...
    "kickoff_seen": 6,  # ...and every player seen (this many at least) in their own half; one may be out of it
    # when 8 or more are seen (a piece of track given to the wrong team)
    "kickoff_after_s": 60.0,  # the goal it follows was scored at most this long before
    "dead_pace": 0.7,  # before a ball lying still, play was already stopped as far back as the players moved
    "dead_back_s": 20.0,  # slower than this share of their usual pace (this long at most): nothing counts then
    "pass_by_s": 0.5,  # an opponent near the ball for less than this, the ball keeping its way: it went past
    # him, he did not touch it
    "steal_s": 0.5,  # the ball taken from an opponent's feet (no pass in between): an interception when he
    # had it this long and the one who took it keeps it this long
    "ball_high_m": 2.2,  # a ball this high above the ground is nobody's: it flies over their heads
    "kickoff_wait_s": 3.0,  # a kick-off is taken at least this long after its goal (the ball is fetched from the net)
    "goal_area_m": 3.0,  # the ball "at a goal": this close to its goal line or behind it, at most
    "goal_area_side_m": 3.0,  # goal_area_side_m outside a post
    "goal_sure": 2.0,  # with a known score and more ball entries than goals missing, a missing goal is put on
    # an entry only with this many signs of a goal after it (goal_likeness), or the ball
    # found in the net: else it stays not found
    # the ball in a net, with a camera at each end (see `netted`)
    "net_m": 0.5,  # "on the goal line": seen this close to it, or behind it, between the posts
    "net_rest_s": 1.2,  # "in the net": lying there this long without moving (net_still_m: a goalkeeper who
    "net_still_m": 0.3,  # controls a back-pass on his line keeps it moving)...
    "net_gone_s": 4.0,  # ...or out of sight this long after it was last seen in front of that goal, and next
    "net_back_m": 1.0,  # seen this close to its line, between the posts: taken out of the net
    "net_blip_s": 2.0,  # (something taken for the ball far from that goal for less than this, meanwhile, is
    # not the ball: the ball of the pitch next door seen through the fence)
    "kickoff_quick_s": 0.6,  # with a camera at each end, a kick-off taken at once: the ball stopped this long, this
    "kickoff_quick_m": 2.0,  # close to the centre spot, by the team that had the ball seen in its goal
}


@dataclass
class Possession:
    player: int  # index in Match.ids
    start: int  # first instant (index)
    end: int  # last instant (index, included)
    touches: int = 1


@dataclass
class Match:
    """Everything on one time grid: ball (T, 2), players (P, T, 2), NaN where unknown."""

    times: np.ndarray
    ball: np.ndarray
    players: np.ndarray
    ids: list[str]
    teams: list[str | None]
    names: list[str | None]
    keepers: set[int]  # players marked goalkeeper by fuse (fixed goalkeepers)
    length_m: float
    width_m: float
    goal_width_m: float
    ball_seen: np.ndarray | None = None  # (T,) True where a camera saw the ball (False: worked out by `fuse` from
    #                                       the instants around: a straight line, the player who kept it); None: all
    ball_z: np.ndarray | None = None  # (T,) how high the ball is, in metres (NaN or None: not told)
    ball_sure: np.ndarray | None = None  # (T,) True where several cameras placed the ball together: its height is
    #                                       then known to a few tens of centimetres (one camera alone tells it from
    #                                       the width of the ball in pixels, to a metre or two)

    def seen(self, i) -> np.ndarray:
        """The ball seen by a camera at these instants (known, and not worked out)."""
        known = ~np.isnan(self.ball[i, 0])
        return known if self.ball_seen is None else known & self.ball_seen[i]


def load(run_dir: Path, length_m: float, width_m: float, goal_width_m: float | None = None) -> Match:
    from .fuse import BALL, read_positions

    found = read_positions(run_dir / "positions.csv", ball=True)
    ball_entry = found.pop(BALL, {"rows": np.zeros((0, 3)), "seen": np.zeros(0, bool)})
    if (run_dir / "unknown.csv").exists():  # somebody of a team, nobody knows who (fuse.unknown_paths)
        found.update(read_positions(run_dir / "unknown.csv"))
    ball = ball_entry["rows"]
    every = [p["rows"][:, 0] for p in found.values() if len(p["rows"])] + ([ball[:, 0]] if len(ball) else [])
    if not every:
        raise ValueError("positions.csv is empty: run `football fuse` first")
    start = min(float(t.min()) for t in every)
    end = max(float(t.max()) for t in every)
    times = np.round(start + np.arange(int(round((end - start) * RATE)) + 1) / RATE, 2)

    def grid(rows):
        out = np.full((len(times), 2), np.nan)
        if len(rows):
            k = np.round((rows[:, 0] - start) * RATE).astype(int)
            ok = (k >= 0) & (k < len(times))
            out[k[ok]] = rows[ok, 1:3]
        return out

    ids = sorted(found, key=lambda pid: (found[pid]["team"] or "~", pid))
    roles = {}
    if (run_dir / "players.json").exists():
        roles = {
            p["id"]: p.get("role")
            for p in json.loads((run_dir / "players.json").read_text(encoding="utf-8")).get("players", [])
        }
    ball_seen = np.zeros(len(times), bool)
    ball_z = np.full(len(times), np.nan)
    ball_sure = np.zeros(len(times), bool)
    if len(ball):
        k = np.round((ball[:, 0] - start) * RATE).astype(int)
        ok = (k >= 0) & (k < len(times))
        ball_seen[k[ok]] = ball_entry.get("seen", np.ones(len(ball), bool))[ok]
        ball_z[k[ok]] = ball_entry.get("z", np.full(len(ball), np.nan))[ok]
        ball_sure[k[ok]] = ball_entry.get("several", np.zeros(len(ball), bool))[ok]
    return Match(
        times,
        grid(ball),
        np.stack([grid(found[pid]["rows"]) for pid in ids]) if ids else np.zeros((0, len(times), 2)),
        ids,
        [found[pid]["team"] for pid in ids],
        [found[pid]["name"] for pid in ids],
        {k for k, pid in enumerate(ids) if roles.get(pid) == "goalkeeper"},
        length_m,
        width_m,
        goal_width_m or 3.0,
        ball_seen,
        ball_z,
        ball_sure,
    )


# ---- who has the ball --------------------------------------------------------------------------------------------


def sighted(m: Match) -> np.ndarray:
    """(T,) True where a camera saw the ball, and saw it at another instant within 0.5 s: a sighting all alone is
    often something else (a white shoe, a bald head: 30 Nov match), and nobody is said to touch the ball there."""
    seen = m.seen(slice(None)).astype(int)
    return (seen > 0) & (np.convolve(seen, np.ones(11, int), "same") >= 2)


def owners(m: Match, d: dict = DEFINITIONS) -> np.ndarray:
    """Index of the player who has the ball at each instant, -1 when nobody (or the ball unknown)."""
    if not len(m.ids):
        return np.full(len(m.times), -1)
    gap = np.linalg.norm(m.players - m.ball[None], axis=2)
    gap = np.where(np.isnan(gap), np.inf, gap)
    if m.ball_z is not None:
        with np.errstate(invalid="ignore"):
            gap[:, m.ball_z >= d["ball_high_m"]] = np.inf  # over their heads
    nearest = np.argmin(gap, axis=0)
    close = gap[nearest, np.arange(len(m.times))] <= d["possession_m"]
    return np.where(close, nearest, -1)


def possessions(m: Match, d: dict = DEFINITIONS, kicks=()) -> list[Possession]:
    """Touches (the same player has the ball for touch_min_s or more), then touches of one player in a row joined.
    The ball must have been seen by a camera (`sighted`) at one of those instants at least, or in the 0.3 s before
    (seen getting to him, then hidden at his feet): where `fuse` only worked out the way of a ball out of sight,
    nobody is known to have touched it (30 Nov match: a goal given to the player the worked-out line went past,
    two seconds after the real shot).
    `kicks` = [(player, instant)] known otherwise: the kick that scored a goal, by a player the ball was never
    seen that close to (a first-time finish). Each one is a touch."""
    who = owners(m, d)
    least = max(1, int(round(d["touch_min_s"] * RATE)))
    touches = []
    edges = np.flatnonzero(np.diff(who)) + 1
    there = sighted(m)
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(who)]):
        if who[a] < 0 or b - a < least or not there[max(0, int(a) - 3) : int(b)].any():
            continue
        since = touches[-1].end if touches and touches[-1].player != who[a] else None
        if b - a < d["pass_by_s"] * RATE and went_past(m, int(a), int(b - 1), since=since):
            continue
        touches.append(Possession(int(who[a]), int(a), int(b - 1)))
    for k, i in kicks:
        if any(t.player == k and t.start - 3 <= i <= t.end + 3 for t in touches):
            continue
        for t in touches:  # somebody else "had" the ball at that instant: he had it before, or after
            if t.start <= i <= t.end:
                if i - t.start >= t.end - i:
                    t.end = i - 1
                else:
                    t.start = i + 1
        touches = [t for t in touches if t.end >= t.start] + [Possession(int(k), int(i), int(i))]
        touches.sort(key=lambda t: (t.start, t.end))
    out = []
    for t in touches:
        if out and out[-1].player == t.player:
            out[-1].end, out[-1].touches = t.end, out[-1].touches + 1
        else:
            out.append(t)
    return out


def went_past(m: Match, a: int, b: int, look_s: float = 0.4, since: int | None = None) -> bool:
    """The ball, near a player from instant a to b, kept its way: as fast (two thirds at least) and in the same
    direction (within 25 degrees) after as before, at 3 m/s or more. He did not touch it.
    `since` = the instant somebody else last kicked it: its way in is taken from there on (before, it was going
    somewhere else), and when that leaves one or two sightings only, each up to a metre off, the direction is
    known to 45 degrees (30 Nov match: a hard back-pass went past an opponent a tenth of a second after it was
    hit, and became his shot at goal)."""
    w = int(look_s * RATE)
    after = _known(m, b, b + w + 1)
    if len(after) < 2 or after[-1] == after[0]:
        return False
    v_out = (m.ball[after[-1]] - m.ball[after[0]]) / ((after[-1] - after[0]) / RATE)
    then = float(np.linalg.norm(v_out))
    for first, straight in [(a - w, 0.9)] + ([(int(since), 0.7)] if since is not None and since > a - w else []):
        before = _known(m, first, a + 1)
        if len(before) < 2 or before[-1] == before[0]:
            continue
        v_in = (m.ball[before[-1]] - m.ball[before[0]]) / ((before[-1] - before[0]) / RATE)
        fast = float(np.linalg.norm(v_in))
        if fast >= 3.0 and then >= fast * 2 / 3 and float(np.dot(v_in, v_out)) >= straight * fast * then:
            return True
    return False


def goal_zone(d: dict | None = None) -> tuple[float, float]:
    """The goalkeeper's place: depth from a goal line, width around the goal (m). That of the game played when the
    definitions give one (a bigger pitch: formats.py), else the five-a-side one (stats goal_zone_m)."""
    from .stats import DEFINITIONS as STATS

    depth_m, wide_m = (d or {}).get("goal_zone_m") or STATS["goal_zone_m"]
    return depth_m, wide_m


def in_goal_zone(players: np.ndarray, length_m: float, width_m: float, d: dict | None = None) -> np.ndarray:
    """(P, T) True where a player stands in a goal zone (`goal_zone`: the goalkeeper's place)."""
    depth_m, wide_m = goal_zone(d)
    x, y = players[..., 0], players[..., 1]
    with np.errstate(invalid="ignore"):
        return ((x <= depth_m) | (x >= length_m - depth_m)) & (np.abs(y - width_m / 2) <= wide_m / 2)


def team_sides(
    players: np.ndarray, teams: list, ball: np.ndarray | None, length_m: float, width_m: float, d: dict = DEFINITIONS
) -> dict[str, np.ndarray]:
    """For each team and each instant, the x of the goal line it defends (0 or length_m). players (P, T, 2), NaN when
    unseen. The team whose outfield players stand nearer x = 0 defends that goal: the time spent in a goal zone is
    left out (a goalkeeper often wears no bib and lands in the wrong team), and the instants with the ball on the
    centre spot count ten times more (kick-offs: everyone in their own half). One change of ends at most (half
    time), taken only when both parts clearly say so."""
    names = sorted({t for t in teams if t})
    T = players.shape[1] if players.ndim == 3 else 0
    if len(names) != 2 or not T:
        return {t: np.zeros(T) for t in names}
    outfield = np.where(in_goal_zone(players, length_m, width_m, d)[..., None], np.nan, players)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # instants where nobody of a team is seen
        mean_x = [np.nanmean(outfield[[k for k, t in enumerate(teams) if t == team], :, 0], axis=0) for team in names]
    diff = mean_x[0] - mean_x[1]  # < 0: the first team stands nearer x = 0
    weight = np.ones(T)
    if ball is not None:
        with np.errstate(invalid="ignore"):
            centre = np.hypot(ball[:, 0] - length_m / 2, ball[:, 1] - width_m / 2) <= 3.0
        weight += (d["side_kickoff_weight"] - 1.0) * centre
    weight = np.where(np.isnan(diff), 0.0, weight)
    votes = np.where(np.isnan(diff), 0.0, np.clip(diff, -5, 5)) * weight
    first_low = np.full(T, votes.sum() <= 0)
    total, held = np.cumsum(votes), np.cumsum(weight)
    best, best_k = 1.3 * abs(total[-1]), None
    for k in range(int(0.15 * T), int(0.85 * T), max(1, int(10 * RATE))):
        before = total[k] / max(held[k], 1e-9)
        after = (total[-1] - total[k]) / max(held[-1] - held[k], 1e-9)
        gain = abs(total[k]) + abs(total[-1] - total[k])
        if before * after < 0 and min(abs(before), abs(after)) >= 1.0 and gain > best:
            best, best_k = gain, k
    if best_k is not None:
        first_low[: best_k + 1], first_low[best_k + 1 :] = total[best_k] <= 0, total[best_k] > 0
    return {names[0]: np.where(first_low, 0.0, length_m), names[1]: np.where(first_low, length_m, 0.0)}


def defended_goal(m: Match, d: dict = DEFINITIONS) -> dict[str, np.ndarray]:
    """For each team and each instant, the x of the goal line it defends (0 or length): see team_sides."""
    return team_sides(m.players, m.teams, m.ball, m.length_m, m.width_m, d)


def keeper_at(m: Match, team: str, goal_x: float, i: int, d: dict = DEFINITIONS) -> int | None:
    """The goalkeeper of `team` at instant i: its fixed goalkeeper, else its player nearest to its goal if within
    the goal zone depth (rotating goalkeepers)."""
    depth_m, wide_m = goal_zone(d)
    mine = [k for k, t in enumerate(m.teams) if t == team]
    fixed = [k for k in mine if k in m.keepers]
    if fixed:
        return fixed[0]
    best, best_gap = None, depth_m
    for k in mine:
        x, y = m.players[k, i]
        if not np.isnan(x) and abs(x - goal_x) <= best_gap and abs(y - m.width_m / 2) <= wide_m / 2:
            best, best_gap = k, abs(x - goal_x)
    return best


# ---- the ball once released ----------------------------------------------------------------------------------------


def _known(m: Match, a: int, b: int) -> np.ndarray:
    """Indices with a known ball in [a, b)."""
    a, b = max(0, a), min(len(m.times), b)
    return a + np.flatnonzero(~np.isnan(m.ball[a:b, 0]))


def depth(m: Match, x, goal_x: float):
    """Distance to that goal line, on the pitch side (negative = behind the line)."""
    return x - goal_x if goal_x == 0 else goal_x - x


def flight(m: Match, release: int, look_s: float = 0.5) -> tuple[np.ndarray, np.ndarray] | None:
    """Where the ball starts and its velocity (m/s) just after it is released: over the next sightings (0.2 s at
    least, look_s at most), the stretch over which it goes fastest. Over the whole half second, a shot stopped by
    the goalkeeper after 0.3 s had come back by then: half its speed, and no shot."""
    seen = _known(m, release, release + int(look_s * RATE) + 1)
    if len(seen) < 2 or seen[-1] - seen[0] < 2:
        return None
    a = seen[0]
    speeds = [(m.ball[b] - m.ball[a]) / ((b - a) / RATE) for b in seen if b - a >= 2]
    return m.ball[a], max(speeds, key=lambda v: float(np.linalg.norm(v)))


def towards_goal(m: Match, start: np.ndarray, velocity: np.ndarray, goal_x: float) -> float | None:
    """Where the ball's line crosses that goal line (y), None if it does not go that way."""
    vx = velocity[0]
    if abs(vx) < 1e-6 or (goal_x - start[0]) * vx <= 0:
        return None
    return float(start[1] + velocity[1] * (goal_x - start[0]) / vx)


def aim(m: Match, release: int, until: int, goal_x: float) -> float | None:
    """Where a ball going to the goal line goal_x meets it (y): the straight line through where it is seen from
    `release`, for as long as it gets nearer to that line (3 sightings over 2 m at least); None with less. The
    first half second alone (`flight`) is two sightings, each up to a metre off: not enough to tell which side of
    a post the ball goes."""
    seen = _known(m, release, min(until, release + int(2 * RATE)) + 1)
    way = []
    for i in seen:
        if way and depth(m, m.ball[i, 0], goal_x) > depth(m, m.ball[way[-1], 0], goal_x) - 0.05:
            if len(way) >= 3:
                break
            way = []  # not on its way yet (the player still has it)
        way.append(int(i))
    if len(way) < 3 or abs(m.ball[way[-1], 0] - m.ball[way[0], 0]) < 2.0:
        return None
    slope, start = np.polyfit(m.ball[way, 0], m.ball[way, 1], 1)
    return float(slope * goal_x + start)


def over_the_bar(m: Match, release: int, until: int, goal_x: float, d: dict = DEFINITIONS) -> bool:
    """A shot that gets to the goal higher than the bar: the ball seen ball_high_m up or more within 2 m of the
    goal line (or behind it), where several cameras placed it together. One camera alone does not know the height
    of a ball well enough to say so."""
    if m.ball_z is None or m.ball_sure is None:
        return False
    for i in _known(m, release, min(until, release + int(3 * RATE)) + 1):
        if m.ball_sure[i] and depth(m, m.ball[i, 0], goal_x) <= 2.0 and m.ball_z[i] >= d["ball_high_m"]:
            return True
    return False


def shot_after(m: Match, release: int, until: int, goal_x: float, d: dict = DEFINITIONS):
    """Is the ball released at `release` a shot at the goal line goal_x? Either seen leaving fast towards it (or
    less fast from close range, its line between the posts), or, when too fast to be seen (a blurred ball is not
    detected), seen next close to that goal line having gone at least 4 m nearer to it in 1.5 s at most, seen at
    most twice on the way (seen all along, its speed is known: it was not fast). Returns (on target, [x, y] where
    it reaches the line) or None. Between the posts but over the bar (`over_the_bar`) is off target."""
    centre, wide = m.width_m / 2, m.goal_width_m / 2
    under = not over_the_bar(m, release, until, goal_x, d)
    seen = _known(m, release, min(until, release + int(3 * RATE)) + 1)
    if not len(seen) or depth(m, m.ball[seen[0], 0], goal_x) > d["shot_max_m"]:
        return None
    if min(depth(m, m.ball[i, 0], goal_x) for i in seen) > d["shot_end_m"]:
        return None  # it never got near that goal
    moving = flight(m, release)
    if moving is not None:
        start, velocity = moving
        y = towards_goal(m, start, velocity, goal_x)
        speed = float(np.linalg.norm(velocity)) * 3.6
        near = depth(m, start[0], goal_x) <= d["shot_close_m"] and speed >= d["shot_close_kmh"]
        if y is not None and (
            speed >= d["shot_min_kmh"]
            and abs(y - centre) <= wide + d["shot_wide_m"]
            or near
            and abs(y - centre) <= wide + d["goal_margin_m"]
        ):
            line = aim(m, release, until, goal_x)
            if line is not None and abs(line - centre) <= wide + 2 * d["shot_wide_m"]:
                y = line
            return bool(under and abs(y - centre) <= wide + d["goal_margin_m"]), [round(float(goal_x), 2), round(y, 2)]
    first = depth(m, m.ball[seen[0], 0], goal_x)
    for i in seen[1:4]:
        if i - seen[0] > 1.5 * RATE:
            break
        x, y = m.ball[i]
        if (
            depth(m, x, goal_x) <= 2.5
            and first - depth(m, x, goal_x) >= 4.0
            and abs(y - centre) <= wide + d["shot_wide_m"]
        ):
            return bool(under and abs(y - centre) <= wide + d["goal_margin_m"]), [
                round(float(goal_x), 2),
                round(float(y), 2),
            ]
    return None


def turned_back(m: Match, release: int, until: int, goal_x: float, d: dict = DEFINITIONS) -> int | None:
    """The instant a shot at the goal line goal_x is stopped or turned away in front of the goal (the ball, going
    at least 3 m/s, changes direction by more than 60° or loses two thirds of its speed), or None."""
    seen = _known(m, release, until + 1)
    centre, wide = m.width_m / 2, m.goal_width_m / 2
    for a, b, c in zip(seen[:-2], seen[1:-1], seen[2:]):
        v_in = (m.ball[b] - m.ball[a]) / ((b - a) / RATE)
        v_out = (m.ball[c] - m.ball[b]) / ((c - b) / RATE)
        fast = np.linalg.norm(v_in)
        if fast < 3.0:
            continue
        turn = float(np.dot(v_in, v_out)) / (fast * max(np.linalg.norm(v_out), 1e-6))
        if turn < 0.5 or np.linalg.norm(v_out) < fast / 3:
            x, y = m.ball[b]
            if depth(m, x, goal_x) <= d["save_zone_m"] and abs(y - centre) <= wide + 2.0:
                return int(b)
    return None


def turns(m: Match, release: int, until: int) -> list[int]:
    """The instants a ball released at `release` changes its way (by more than 60 degrees, or losing two thirds of
    its speed, at 3 m/s or more), from what the cameras saw of it, half a second apart at most. Many are only two
    sightings half a metre off: they tell something where a player stands at the ball."""
    seen = _known(m, release, min(until, release + int(3 * RATE)) + 1)
    seen = seen[m.seen(seen) | (seen == release)]
    out = []
    for a, b, c in zip(seen[:-2], seen[1:-1], seen[2:]):
        if b - a > 0.5 * RATE or c - b > 0.5 * RATE:
            continue
        v_in = (m.ball[b] - m.ball[a]) / ((b - a) / RATE)
        v_out = (m.ball[c] - m.ball[b]) / ((c - b) / RATE)
        fast = float(np.linalg.norm(v_in))
        if fast >= 3.0 and (
            float(np.dot(v_in, v_out)) < 0.5 * fast * float(np.linalg.norm(v_out))
            or float(np.linalg.norm(v_out)) < fast / 3
        ):
            out.append(int(b))
    return out


def sent_back(m: Match, release: int, until: int, goal_x: float) -> int | None:
    """Where a ball released at `release` got nearest to the goal line goal_x before it came back: the instant,
    from what the cameras saw of it (half a second apart at most on its way in: found again two seconds later, it
    tells nothing), or None when it is not seen coming back (half a metre further from the line within the next
    second). One point per shot: the direction of a ball changes at every sighting, each one half a metre off."""
    seen = _known(m, release, min(until, release + int(3 * RATE)) + 1)
    seen = seen[m.seen(seen) | (seen == release)]
    best = None
    for a, b in zip(seen[:-1], seen[1:]):
        if b - a > 0.5 * RATE:
            break
        if best is None or depth(m, m.ball[b, 0], goal_x) < depth(m, m.ball[best, 0], goal_x):
            best = int(b)
    if best is None:
        return None
    back = [
        i
        for i in seen
        if best < i <= best + RATE and depth(m, m.ball[i, 0], goal_x) >= depth(m, m.ball[best, 0], goal_x) + 0.5
    ]
    return best if back else None


def saved_by(
    m: Match, at_i: int, defending: str, goal_x: float, d: dict = DEFINITIONS, reach: float | None = None
) -> int | None:
    """The goalkeeper of `defending` if he is the player of his team nearest to the ball, within `reach`
    (save_reach_m), around that instant (the dive: a few tenths of a second before or after). The other team does
    not count: from close range, the shooter is still nearer to the ball than the goalkeeper who stops it."""
    keeper = keeper_at(m, defending, goal_x, at_i, d)
    if keeper is None:
        return None
    others = np.array([t != defending for t in m.teams])
    for i in range(max(0, at_i - 2), min(len(m.times), at_i + 3)):
        gap = np.linalg.norm(m.players[:, i] - m.ball[at_i], axis=1)
        gap = np.where(np.isnan(gap) | others, np.inf, gap)
        k = int(np.argmin(gap))
        if k == keeper and gap[k] <= (d["save_reach_m"] if reach is None else reach):
            return keeper
    return None


def aimed(m: Match, release: int, stopped: int, goal_x: float, d: dict = DEFINITIONS) -> bool:
    """Was a ball hit at `release` and stopped at `stopped` going into the goal? The straight line from one to the
    other meets the goal line save_wide_m outside a post at most. Where it is stopped is seen better than its
    first tenths of a second in the air."""
    start, end = m.ball[release], m.ball[stopped]
    if np.isnan(start[0]) or abs(end[0] - start[0]) < 0.5:
        y = end[1]
    else:
        y = start[1] + (end[1] - start[1]) * (goal_x - start[0]) / (end[0] - start[0])
    return bool(abs(y - m.width_m / 2) <= m.goal_width_m / 2 + d["save_wide_m"])


# ---- goals: the ball in a goal mouth, then a kick-off ------------------------------------------------------------


def goal_entries(m: Match, d: dict = DEFINITIONS) -> list[tuple[int, float]]:
    """(instant, goal x) each time the ball gets into a goal mouth (within goal_mouth_m of the line or beyond,
    between the posts) coming from outside it (outside at the sighting before, at most 4 s before, and at least
    1.5 m out in the 1.5 s before that), or is lost for a second while heading in close to the line (the net hides
    it). A ball that starts in the goal mouth (the goalkeeper's clearance) never gets into it; nor one that was
    behind that goal line in the 5 s before (taken out of the net and kicked about: the goal is already scored)."""
    half = m.goal_width_m / 2 + 0.3
    seen = np.flatnonzero(m.seen(slice(None)))  # not where `fuse` worked the ball out: a goalkeeper walking back
    out = []  # into his goal with the ball in his hands scores nothing

    def inside(i, goal_x):
        return depth(m, m.ball[i, 0], goal_x) <= d["goal_mouth_m"] and abs(m.ball[i, 1] - m.width_m / 2) <= half

    for n, (a, b) in enumerate(zip(seen[:-1], seen[1:])):
        if b - a > 4 * RATE:
            continue
        for goal_x in (0.0, m.length_m):
            recent = seen[max(0, np.searchsorted(seen, a - 1.5 * RATE)) : n + 1]
            came = max(depth(m, m.ball[i, 0], goal_x) for i in recent) >= d["goal_mouth_m"] + 0.7
            earlier = seen[max(0, np.searchsorted(seen, b - 5 * RATE)) : n + 1]
            netted = any(
                depth(m, m.ball[i, 0], goal_x) < -0.5 and abs(m.ball[i, 1] - m.width_m / 2) <= half + 0.7
                for i in earlier
            )
            over = m.ball_z is not None and bool(m.ball_z[b] >= d["ball_high_m"])  # over the bar
            if inside(b, goal_x) and not inside(a, goal_x) and came and not netted and not over:
                out.append((int(b), goal_x))
            elif b - a >= RATE and depth(m, m.ball[a, 0], goal_x) <= 2.5 and abs(m.ball[a, 1] - m.width_m / 2) <= half:
                before = seen[max(0, np.searchsorted(seen, a) - 3)]
                v = (m.ball[a] - m.ball[before]) / max((a - before) / RATE, 0.1)
                if (goal_x - m.ball[a, 0]) * v[0] > 0 and np.linalg.norm(v) >= 4.0:
                    out.append((int(a), goal_x))
    return out


def net_rests(m: Match, d: dict = DEFINITIONS) -> list[tuple[int, float]]:
    """(instant, goal x) each time the ball is found lying in a net: seen behind a goal line, between the posts
    (1 m of margin), 5 instants or more within 1.5 s; the first of them. Two less than 20 s apart are one."""
    out = []
    seen = m.seen(slice(None))
    half = m.goal_width_m / 2 + 1.0
    for goal_x in (0.0, m.length_m):
        with np.errstate(invalid="ignore"):
            deep = seen & (depth(m, m.ball[:, 0], goal_x) < -0.5) & (np.abs(m.ball[:, 1] - m.width_m / 2) <= half)
        window = int(1.5 * RATE)
        last = -(10**9)
        for i in np.flatnonzero(deep):
            if i - last > 20 * RATE and deep[i : i + window].sum() >= 5:
                out.append((int(i), goal_x))
                last = i
    return sorted(out)


def cameras_agree(m: Match) -> bool:
    """Several cameras placed the ball together at some time: each goal then has a camera that sees it from close.
    One camera cannot tell a ball lying in the far goal, 30 m away, from one lying in front of it."""
    return m.ball_sure is not None and bool(m.ball_sure.any())


def on_goal_line(m: Match, goal_x: float, a: int, b: int, d: dict = DEFINITIONS) -> bool:
    """The ball seen on that goal line or behind it (net_m), between the posts, at some instant of [a, b)."""
    half = m.goal_width_m / 2 + 0.3
    return any(
        depth(m, m.ball[i, 0], goal_x) <= d["net_m"] and abs(m.ball[i, 1] - m.width_m / 2) <= half
        for i in a + np.flatnonzero(m.seen(slice(a, b)))
    )


def netted(m: Match, d: dict = DEFINITIONS) -> list[tuple[int, float, int]]:
    """(instant, goal x, instant the ball is seen out of that goal again) each time the ball is in a net, for a
    match filmed by several cameras (`cameras_agree`). Two signs, seen on the 30 Nov match where a goal was not
    always followed by a kick-off from the centre spot:
    - the ball lies in the goal mouth, on the line or behind it, for net_rest_s without moving. A goalkeeper who
      takes a back-pass on his line keeps the ball moving at his feet;
    - the ball goes out of sight in front of that goal for net_gone_s or more (with a camera at each end it is
      otherwise known nearly all the time) and is next seen on that goal line, between the posts: someone took it
      out of the net.
    The instant is the last one the ball was seen before it was in (the shot on its way), or the first one it lay
    there. Two less than 20 s apart at one goal are one."""
    if not cameras_agree(m):
        return []
    seen = np.flatnonzero(m.seen(slice(None)))
    out = []
    for goal_x in (0.0, m.length_m):
        centre, half = m.width_m / 2, m.goal_width_m / 2
        deep = depth(m, m.ball[seen, 0], goal_x)
        side = np.abs(m.ball[seen, 1] - centre)
        found = []
        # lying in the goal mouth
        inside = (deep <= d["net_m"]) & (side <= half + 0.3)
        k = 0
        while k < len(seen):
            if not inside[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(seen) and inside[j + 1] and seen[j + 1] - seen[j] <= 3:
                j += 1
            run = seen[k : j + 1]
            first = k
            while first <= j:  # a stretch of the run where the ball does not move
                last = first
                while last + 1 <= j and np.ptp(m.ball[seen[first : last + 2]], axis=0).max() <= d["net_still_m"]:
                    last += 1
                if (seen[last] - seen[first]) / RATE >= d["net_rest_s"]:
                    found.append((int(seen[first]), int(seen[j])))
                    break
                first = last + 1
            k = j + 1
            del run
        # out of sight in front of the goal, then seen on its line. What is seen far from that goal meanwhile, for
        # less than net_blip_s in all, is not the ball (30 Nov match: the keeper lay beaten for 7 s, and the
        # camera at the other end saw "a ball" 14 m from there for a second)
        front = (deep <= 2.5) & (side <= half + 1.0)  # in front of the goal mouth
        close = np.flatnonzero(deep <= near_goal(d, "goal_away_m"))
        for n, after in zip(close[:-1], close[1:]):
            a, b = seen[n], seen[after]
            if (
                (b - a) / RATE >= d["net_gone_s"]
                and after - n - 1 < d["net_blip_s"] * RATE
                and deep[after] <= d["net_back_m"]
                and side[after] <= half + 0.5
            ):
                # nor is what was seen just before, away from the goal mouth, for less than net_blip_s between
                # two such absences: the ball was already in when it first went out of sight (30 Nov match: a
                # head held in two hands taken for the ball, 6 s after the shot; the goal was dated from there
                # and the goalkeeper who picked the ball out of his net had "saved" the shot)
                while True:
                    g = int(n)
                    while g > 0 and seen[g] - seen[g - 1] < d["net_gone_s"] * RATE:
                        g -= 1
                    if (
                        g == 0
                        or seen[n] - seen[g] >= d["net_blip_s"] * RATE
                        or deep[g - 1] > near_goal(d, "goal_away_m")
                        or front[g : n + 1].any()
                    ):
                        break
                    n = g - 1
                a = seen[n]
                # it went in when it was last seen in front of the goal mouth, in the 5 s before it was lost (a
                # sighting after that, further out, is a shoe the detector liked for an instant)
                recent = [k for k in range(max(0, n - int(5 * RATE)), n + 1) if a - seen[k] <= 5 * RATE and front[k]]
                found.append((int(seen[recent[-1]]) if recent else int(a), int(b)))
        last = -(10**9)
        for i, back in sorted(found):
            if i - last > 20 * RATE:
                out.append((i, goal_x, back))
            last = max(last, i)
    return sorted(out)


def stills(m: Match, d: dict = DEFINITIONS) -> list[tuple[int, int]]:
    """The periods (first and last instant) the ball lies still: put down for a free kick or a kick-off, held by
    a goalkeeper, waiting."""
    from numpy.lib.stride_tricks import sliding_window_view

    w = max(2, int(round(d["still_s"] * RATE)))
    if len(m.times) <= w:
        return []
    flags = np.zeros(len(m.times), bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # windows with no ball at all
        x, y = sliding_window_view(m.ball[:, 0], w + 1), sliding_window_view(m.ball[:, 1], w + 1)
        known = (~np.isnan(x)).sum(axis=1) >= 0.8 * (w + 1)
        spread = np.maximum(np.nanmax(x, axis=1) - np.nanmin(x, axis=1), np.nanmax(y, axis=1) - np.nanmin(y, axis=1))
    for i in np.flatnonzero(known & (spread <= d["still_m"])):
        flags[i : i + w + 1] = True
    edges = np.flatnonzero(np.diff(np.r_[0, flags.astype(int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


QUICK_STILL_M = 0.5  # "stopped" on the centre spot for a kick-off taken at once: within this


def strays(seen: int, d: dict = DEFINITIONS) -> int:
    """How many of the players seen at a kick-off may stand out of their own half (a player placed a few metres
    off, one late to come back): one of eight or more at five-a-side, up to one in four of a bigger side."""
    return min(seen // 8, d.get("players_per_side", 5) // 4)


def _kickoff_stills(m: Match, defends: dict, d: dict = DEFINITIONS) -> list[tuple[int, int, bool]]:
    """(the instant the ball is put down, the instant it is played, quick) for each kick-off: those of
    `kickoff_stills`, then, when a camera stands at each end, the ball stopped for kickoff_quick_s only, within
    kickoff_quick_m of the centre spot, everyone in their half, more than 25 s from any of the first kind. Among
    friends the ball rolled back to the centre is often played at once (30 Nov match: stopped there for 0.7 s).
    A player also stops the ball there in open play: a quick one says nothing by itself (see `_kickoff_goals`)."""
    half = m.length_m / 2
    centre = np.array([half, m.width_m / 2])

    def lined_up(a, b, spot):
        own = seen = 0
        for k, team in enumerate(m.teams):
            if team not in defends:
                continue
            xy = m.players[k, a : b + 1]
            xy = xy[~np.isnan(xy[:, 0])]
            if not len(xy):
                continue
            seen += 1
            taking = np.linalg.norm(np.median(xy, axis=0) - spot) <= 2.5
            x = xy[:, 0]
            own += taking or float(np.mean(x <= half + 1.5 if defends[team][b] == 0 else x >= half - 1.5)) >= 0.5
        return seen >= min(d["kickoff_seen"], len(m.ids)) and own >= seen - strays(seen, d)

    out, slow, until = [], [], -(10**9)
    for a, b in stills(m, d):
        spot = np.nanmedian(m.ball[a : b + 1], axis=0)
        if np.linalg.norm(spot - centre) <= d["kickoff_m"] and lined_up(a, b, spot):
            if b - until > 25 * RATE:
                out.append((a, b, False))
            until = b
            slow.append((a, b))
    if cameras_agree(m):
        until = -(10**9)
        for a, b in stills(m, {**d, "still_s": d["kickoff_quick_s"], "still_m": QUICK_STILL_M}):
            spot = np.nanmedian(m.ball[a : b + 1], axis=0)
            if (
                np.linalg.norm(spot - centre) > d["kickoff_quick_m"]
                or any(a - 25 * RATE <= q and p <= b + 25 * RATE for p, q in slow)
                or not lined_up(a, b, spot)
            ):
                continue
            if b - until > 25 * RATE:
                out.append((a, b, True))
            until = b
    return sorted(out)


def kickoff_stills(m: Match, defends: dict, d: dict = DEFINITIONS) -> list[tuple[int, int]]:
    """The kick-offs: (the instant the ball is put down, the instant it is played). The ball lying still around the
    centre spot (kickoff_m: it is put down "about there"), the players seen in their own half; those at the ball
    (within 2.5 m: they take it, and the spot is placed a few metres off from far away) are where they should be.
    Two of them less than 25 s apart are one: the first (the next ones are the ball put down again, or a team
    keeping the ball in its half around the centre circle; 23 Nov match: the kick-off of 17:56 was followed, 25 s
    later, by a red player standing on the ball there, and the goal before it went to nobody). Before, the ball
    only had to be near the halfway line with everyone in their half for a second: 50 "kick-offs" for the 20 goals
    of that match."""
    return [(a, b) for a, b, quick in _kickoff_stills(m, defends, d) if not quick]


def centre_stills(m: Match, d: dict = DEFINITIONS) -> list[tuple[int, int]]:
    """The periods the ball lies on the centre spot (within CENTRE_SPOT_M of it, for CENTRE_SPOT_S or more),
    wherever the players stand: put down for a kick-off, and waiting. Weaker than `kickoff_stills` (a free kick
    can be there too), but it does not need every player found in his half."""
    centre = np.array([m.length_m / 2, m.width_m / 2])
    return [
        (a, b)
        for a, b in stills(m, d)
        if b - a >= CENTRE_SPOT_S * RATE
        and np.linalg.norm(np.nanmedian(m.ball[a : b + 1], axis=0) - centre) <= CENTRE_SPOT_M
    ]


def kickoffs(m: Match, defends: dict, d: dict = DEFINITIONS) -> list[int]:
    """The instants a kick-off is taken (see kickoff_stills)."""
    return [b for _, b in kickoff_stills(m, defends, d)]


def play_stopped(m: Match, d: dict = DEFINITIONS) -> np.ndarray:
    """(T,) True where play is stopped: while the ball lies still with the players hardly moving (a free kick, a
    kick-off to come; a player waiting with his foot on the ball while the others run is still playing), and before
    that for as long as they hardly moved (the foul was whistled, the ball is fetched and put down: what happens
    then is no pass and no shot). The last instants of the still are left out: the kick that starts play again
    leaves from there."""
    out = np.zeros(len(m.times), bool)
    if not len(m.ids) or len(m.times) < 3 * RATE:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        step = int(RATE)  # how far each player goes in a second
        moved = np.linalg.norm(m.players[:, step:] - m.players[:, :-step], axis=2)
        pace = np.nanmean(np.where(moved > 12.0, np.nan, moved), axis=0)
    pace = np.r_[pace, np.full(len(m.times) - len(pace), np.nan)]
    usual = float(np.nanmedian(pace)) if np.isfinite(pace).any() else 0.0
    slow = np.nan_to_num(pace, nan=usual) < d["dead_pace"] * usual
    for a, b in stills(m, d):
        if slow[a : b + 1].mean() < 0.5:
            continue
        first = a
        while first > 0 and a - first < d["dead_back_s"] * RATE and slow[first - 1]:
            first -= 1
        out[first : max(first, b - 2)] = True
    return out


LATE_KICK_S = 2.0  # the ball played by an attacker after the instant first taken for the goal: at most this long
#                    after it. Later, the ball has been in the net for a while, and what is seen at an attacker's
#                    feet is something else (30 Nov match: the bald head of a player lying on the ground, 3 s after)
OWN_GOAL_S = 2.0  # an own goal: the ball seen going from a defender into his own goal in at most this long
#                    (the 23 Nov match had 4 own goals for 20 goals, none real: the defender had last been seen
#                    with the ball 1 to 6 s before, the ball lost in between, or he was the goalkeeper of the moment)


def scorer(
    m: Match,
    entry: int,
    team: str,
    d: dict = DEFINITIONS,
    keeper: int | None = None,
    own_goal_x: float | None = None,
    until: int | None = None,
) -> tuple[int | None, bool, int]:
    """Who sent the ball in: the last player near it (1.5 x possession_m) in the 8 s before it entered the goal
    mouth, of the scoring team if any; not one the ball only went past (went_past: a shot from behind him is not
    his), and only where a camera saw the ball (`sighted`: where `fuse` worked out its way, nobody is known to be
    at it).
    The scoring team's goalkeeper (a fixed one, or whoever is in the goal zone it defends, `own_goal_x`, when
    touching the ball) almost never scores, says the owner: the goal goes to the last outfield team-mate before
    him, else to nobody.
    `until` (see `last_on_line`) = the last instant the ball was seen on that goal line after `entry`: a player of
    the scoring team near the ball in between (LATE_KICK_S after `entry` at most), the ball in front of the goal
    mouth, played it after the instant first taken for the goal. The ball was not in yet: the goal is his (30 Nov
    match: a pass across the goal counted as the goal, the tap-in that followed given to the passer).
    Else an own goal, rare, so only when it is seen: a player of the other team near the ball at most OWN_GOAL_S
    before, the ball seen all the way from him into the goal, and him not the goalkeeper of the moment (the one
    beaten, `keeper`, or whoever stands in the goal zone the ball went into). Else nobody.
    Returns (player, own goal, instant)."""
    depth_m, wide_m = goal_zone(d)
    reach = 1.5 * d["possession_m"]
    gap = np.linalg.norm(m.players - m.ball[None], axis=2)
    last_other, own_keeper = None, False

    def in_zone(k, i, goal_x):
        x, y = m.players[k, i]
        return goal_x is not None and abs(x - goal_x) <= depth_m and abs(y - m.width_m / 2) <= wide_m / 2

    beaten_x = None if own_goal_x is None else m.length_m - own_goal_x  # the goal the ball went into
    first = max(0, entry - int(8 * RATE))
    last = min(len(m.times) - 1, entry if until is None else max(entry, int(until)))
    if not len(m.ids):
        return None, False, entry
    near = np.where(np.isnan(gap[:, first : last + 1]), np.inf, gap[:, first : last + 1])
    near[:, ~sighted(m)[first : last + 1]] = np.inf
    who = np.where(near.min(axis=0) <= reach, near.argmin(axis=0), -1)
    edges = np.flatnonzero(np.diff(who)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(who)]):  # the ball only went past him: he sent nothing
        if who[a] >= 0 and b - a < d["pass_by_s"] * RATE and went_past(m, first + int(a), first + int(b) - 1):
            who[a:b] = -1
    for i in range(last, first - 1, -1):
        k = int(who[i - first])
        if k < 0:
            continue
        if i > entry and (
            m.teams[k] != team
            or beaten_x is None
            or i - entry > LATE_KICK_S * RATE
            or depth(m, m.ball[i, 0], beaten_x) <= d["goal_mouth_m"] + 0.7
        ):
            continue  # after the ball was in: whoever fetches it from the net sent nothing
        if m.teams[k] == team:
            if k in m.keepers or in_zone(k, i, own_goal_x):  # not him: the last outfield team-mate near the ball
                own_keeper = True
                continue
            return k, False, i
        if (
            last_other is None
            and k != keeper
            and not in_zone(k, i, beaten_x)
            and entry - i <= OWN_GOAL_S * RATE
            and m.seen(slice(i, entry + 1)).all()
        ):
            last_other = (k, i)
    if last_other is not None and not own_keeper:
        return last_other[0], True, last_other[1]
    return None, False, entry


def last_on_line(m: Match, entry: int, goal_x: float, restart: int, d: dict = DEFINITIONS) -> int | None:
    """The last instant the ball is seen on that goal line (net_back_m, between the posts) after `entry`, before
    it is fetched: until it is seen GOAL_SIDE_M away, or not seen for 6 s. None when it never is."""
    centre, half = m.width_m / 2, m.goal_width_m / 2
    stop = min(restart, entry + int(15 * RATE), len(m.times) - 1)
    out, last = None, entry
    for i in entry + np.flatnonzero(m.seen(slice(entry, stop + 1))):
        deep = depth(m, m.ball[i, 0], goal_x)
        if i - last > 6 * RATE or deep > near_goal(d, "goal_side_m"):
            break
        last = int(i)
        if deep <= d["net_back_m"] and abs(m.ball[i, 1] - centre) <= half + 0.5:
            out = int(i)
    return out


# ---- the actions ---------------------------------------------------------------------------------------------------


def find(
    m: Match,
    known_score: dict[str, int] | None = None,
    d: dict = DEFINITIONS,
    board: dict | None = None,
    known_goals: list | None = None,
    corrections: list | None = None,
) -> dict:
    """events.json: the actions, the counts per player and per team, and a few numbers to judge them. `board` = the
    score shown on the video (scoreboard.load, times in match time): then each of its changes is a goal.
    `known_goals` = the match file's goals (config.Goal: team, scorer, assist, t): those with a time are goals.
    `corrections` = what the owner saw when he looked at the actions (config.Correction): applied last, they win
    (see `correct`)."""
    defends = defended_goal(m, d)
    events = []
    no_goal = []  # the kick-offs that follow no goal, and why
    quick_ones = []  # the kick-offs taken at once that follow a goal
    not_given = []  # the ball seen in a net, no kick-off after it: not counted
    goals, unconfirmed, how, sides = _goals(
        m, defends, known_score, d, board, known_goals, no_goal, quick_ones, not_given
    )
    by_name = {name: k for k, name in enumerate(m.names) if name}
    # who scored each goal, before the touches are read: the kick that scored is one of them
    scored = []
    for entry, goal_x, team, restart, seen, named, assist in goals:
        other = next((t for t in defends if t != team), None)
        beaten = keeper_at(m, other, goal_x, entry, d) if other else None
        own_goal_x = float(defends[team][entry]) if team in defends else None
        # could somebody still play the ball after that instant? Yes when it is only where the ball was first
        # found at the goal (never seen going in), or the ball on its way, still goal_area_m from the line. Not
        # when it was seen going in from closer: it was in a few tenths of a second later, and what is "seen" at
        # an attacker's feet after that is his shoe (23 Nov match: a goal taken from its scorer that way)
        open_play = not seen or depth(m, m.ball[entry, 0], goal_x) > d["goal_area_m"]
        until = last_on_line(m, entry, goal_x, restart, d) if open_play else None
        k, own, touched = scorer(m, entry, team, d, beaten, own_goal_x, until)
        late = k is not None and not own and touched > entry  # played in after the instant first taken for it
        if not seen and not late:  # the ball was not seen going in: nobody to credit (nor to blame for an own goal)
            k, own = None, False
        kick = (k, touched) if k is not None and not own else None
        if named in by_name:  # the match file says who scored
            kick = kick if kick and kick[0] == by_name[named] else None
            k, own = by_name[named], False
        before = entry - 1  # the goal: halfway through the time the ball was not seen before it was in
        while before > 0 and np.isnan(m.ball[before, 0]) and entry - before < 4 * RATE:
            before -= 1
        when = (entry + before) // 2 if entry - before > 2 else entry
        if late:  # ...or, played in later, when it is next seen on the line (halfway there if it went out of sight)
            line = next(
                (
                    int(i)
                    for i in touched + 1 + np.flatnonzero(m.seen(slice(touched + 1, until + 1)))
                    if depth(m, m.ball[i, 0], goal_x) <= d["net_back_m"]
                ),
                until,
            )
            when = (touched + line) // 2 if line - touched > 2 else line
        scored.append((entry, goal_x, team, restart, seen or late, assist, k, own, touched, when, kick))
    held = possessions(m, d, [g[-1] for g in scored if g[-1] is not None])
    dead = play_stopped(m, d)
    for entry, _, _, restart, *_, when, _ in scored:  # from a goal to its kick-off, the ball is fetched: nothing
        dead[min(max(entry, when) + int(RATE), len(dead) - 1) : restart] = True  # counts
    several = cameras_agree(m)

    def at(i, k=None):
        xy = m.ball[i] if k is None else m.players[k, i]
        if np.isnan(xy[0]) and k is None:
            near = _known(m, i - 5, i + 6)
            xy = m.ball[near[np.argmin(np.abs(near - i))]] if len(near) else xy
        return [None if np.isnan(v) else round(float(v), 2) for v in xy]

    def event(kind, i, k, **more):
        x, y = at(i)
        e = {"t": round(float(m.times[i]), 1), "type": kind}
        if k is not None:
            e.update({"player": m.ids[k], "team": m.teams[k]})
        e.update({"x_m": x, "y_m": y})
        e.update({key: v for key, v in more.items() if v is not None})
        events.append(e)
        return e

    for n, p in enumerate(held):
        q = held[n + 1] if n + 1 < len(held) else None
        release = p.end
        if dead[release]:  # play is stopped (a foul, a goal): the ball is fetched and put down, no pass, no shot
            continue
        until = q.start if q else min(len(m.times) - 1, release + int(d["pass_max_s"] * RATE))
        a, team = p.player, m.teams[p.player]
        b = q.player if q else None
        mate = b is not None and m.teams[b] == team and b != a
        gap_s = (until - release) / RATE
        attack_x = m.length_m - defends[team][release] if team in defends else None
        # the kick that starts play again (a free kick, a kick-off, a goalkeeper's clearance) is a pass, not a
        # shot, unless it goes in (the goal then brings its shot)
        restart = bool(dead[p.start : release + 1].any())
        shot = shot_after(m, release, until, attack_x, d) if attack_x is not None and not restart else None
        # stopped or turned away in front of the goal (the goalkeeper, a post, the boards)
        stopped = turned_back(m, release, until, attack_x, d) if shot is not None else None
        if shot is not None and mate and (stopped is None or q.start - stopped < 0.3 * RATE):
            shot = None  # a fast ball to a team-mate in front of the goal is a pass; turned back in front of the
            #               goal first, then picked up by a team-mate, it was a shot (and no pass)
        if shot is not None:
            on_target, (x_to, y_to) = shot
            defending = next((t for t, line in defends.items() if line[release] == attack_x), None)
            theirs = b is not None and not mate and gap_s <= d["pass_max_s"] and bool(m.teams[b]) and m.teams[b] != team
            # the goalkeeper of the goal the shot went to has the ball next
            catcher = b if theirs and b == keeper_at(m, m.teams[b], attack_x, q.start, d) else None
            if several:
                # with a camera next to each goal, a shot is on target when it ends in the goal (the goal brings
                # that below) or is stopped by the goalkeeper: the line of a ball in the air, placed by one camera,
                # does not tell which side of a post it goes (30 Nov match, 7 shots corrected by the owner: 4
                # stopped by the goalkeeper were "off target", 3 that came back off the net or the boards beside
                # a post were "on target, saved"). He stops a ball that was going in (`aimed`), well in front of
                # his line, when it changes its way at his feet (turned away: it may go on to the boards), when it
                # comes back from there, him the nearest of his team to it, or when he has it afterwards (for good,
                # or for an instant in front of his line); what sends it back from the line itself is the boards
                # or a post. Tried on that match and not kept: "the goalkeeper within a metre of the ball that
                # comes back from his line, its line between the posts". It finds the one save on the line the
                # owner confirmed and, just as well, the two rebounds off the boards and the net he corrected (the
                # ball on the ground 1.0 m and 0.7 m from the line, the goalkeeper 0.8 m from it both times): the
                # positions do not tell them apart, his review does (known.corrections)
                save = None
                if defending and not over_the_bar(m, release, until, attack_x, d):
                    stops = [
                        (i, saved_by(m, i, defending, attack_x, d, 1.5 * d["possession_m"]))
                        for i in turns(m, release, until)
                    ]
                    turn = sent_back(m, release, until, attack_x)
                    if turn is not None:
                        stops.append((turn, saved_by(m, turn, defending, attack_x, d, d["save_far_m"])))
                    if catcher is not None:  # he got to the ball: where he did is where it was stopped
                        stops.append((q.start, catcher))
                    for at_i, keeper in stops:
                        deep = depth(m, m.ball[at_i, 0], attack_x)
                        # nobody has the ball after the last possession of a video (`q` is None): nobody held on
                        held_on = q is not None and at_i == q.start and q.end - q.start + 1 >= d["save_hold_s"] * RATE
                        if (
                            keeper is not None
                            and deep <= d["save_zone_m"]
                            and aimed(m, release, at_i, attack_x, d)
                            and (deep >= d["save_off_line_m"] or held_on)
                        ):
                            save = (at_i, keeper)
                            break
                event("shot", release, a, on_target=save is not None, x_to_m=x_to, y_to_m=y_to)
                if save is not None:
                    event("save", save[0], save[1])
                elif theirs and catcher is None:
                    event("interception", q.start, b)
                continue
            event("shot", release, a, on_target=on_target, x_to_m=x_to, y_to_m=y_to)
            # a shot on target stopped by the goalkeeper: a save, and whoever picks up the rebound intercepted
            # nothing. A shot wide comes back off the boards: the goalkeeper who picks it up saved nothing
            keeper = (
                saved_by(m, stopped, defending, attack_x, d)
                if stopped is not None and defending and on_target
                else None
            )
            if keeper is not None:
                event("save", stopped, keeper)
                continue
            if theirs:
                if catcher is not None:
                    if on_target:
                        event("save", q.start, b)
                else:
                    event("interception", q.start, b)
            continue
        if b is None or b == a or gap_s > d["pass_max_s"]:
            continue
        travel = np.linalg.norm(np.array(at(q.start), float) - np.array(at(release), float))
        if not travel >= d["pass_min_m"]:  # NaN too: no pass without seeing the ball go
            # no pass, but the ball taken from his feet by an opponent who keeps it: an interception too
            if (
                m.teams[b]
                and team
                and m.teams[b] != team
                and q.start - release <= RATE
                and not dead[q.start]
                and min(p.end - p.start, q.end - q.start) + 1 >= d["steal_s"] * RATE
            ):
                event("interception", q.start, b)
            continue
        x_to, y_to = at(q.start)
        event("pass", release, a, to=m.ids[b] if mate else None, success=mate, x_to_m=x_to, y_to_m=y_to)
        if not mate and m.teams[b] and m.teams[b] != team:
            event("interception", q.start, b)

    for entry, goal_x, team, restart, seen, assist, k, own, touched, when, _ in scored:
        x, y = at(max(entry, when)) if seen else (round(float(goal_x), 2), round(m.width_m / 2, 2))
        goal = event("goal", when, k, own_goal=True if own else None, x_m=x, y_m=y)
        goal["team"] = team
        if assist in by_name:
            goal["assist"] = m.ids[by_name[assist]]
        if k is not None and not own:
            goal["_kick"] = int(touched)
            # the kick that scored is a shot, not a pass that failed
            kicked = float(m.times[touched])
            events[:] = [
                e
                for e in events
                if not (
                    e["type"] == "pass"
                    and not e.get("success")
                    and e.get("player") == m.ids[k]
                    and -1.5 <= e["t"] - kicked <= 0.5
                )
            ]
            shots = [
                e
                for e in events
                if e["type"] == "shot" and e.get("player") == m.ids[k] and 0 <= goal["t"] - e["t"] <= 8
            ]
            if shots:
                shots[-1]["on_target"] = True
            else:
                event("shot", touched, k, on_target=True, x_to_m=round(float(goal_x), 2), y_to_m=at(entry)[1])
            # between that kick and the goal, the other team passed nothing: the ball brushed past one of its
            # players on its way in
            events[:] = [
                e
                for e in events
                if not (e["type"] == "pass" and e.get("team") not in (None, team) and kicked < e["t"] <= goal["t"] + 1)
            ]
        # until the kick-off, the other team made no save and intercepted nothing (the ball was in the net): from
        # the kick that scored when it is known (a save before it was one: the goal came from the rebound)
        since = float(m.times[touched]) if k is not None and not own else goal["t"] - 1.5
        events[:] = [
            e
            for e in events
            if not (
                e["type"] in ("save", "interception")
                and e.get("team") != team
                and max(since, goal["t"] - 1.5) <= e["t"] <= float(m.times[restart]) + 1
            )
        ]
    for i, x in not_given:  # in the net, though not given: the shot before it was on target
        sent = [
            e
            for e in events
            if e["type"] == "shot" and e.get("x_to_m") == round(float(x), 2) and 0 <= float(m.times[i]) - e["t"] <= 8
        ]
        if sent:
            sent[-1]["on_target"] = True
    _assists(events, held, m, d)
    for e in events:
        e.pop("_kick", None)
    report = []
    unmatched = correct(events, corrections or [], m, defends, d, report)
    events.sort(key=lambda e: (e["t"], e["type"] != "pass"))
    _conceded(events, m, defends, d)
    teams = _per_team(m, events, held)
    missing = {}
    for team, count in (known_score or {}).items():  # the score of the match file is the score, even when the
        if team in teams:  # ball was not seen going in for some of its goals
            missing[team] = max(0, count - teams[team]["goals"])
            teams[team]["goals"] = count
    players = {pid: s for pid, s in _per_player(m, events, held).items() if not unknown(pid)}
    for e in events:  # somebody of the team did it: the team counts it, no player does
        for key in ("player", "assist", "keeper"):
            if unknown(e.get(key)):
                del e[key]
        if unknown(e.get("to")):
            e["to"] = None
        if "player" not in e and e.get("team") and e["type"] in ("pass", "shot", "interception"):
            e["unknown_player"] = True
    return {
        "definitions": d,
        "events": events,
        "players": players,
        "teams": teams,
        # who has the ball, player by player: [start, end) in seconds of the match, and the player (his touches in a
        # row; the pieces of track nobody named are left out)
        "held": [
            [round(float(m.times[p.start]), 2), round(float(m.times[p.end]) + 1 / RATE, 2), m.ids[p.player]]
            for p in held
            if not unknown(m.ids[p.player])
        ],
        # who has the ball: [start, end) in seconds of the match, and the team (the time of `possession_share`)
        "spells": [
            [round(float(m.times[a]), 2), round(float(m.times[b]) + 1 / RATE, 2), team]
            for a, b, team in spells(m, held)
        ],
        "check": {
            "ball_known": round(float(np.mean(~np.isnan(m.ball[:, 0]))), 3),
            "ball_held": round(float(np.mean(owners(m, d) >= 0)), 3),
            "possessions": len(held),
            "kickoffs": [round(float(m.times[i]), 1) for i in sorted({*kickoffs(m, defends, d), *quick_ones})],
            "goals_from": how,
            "scoreboard_sides": sides,
            "nets_without_kickoff": [[round(float(m.times[i]), 1), _attacker(defends, i, x)] for i, x in not_given],
            "goals_without_kickoff": [round(float(m.times[i]), 1) for i, _ in unconfirmed],
            "kickoffs_without_goal": [[round(float(m.times[i]), 1), reason] for i, reason in no_goal],
            "known_score": known_score,
            "goals_not_found": {t: n for t, n in missing.items() if n},
            "corrections": len(corrections or []),
            "corrections_not_applied": unmatched,
            "corrections_report": report,
        },
    }


CORRECT_S = 4.0  # a correction of the owner is for the shot or the pass found at most this long from its time
CORRECT_GOAL_S = 15.0  # ...for the goal found at most this long from it
EXACT_S = 0.06  # ...and first for the action found at that very time (the interface gives an action's own time)


def correct(
    events: list[dict], corrections: list, m: Match, defends: dict, d: dict = DEFINITIONS, report: list | None = None
) -> list:
    """Applies the owner's corrections (config.Correction, match file `known.corrections`): what he saw at one
    moment, when he looked at the actions. Each one changes the action of its kind found nearest to its time (the
    one found at that very time first), or adds it; what it touches gets `reviewed: true`.
    - goal: who scored (his shot with it: the one found for the scorer before becomes his), who gave the ball,
      or nobody; `new`: a goal the analysis did not find, added at that time for its scorer's team (or `team`);
    - shot: who shot, on target or not, stopped by which goalkeeper (or by the goalkeeper of the moment), or not
      stopped: the save found after it goes, or changes hands; a save nobody had found is added, and whoever
      picked up that ball then intercepted nothing;
    - pass: what was found there as a shot (and its save), or as a pass that failed, was a pass by this player
      (to that one): from an opponent's feet, he first took the ball (an interception);
    - interception, save: who it was; not found there, it is added;
    - none: no action of that kind (`what`) happened there: it goes, a shot with its save.
    With `new`, a shot, a pass, an interception or a save is added at that time as well, whatever was found near.
    Returns [[time, why]] for those that could not be applied (no such goal around that time). `report`, when
    given, gets one line per correction, in order: {applied, type and t of the action it changed or added (None
    when it removed one), why not}."""
    by_name = {name: k for k, name in enumerate(m.names) if name}
    unmatched = []

    def nearest(kind, t, within, who=None):
        found = [e for e in events if e["type"] == kind and abs(e["t"] - t) <= within]
        exact = [e for e in found if abs(e["t"] - t) < EXACT_S]
        mine = [e for e in found if who is not None and e.get("player") == m.ids[who]]
        return min(exact or mine or found, key=lambda e: abs(e["t"] - t), default=None)

    def new(kind, t, k, **more):
        i = _index(m, t)
        near = _known(m, i - 5, i + 6)
        x, y = m.ball[near[np.argmin(np.abs(near - i))]] if len(near) else (np.nan, np.nan)
        e = {"t": round(float(t), 1), "type": kind}
        if k is not None:
            e.update({"player": m.ids[k], "team": m.teams[k]})
        e.update(
            {"x_m": None if np.isnan(x) else round(float(x), 2), "y_m": None if np.isnan(y) else round(float(y), 2)}
        )
        e.update({key: v for key, v in more.items() if v is not None})
        e["reviewed"] = True
        events.append(e)
        return e

    def give(e, k):
        e.update({"player": m.ids[k], "team": m.teams[k]})

    def saves_of(shot):
        return [
            e
            for e in events
            if e["type"] == "save" and e.get("team") != shot.get("team") and -0.5 <= e["t"] - shot["t"] <= 3
        ]

    def drop(gone):
        events[:] = [e for e in events if not any(e is g for g in gone)]

    def apply(c):
        """One correction: the action it changed or added (None: it removed one, or could not be applied)."""
        who = by_name.get(c.player)
        if c.player is not None and who is None:
            unmatched.append([c.t, f"{c.player} is not a player of the analysis"])
            return None
        if c.kind == "none":
            gone = nearest(c.what, c.t, CORRECT_S)
            if gone is None:
                unmatched.append([c.t, f"no {c.what} found around that time"])
                return None
            drop([gone] + (saves_of(gone) if c.what == "shot" else []))
            return None
        if c.kind == "goal":
            if c.new:
                team = m.teams[who] if who is not None else c.team
                if not team:
                    unmatched.append([c.t, "a goal to add needs who scored or its team"])
                    return None
                goal, before = new("goal", c.t, None, team=team), None
            else:
                goal = nearest("goal", c.t, CORRECT_GOAL_S)
                if goal is None:
                    unmatched.append([c.t, "no goal found around that time"])
                    return None
                before = goal.get("player")
            if who is not None and before != m.ids[who]:

                def shots_of(pid):
                    return [
                        e
                        for e in events
                        if e["type"] == "shot" and e.get("player") == pid and -1.0 <= goal["t"] - e["t"] <= 8
                    ]

                his, old = shots_of(m.ids[who]), shots_of(before) if before else []
                if his:  # he had a shot there: that one scored, the other one's did not
                    his[-1].update({"on_target": True, "reviewed": True})
                    for e in old[-1:]:
                        e["on_target"] = any(s["type"] == "save" and 0 <= s["t"] - e["t"] <= 3 for s in events)
                elif old:
                    give(old[-1], who)
                    old[-1].update({"on_target": True, "reviewed": True})
                else:
                    new("shot", goal["t"] - 0.5, who, on_target=True, x_to_m=goal.get("x_m"), y_to_m=goal.get("y_m"))
                goal["player"] = m.ids[who]
                goal.pop("own_goal", None)
            if c.assist in by_name:
                goal["assist"] = m.ids[by_name[c.assist]]
            elif c.no_assist:
                goal.pop("assist", None)
            if goal.get("assist") == goal.get("player"):
                goal.pop("assist", None)
            goal["reviewed"] = True
            return goal
        if c.kind == "shot":
            shot = None if c.new else nearest("shot", c.t, CORRECT_S, who)
            found = shot is not None
            if shot is None:
                if who is None:
                    unmatched.append([c.t, "no shot found around that time: say who shot"])
                    return None
                i = _index(m, c.t)
                goal_x = _attacked(defends, m.teams[who], i)
                shot = new(
                    "shot",
                    c.t,
                    who,
                    on_target=bool(c.on_target),
                    x_to_m=None if goal_x is None else round(goal_x, 2),
                    y_to_m=round(m.width_m / 2, 2),
                )
            if who is not None:
                give(shot, who)
            if c.on_target is not None:
                shot["on_target"] = c.on_target
            shot["reviewed"] = True
            saves = saves_of(shot)
            stopped = c.saved_by is not None or c.saved is True
            if c.on_target is False or c.saved is False:
                drop(saves)
            elif stopped:
                i = _index(m, shot["t"])
                other = next((t for t in defends if t != shot.get("team")), None)
                keeper = by_name.get(c.saved_by)
                if keeper is None and saves:
                    keeper = m.ids.index(saves[0]["player"])
                if keeper is None and other is not None:
                    keeper = keeper_at(m, other, float(defends[other][i]), min(i + 5, len(m.times) - 1), d)
                if keeper is None:
                    unmatched.append([c.t, "the shot was stopped, but no goalkeeper is found: say who (saved_by)"])
                elif saves:
                    give(saves[0], keeper)
                    saves[0]["reviewed"] = True
                    drop(saves[1:])
                else:
                    new("save", shot["t"] + 0.5, keeper)
                    # the ball of a shot nobody stopped, picked up by the defending team, was an interception:
                    # after a save it is not, as in the rules
                    after = min(
                        (
                            e
                            for e in events
                            if e["type"] != "save" and found and shot["t"] < e["t"] <= shot["t"] + d["pass_max_s"]
                        ),
                        key=lambda e: e["t"],
                        default=None,
                    )
                    if after is not None and after["type"] == "interception" and after.get("team") != shot.get("team"):
                        drop([after])
            return shot
        if c.kind in ("interception", "save"):
            found = None if c.new else nearest(c.kind, c.t, CORRECT_S, who)
            if found is None:
                if who is None:
                    unmatched.append([c.t, f"no {c.kind} found around that time: say who"])
                    return None
                return new(c.kind, c.t, who)
            if who is not None:
                give(found, who)
            found["reviewed"] = True
            return found
        # a pass
        to = by_name.get(c.to)
        more = {"to": None if to is None else m.ids[to], "success": to is not None and m.teams[to] == m.teams[who]}
        if c.new:
            return new("pass", c.t, who, **more)
        t, taken, landed = c.t, False, (None, None)
        there = [e for e in events if e["type"] == "pass" and abs(e["t"] - c.t) < EXACT_S]
        if there and there[0].get("player") != m.ids[who]:  # the pass found at that very time was his
            give(there[0], who)
        for shot in [e for e in events if e["type"] == "shot" and abs(e["t"] - c.t) <= CORRECT_S / 2]:
            t = shot["t"]
            taken = taken or shot.get("team") != m.teams[who]
            saves = saves_of(shot)
            if saves:  # where the "save" was made is where the pass was received
                landed = (saves[0].get("x_m"), saves[0].get("y_m"))
            # ...and the touch that made it a shot (an "interception" just before, by the one who "shot")
            drop(
                [shot]
                + saves
                + [
                    e
                    for e in events
                    if e["type"] == "interception"
                    and e.get("player") == shot.get("player")
                    and 0 <= shot["t"] - e["t"] <= 1.0
                ]
            )
        his = nearest("pass", t, CORRECT_S / 2, who)
        if his is not None and his.get("player") == m.ids[who]:  # found as his pass already: to whom, then
            his.pop("to", None)
            his.update({key: v for key, v in more.items() if v is not None}, reviewed=True)
            return his
        if taken:
            new("interception", t - 0.1, who)
        return new("pass", t, who, x_to_m=landed[0], y_to_m=landed[1], **more)

    for c in corrections:
        failed = len(unmatched)
        landed = apply(c)
        if report is not None:
            report.append(
                {
                    "applied": len(unmatched) == failed,
                    "type": landed["type"] if landed else None,
                    "t": landed["t"] if landed else None,
                    "why": unmatched[-1][1] if len(unmatched) > failed else None,
                }
            )
    return unmatched


KNOWN_GOAL_S = 30.0  # a goal of the match file (known.goals, time approximate): the ball entry this close to it
BOARD_LATE_S = 60.0  # a change of the score on the video: the ball entered a goal mouth at most this long before


def _index(m: Match, t: float) -> int:
    return int(np.clip(np.searchsorted(m.times, t), 0, len(m.times) - 1))


def _restart(m: Match, after: int, d: dict) -> int:
    """The kick-off after a goal: the ball back on the centre spot within 40 s, else 10 s later."""
    for i in _known(m, after, after + int(40 * RATE)):
        if np.hypot(m.ball[i, 0] - m.length_m / 2, m.ball[i, 1] - m.width_m / 2) <= 3.0:
            return int(i)
    return min(len(m.times) - 1, after + int(10 * RATE))


def _attacker(defends: dict, i: int, goal_x: float) -> str | None:
    return next((t for t in defends if defends[t][i] != goal_x), None)


def _attacked(defends: dict, team: str, i: int) -> float | None:
    """The goal line `team` attacks at instant i (the one the other team defends)."""
    other = next((t for t in defends if t != team), None)
    return float(defends[other][i]) if other else None


def _known_goals(m: Match, defends: dict, entries: list, goals: list, d: dict) -> list:
    """The goals of the match file with a time (known.goals): each one is a goal, at the ball entry nearest to it
    (in the goal mouth its team attacks, when the team is given). Returns [(entry, goal x, team, restart, seen,
    scorer name, assist name)]."""
    out = []
    for g in goals:
        k = _index(m, g.t)
        near = [
            (i, x)
            for i, x in entries
            if abs(i - k) <= KNOWN_GOAL_S * RATE and (not g.team or x == _attacked(defends, g.team, i))
        ]
        if near:
            i, x = min(near, key=lambda e: abs(e[0] - k))
            team = g.team or _attacker(defends, i, x)
            out.append((i, x, team, _restart(m, i, d), True, g.scorer, g.assist))
        elif g.team and defends:
            out.append((k, _attacked(defends, g.team, k), g.team, _restart(m, k, d), False, g.scorer, g.assist))
    return [o for o in out if o[2]]


def _board_goals(m: Match, defends: dict, entries: list, board: dict, d: dict) -> tuple[list, list]:
    """One goal per change of the score shown on the video. Which team each side of the score is: the team that
    attacks the goal mouth the ball entered just before its changes (most of them). The goal itself: the last ball
    entry into that goal mouth in the BOARD_LATE_S before the change, else about when the other changes came after
    their entry. Returns ([(entry, goal x, team, restart, seen)], [team of each side])."""
    teams = list(defends)
    sides = board.get("sides") or []
    if len(teams) != 2 or not sides:
        return [], []
    votes = []
    for s in sides:
        count = {t: 0 for t in teams}
        for t in s["changes"]:
            k = _index(m, t)
            mine = [(i, x) for i, x in entries if k - BOARD_LATE_S * RATE <= i <= k + RATE]
            if mine:
                team = _attacker(defends, *mine[-1])
                if team:
                    count[team] += 1
        votes.append(count)
    owners = [None] * len(sides)
    # the side whose vote is clearest decides; the other side is the other team
    order = sorted(range(len(sides)), key=lambda n: -abs(votes[n][teams[0]] - votes[n][teams[1]]))
    for n in order:
        taken = {o for o in owners if o}
        free = [t for t in teams if t not in taken]
        owners[n] = max(free, key=lambda t: votes[n][t]) if free else None
    delays = []
    found = []
    for s, team in zip(sides, owners):
        for t in s["changes"]:
            k = _index(m, t)
            goal_x = _attacked(defends, team, k)
            mine = [i for i, x in entries if x == goal_x and k - BOARD_LATE_S * RATE <= i <= k + RATE]
            if mine:
                delays.append(k - mine[-1])
            found.append((k, goal_x, team, mine[-1] if mine else None))
    late = int(np.median(delays)) if delays else int(8 * RATE)
    out = [
        (i if i is not None else max(0, k - late), goal_x, team, _restart(m, k, d), i is not None)
        for k, goal_x, team, i in found
    ]
    return sorted(out), owners


def goal_likeness(m: Match, defends: dict, entries: list, d: dict = DEFINITIONS) -> list[tuple[int, float, float]]:
    """How much each ball entry into a goal mouth looks like a goal, from what follows it (definitions goal_*):
    the ball stays in the net, the players slow down, line up in their own halves, pause. Entries into the same
    goal less than 5 s apart are one. Returns [(instant, goal x, score)]: the number of signs (0 to 4), plus a
    tenth of the seconds the ball stayed (to rank equal ones)."""
    if not entries or not len(m.ids):
        return []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        speed = np.linalg.norm(np.diff(m.players, axis=1), axis=2) * RATE  # (P, T - 1)
        pace = np.nanmean(np.where(speed > 12.0, np.nan, speed), axis=0)  # the players' mean pace
        usual = float(np.nanmedian(pace)) or 1.0
        pace = np.nan_to_num(pace, nan=usual)
        half = m.length_m / 2
        own = np.zeros(len(m.times))
        seen = np.zeros(len(m.times))
        for k, team in enumerate(m.teams):
            if team not in defends:
                continue
            x = m.players[k, :, 0]
            ok = ~np.isnan(x)
            own += ok & np.where(defends[team] == 0, x <= half + 1.0, x >= half - 1.0)
            seen += ok
        share = np.where(seen >= d["kickoff_seen"], own / np.maximum(seen, 1), 0.0)
    lineup = np.convolve(share, np.ones(int(2 * RATE)) / (2 * RATE), "same")
    pause = np.convolve(pace, np.ones(int(5 * RATE)) / (5 * RATE), "same")
    out = []
    for i, goal_x in entries:
        if out and out[-1][1] == goal_x and i - out[-1][0] < 5 * RATE:
            continue
        T = len(m.times)
        near = np.abs(m.ball[i : min(T, i + int(10 * RATE)), 0] - goal_x) < d["goal_area_m"]
        stay = float(np.nansum(near)) / RATE
        slow = float(np.mean(pace[min(T - 2, i + int(3 * RATE)) : min(T - 1, i + int(20 * RATE)) + 1])) / usual
        lined = float(lineup[i + int(5 * RATE) : i + int(50 * RATE)].max(initial=0.0))
        paused = float(pause[i + int(3 * RATE) : i + int(40 * RATE)].min(initial=np.inf)) / usual
        signs = (
            (stay >= d["goal_stay_s"])
            + (slow <= d["goal_slow"])
            + (lined >= d["goal_lineup"])
            + (paused <= d["goal_pause"])
        )
        out.append((int(i), float(goal_x), int(signs) + min(stay, 9.9) / 10))
    return out


def _likely_goals(m: Match, defends: dict, entries: list, d: dict) -> list:
    """Without a score on the video nor goal times: the ball entries that look like goals (3 signs of 4), 20 s apart
    at least (the clearest kept)."""
    out = []
    for i, goal_x, score in sorted(goal_likeness(m, defends, entries, d), key=lambda e: -e[2]):
        team = _attacker(defends, i, goal_x)
        if score >= 3 and team and all(abs(i - g[0]) > 20 * RATE for g in out):
            out.append((i, goal_x, team, _restart(m, i, d), True))
    return sorted(out)


GOAL_SIDE_M = 8.0  # the ball "near a goal": this close to its goal line
GOAL_AWAY_M = 12.0  # ...and "gone from it": this far
GOAL_BACK_M = 4.0  # ...and "back at it": this close again, at a defender's feet for GOAL_BACK_S, seen on its way
GOAL_BACK_S = 1.0  # there (3 sightings in between over the 3 s before): play went on, nobody fetched it from a net
CENTRE_SPOT_M = 2.0  # the ball "on the centre spot": this close to it...
CENTRE_SPOT_S = 2.0  # ...lying still this long
SPOT_GOAL = 2.0  # with a known score: the last ball entry before the ball is put on the centre spot is this
#                        much more likely the goal missing (as much as two signs of goal_likeness). 23 Nov match: the
#                        last goal was followed by the ball on the spot for 8 s, two players out of their half
GOALS_APART_S = 12.0  # two goals, one for each team, are at least this far apart (the kick-off in between)
SURE_GOAL = 4.0  # goal_likeness with its four signs (or the ball seen lying in the net: 5 more)


def near_goal(d: dict, key: str) -> float:
    """One of the three distances above for the game played: the definitions give them for a bigger pitch
    (formats.py), else the five-a-side ones."""
    return d.get(key, {"goal_side_m": GOAL_SIDE_M, "goal_away_m": GOAL_AWAY_M, "goal_back_m": GOAL_BACK_M}[key])


def arrival(m: Match, goal_x: float, lo: int, hi: int, d: dict = DEFINITIONS, sent=None) -> tuple[int, bool] | None:
    """The last time the ball got to the goal `goal_x` between instants lo and hi: (instant, seen going there).
    Its last stay at the goal (seen within goal_area_m of the goal line or behind it, at most goal_area_side_m
    outside a post; sightings less than 6 s apart are one stay): the last instant, from 3 s before that stay to
    its end, the ball was seen going towards that goal line at 4 m/s or more (the shot: what comes after is the
    ball in the net, then fetched), `sent(instant)` saying whether an attacker sent it (a goalkeeper rolling the
    ball about his net while the others walk back is no shot); never seen going there, the first instant of the
    stay (found there).
    With no stay: the last time it went out of sight for 1.5 s or more, last seen within GOAL_SIDE_M of that goal
    line (the far goal of a single camera is a few pixels wide, behind the players), or last seen within
    GOAL_AWAY_M and found again within GOAL_SIDE_M (lost on its way to the goal, found when it is brought back).
    None when neither happened: the ball never got to that goal."""
    seen = lo + np.flatnonzero(m.seen(slice(lo, hi)))
    if not len(seen):
        return None
    centre = m.width_m / 2
    there = [
        int(i)
        for i in seen
        if depth(m, m.ball[i, 0], goal_x) <= d["goal_area_m"]
        and abs(m.ball[i, 1] - centre) <= m.goal_width_m / 2 + d["goal_area_side_m"]
    ]
    if there:
        first = len(there) - 1
        while first > 0 and there[first] - there[first - 1] <= 6 * RATE:
            first -= 1

        def going(a, b):  # from one sighting to the next, at most 0.3 s later: towards that goal line, fast
            speed = (m.ball[b] - m.ball[a]) / ((b - a) / RATE)
            return (
                b - a <= 3
                and (goal_x - m.ball[a, 0]) * speed[0] > 0
                and abs(speed[0]) >= 2.0
                and float(np.linalg.norm(speed)) >= 4.0
            )

        for n in range(len(seen) - 1, 1, -1):
            a, b = int(seen[n - 1]), int(seen[n])
            if b > there[-1]:
                continue
            if b < there[first] - 3 * RATE:
                break
            # twice in a row: one step alone can be a shoe taken for the ball, then the ball found again
            if (
                going(a, b)
                and going(int(seen[n - 2]), a)
                and depth(m, m.ball[b, 0], goal_x) <= d["shot_max_m"]
                and (sent is None or sent(b))
            ):
                return b, True
        return there[first], False
    side_m = near_goal(d, "goal_side_m")

    def near(i, reach):
        return i < hi and not np.isnan(m.ball[i, 0]) and depth(m, m.ball[i, 0], goal_x) <= reach

    gone = [
        int(a)
        for a, b in zip(seen, np.r_[seen[1:], hi])
        if b - a >= 1.5 * RATE and (near(a, side_m) or (near(a, near_goal(d, "goal_away_m")) and near(int(b), side_m)))
    ]
    return (gone[-1], False) if gone else None


def came_back(m: Match, goal_x: float, scoring: str, span: slice, d: dict) -> bool:
    """After a goal the ball is fetched from the net and goes to the centre spot: it does not come back. True when,
    over `span` (from the supposed goal to the kick-off), the ball went away from that goal (GOAL_AWAY_M, half a
    second), was then seen coming back and stayed at the feet of a player defending it, near its line (GOAL_BACK_M,
    GOAL_BACK_S): a goalkeeper collecting a long ball, play going on (23 Nov match: a ball in the side netting,
    played on for 14 s, then given back near the centre circle: no goal)."""
    if span.stop - span.start < 2 * RATE:
        return False
    away = depth(m, m.ball[span, 0], goal_x)
    seen = m.seen(span)
    with np.errstate(invalid="ignore"):
        gone = np.cumsum(seen & (away >= near_goal(d, "goal_away_m"))) >= 0.5 * RATE
        theirs = [n for n, t in enumerate(m.teams) if t != scoring and t]
        if not gone.any() or not theirs:
            return False
        gap = np.linalg.norm(m.players[theirs, span] - m.ball[None, span], axis=2)
        held = np.where(np.isnan(gap), np.inf, gap).min(axis=0) <= 1.5 * d["possession_m"]
        back = gone & seen & (away <= near_goal(d, "goal_back_m")) & held
        if back.sum() < GOAL_BACK_S * RATE:
            return False
        first = int(np.argmax(back))
        way = seen & (away > near_goal(d, "goal_back_m")) & (away < near_goal(d, "goal_away_m"))
    return int(way[max(first - int(3 * RATE), 0) : first].sum()) >= 3


def _kickoff_goals(
    m: Match,
    defends: dict,
    entries: list,
    d: dict,
    why: list | None = None,
    nets: list | None = None,
    quick_ones: list | None = None,
) -> list:
    """One goal per kick-off, but the first one (nothing played before) and one after the teams changed ends: by
    the team that does not take it (the nearest player to the ball when it is played), in the goal the team taking
    it defends. The ball must have been near that goal last (GOAL_SIDE_M), not near the other one, and have got
    to it (`arrival`), kickoff_wait_s before at least: a free kick near the centre with everyone behind the ball
    looks like a kick-off (23 Nov match: a ball in the side netting, given back in the centre circle: no goal),
    so does a goalkeeper's long clearance that stops there. The goal itself: the last ball entry into that goal
    seen since the ball left the other one; else when it was last seen going to that goal (the shot); else when it
    was last seen near it before going out of sight, and then nobody to credit.
    `nets` (see `netted`): when the ball was seen in the net of that goal since, that is the goal.
    A kick-off taken at once (`_kickoff_stills`) counts when the team that takes it had the ball seen in its goal,
    and is then added to `quick_ones`; else nothing is said of it.
    Returns [(entry, goal x, team, restart, seen, None, None)]; `why` gets (instant, reason) for each kick-off that
    is not after a goal."""
    teams = list(defends)
    if len(teams) != 2:
        return []
    out, before = [], 0
    centre = np.array([m.length_m / 2, m.width_m / 2])

    quick = False

    def no(k, reason):
        if why is not None and not quick:
            why.append((k, reason))

    for start, k, quick in _kickoff_stills(m, defends, d):
        lo = max(before, start - int(d["kickoff_after_s"] * RATE))
        if not quick:
            before = k
        window = lo + np.flatnonzero(m.seen(slice(lo, start)))
        played = [int(i) for i in window if np.linalg.norm(m.ball[i] - centre) > d["kickoff_m"] + 3.0]
        if not played or any(defends[t][lo] != defends[t][k] for t in teams):
            no(k, "nothing played before")
            continue
        near = {
            x: [i for i in played if depth(m, m.ball[i, 0], x) <= near_goal(d, "goal_side_m")]
            for x in (0.0, m.length_m)
        }
        last = {x: (found[-1] if found else -1) for x, found in near.items()}
        if max(last.values()) < 0:
            no(k, "the ball was near no goal")
            continue
        came_from = max(last, key=last.get)
        # with a camera at each end, the ball seen on the goal line between the posts was in the goal: who stands
        # at it on the centre spot, and who touched it on its way back there, no longer tell anything (30 Nov
        # match: the scorer stopped the ball rolled back to the centre and gave it to the other team)
        in_goal = cameras_agree(m) and on_goal_line(
            m, float(came_from), max(lo, max(v for x, v in last.items() if x != came_from) + 1), start, d
        )
        taker = None
        if not np.isnan(m.ball[k, 0]):
            gap = np.linalg.norm(m.players[:, k] - m.ball[k], axis=1)
            gap = np.where(np.isnan(gap), np.inf, gap)
            if gap.min() <= 2.5 and m.teams[int(np.argmin(gap))] in defends:
                taker = m.teams[int(np.argmin(gap))]
        if taker is not None and float(defends[taker][k]) != came_from and not in_goal:
            no(k, "taken by the team whose goal the ball was not near")
            continue  # the team at the ball did not just let one in: not a kick-off after a goal
        if quick and (taker is None or float(defends[taker][k]) != came_from):
            continue  # the ball stopped there for an instant by somebody else: open play
        goal_x = float(came_from)
        scoring = next(t for t in teams if defends[t][k] != goal_x)
        other = next(x for x in last if x != goal_x)
        since = max(lo, last[other] + 1)
        there = since + np.flatnonzero(m.seen(slice(since, start)))

        def sent(i):  # an attacker near the ball in the seconds before
            who, own, _ = scorer(m, i, scoring, d)
            return who is not None and not own

        net = next((i for i, x, _ in reversed(nets or []) if x == goal_x and since <= i < start), None)
        if cameras_agree(m) and not in_goal and net is None:
            # a camera stands next to that goal and never saw the ball on its line: the goalkeeper took it in front
            # of his goal, and the "kick-off" is a team keeping the ball around the centre circle (30 Nov match:
            # two such "goals", 5 and 7 s before the ball lay still near the centre spot)
            no(k, "the ball was not seen on that goal line by the camera next to it")
            continue
        got = (net, True) if net is not None else arrival(m, goal_x, since, start, d, sent)
        if got is None:
            no(k, "the ball did not get to the goal")
            continue
        seen = [i for i, x in entries if x == goal_x and since <= i < start]
        while len(seen) > 1 and seen[-1] - seen[-2] < 5 * RATE:
            seen.pop()  # in, out and in again within 5 s: one goal, when it first went in
        entry, sure = got
        if seen and net is None:
            # seen going in. Unless a shot was seen before with nothing played in between: the ball seen "going
            # in" was then found in the net, or brought out of it (or a shoe there was taken for the ball)
            played = sum(
                1
                for i in there
                if got[0] + 2 < i < seen[-1] and depth(m, m.ball[i, 0], goal_x) > d["goal_mouth_m"] + 0.7
            )
            if not (got[1] and got[0] < seen[-1] - 3 and played < RATE):
                entry, sure = seen[-1], True
        if sure and start - entry < d["kickoff_wait_s"] * RATE:
            no(k, "too soon after the ball was at the goal")
            continue  # the ball was not fetched from a net
        # after a goal the team that scored waits for the kick-off: one of its players with the ball in midfield
        # since then (GOAL_AWAY_M from that goal line, half a second) played on, there was no goal
        mine = [n for n, t in enumerate(m.teams) if t == scoring]
        span = slice(entry + int(1.5 * RATE), max(entry + int(1.5 * RATE), start - int(2 * RATE)))
        if mine and span.stop > span.start and not in_goal:
            with np.errstate(invalid="ignore"):
                gap = np.linalg.norm(m.players[mine, span] - m.ball[None, span], axis=2)
                on = (
                    (np.where(np.isnan(gap), np.inf, gap).min(axis=0) <= 1.5 * d["possession_m"])
                    & m.seen(span)
                    & (depth(m, m.ball[span, 0], goal_x) >= near_goal(d, "goal_away_m"))
                )
            if on.sum() >= 0.5 * RATE:
                no(k, "the team that would have scored played on in midfield")
                continue
        if came_back(m, goal_x, scoring, span, d):
            no(k, "play went on at that goal")
            continue
        out.append((entry, goal_x, scoring, k, sure, None, None))
        if quick:
            before = k
            if quick_ones is not None:
                quick_ones.append(k)
    return out


def _goals(
    m: Match,
    defends: dict,
    known_score: dict | None,
    d: dict,
    board: dict | None = None,
    known_goals: list | None = None,
    why: list | None = None,
    quick_ones: list | None = None,
    not_given: list | None = None,
):
    """The goals, from the surest source there is: the goal times of the match file (known.goals), then the score
    shown on the video (each change not already a known goal), else the kick-offs (each one follows a goal), else
    a ball in a goal mouth with what follows looking like a goal.
    With a camera at each end, a ball seen in a net (`netted`) with no kick-off after it is a goal only when no
    goal of the match was followed by one (these players start again from the goal), or when the match stops
    there; else the players did not give it, and it goes to `not_given` [(instant, goal x)].
    With a known final score (known.score), each team gets exactly that many: the goals found (those seen going in
    first, if too many), then the other ball entries into the goal mouth it attacks.
    Returns ([(entry instant, goal x, team, restart instant, seen, scorer name, assist name)], [entries left out],
    where the goals come from, the team of each side of the score on the video)."""
    entries = goal_entries(m, d)
    timed = [g for g in (known_goals or []) if g.t is not None]
    found = _known_goals(m, defends, entries, timed, d)
    how = ["match file"] if found else []
    owners = []
    if board:
        from_board, owners = _board_goals(m, defends, entries, board, d)
        # a change of the score close to a goal of the match file of the same team is that goal (each one once)
        known = list(found)
        for g in from_board:
            twin = next((f for f in known if f[2] == g[2] and abs(f[0] - g[0]) <= (KNOWN_GOAL_S + 15) * RATE), None)
            if twin is not None:
                known.remove(twin)
            else:
                found.append((*g, None, None))
        how.append("scoreboard")
    elif not found:
        nets = netted(m, d)
        found = _kickoff_goals(m, defends, entries, d, why, nets, quick_ones)
        if found:
            how.append("kick-offs")
        # the ball seen in a net (several cameras) with no kick-off after it. When these players kick off after
        # their goals, they did not give that one (30 Nov match, 10-6 by the owner's count: a ball in the net after
        # which the other team played on from its goal, and one stuck for 15 s in the netting above a goal, were
        # counted as goals). Unless the match stops there: nothing follows the last goal
        nets = [
            (i, x, back) for i, x, back in nets if not any(g[1] == x and g[0] - 20 * RATE <= i <= g[3] for g in found)
        ]
        if found:
            last = len(m.times) - 1 - d["kickoff_after_s"] * RATE
            if not_given is not None:
                not_given.extend((i, x) for i, x, _ in nets if i < last)
            nets = [n for n in nets if n[0] >= last]
        nets = [(i, x, _attacker(defends, i, x), back, True, None, None) for i, x, back in nets]
        if nets:
            found = sorted(found + [g for g in nets if g[2] is not None])
            how.append("net")
        if not found:
            found = [(*g, None, None) for g in _likely_goals(m, defends, entries, d)]
            how.append("ball")
    if known_score:
        out = []
        # the other goals: a ball entry followed by the ball lying in that net first, then a ball found lying in a
        # net with no entry seen before it (the goal was scored out of sight: nobody to credit), then the entries
        # after which play looks like a goal, the clearest first
        rests = net_rests(m, d)
        likely = [
            (i, x, score + (5.0 if any(g == x and 0 <= r - i <= 3 * RATE for r, g in rests) else 0.0), True)
            for i, x, score in goal_likeness(m, defends, entries, d)
        ]
        likely += [
            (r, g, 5.0, False) for r, g in rests if not any(x == g and 0 <= r - i <= 5 * RATE for i, x, *_ in likely)
        ]
        for a, _ in centre_stills(m, d):  # put on the centre spot: the last entry before it is the likelier goal
            before = [
                n for n, e in enumerate(likely) if d["kickoff_wait_s"] * RATE <= a - e[0] <= d["kickoff_after_s"] * RATE
            ]
            if before:
                n = max(before, key=lambda n: likely[n][0])
                likely[n] = (*likely[n][:2], likely[n][2] + SPOT_GOAL, likely[n][3])
        likely.sort(key=lambda e: -e[2])
        kept = {
            team: sorted((g for g in found if g[2] == team), key=lambda g: (not g[4], g[0]))[:count]
            for team, count in known_score.items()
        }
        # no two goals of a team within 20 s, nor two goals at all within GOALS_APART_S: the ball goes back to the
        # centre in between (a ball behind a goal line 7 s before a goal at the other end was a shot wide; a
        # kick-off run straight into the other goal takes 10 s or more)
        used = [(g[0], g[2]) for mine in kept.values() for g in mine]

        def free(i, team):
            return all(abs(i - u) > (20 if t == team else GOALS_APART_S) * RATE for u, t in used)

        # more ball entries than goals missing: which ones are the goals is a guess. Such a goal gets a scorer only
        # when it is a goal for sure (the ball in the net after it, or the four signs of a goal): a wrong name is
        # worse than none
        spare = {
            team: sum(1 for i, x, *_ in likely if _attacker(defends, i, x) == team and free(i, team))
            > known_score[team] - len(kept[team])
            for team in kept
        }
        for i, x, score, seen in likely:
            team = _attacker(defends, i, x)
            if score < d["goal_sure"] and spare.get(team):
                continue  # more entries than goals missing and nothing after this one looks like a goal: a goal
                #            not found is better than a goal made up
            if team in kept and len(kept[team]) < known_score[team] and free(i, team):
                sure = seen and (score >= SURE_GOAL or not spare[team])
                kept[team].append((i, x, team, _restart(m, i, d), sure, None, None))
                used.append((i, team))
        out = [g for mine in kept.values() for g in mine]
        found = out
        how.append("known score")
    kept = {g[0] for g in found}
    return (sorted(found), [e for e in entries if all(abs(e[0] - k) > 5 * RATE for k in kept)], " + ".join(how), owners)


def _assists(events: list[dict], held: list[Possession], m: Match, d: dict):
    """The team-mate who had the ball just before the scorer: the scorer got it from him at most pass_max_s after
    he let it go, and hit the ball that scored at most assist_max_s after that. Whether a pass was counted
    between them or not (30 Nov match, four assists corrected by the owner: a lay-off of 1.9 m, too short to be
    a pass; a ball finished first time, that went past a defender on its way in: "pass failed"; the last pass
    "to the scorer" kept for an assist though he had given the ball away and got it back since)."""
    for goal in [
        e
        for e in events
        if e["type"] == "goal"
        and e.get("player")
        and not e.get("own_goal")
        and not e.get("assist")
        and e.get("_kick") is not None
    ]:  # one given by the match file stays
        k, i = m.ids.index(goal["player"]), goal["_kick"]
        mine = [n for n, p in enumerate(held) if p.player == k and p.start - 3 <= i <= p.end + 3]
        if not mine or mine[-1] == 0:
            continue
        his, before = held[mine[-1]], held[mine[-1] - 1]
        if m.teams[before.player] != goal["team"] or before.player == k:
            continue  # he took it from the other team
        if any(
            e["type"] == "shot"
            and e.get("player") == m.ids[before.player]
            and abs(e["t"] - float(m.times[before.end])) <= 0.05
            for e in events
        ):
            continue  # a shot that came back to the scorer is not a pass to him
        if his.start - before.end <= d["pass_max_s"] * RATE and i - before.end <= d["assist_max_s"] * RATE:
            goal["assist"] = m.ids[before.player]


def _conceded(events: list[dict], m: Match, defends: dict, d: dict):
    """Each goal against the goalkeeper of the moment of the other team."""
    for goal in [e for e in events if e["type"] == "goal"]:
        other = next((t for t in defends if t != goal["team"]), None)
        if other is None:
            continue
        i = int(np.argmin(np.abs(m.times - goal["t"])))
        keeper = keeper_at(m, other, float(defends[other][i]), i, d)
        if keeper is not None:
            goal["keeper"] = m.ids[keeper]


STAT_KEYS = [
    "passes",
    "passes_completed",
    "shots",
    "shots_on_target",
    "goals",
    "assists",
    "interceptions",
    "saves",
    "goals_conceded",
    "touches",
    "possession_s",
]


def unknown(pid) -> bool:
    """A piece of track of a team given to nobody (fuse.unknown_paths): it has the ball, passes, shoots for its team,
    and never shows as a player."""
    from .fuse import UNKNOWN

    return isinstance(pid, str) and pid.startswith(UNKNOWN)


def _per_player(m: Match, events: list[dict], held: list[Possession]) -> dict[str, dict]:
    out = {pid: {k: 0 for k in STAT_KEYS} for pid in m.ids}
    for p in held:
        s = out[m.ids[p.player]]
        s["touches"] += p.touches
        s["possession_s"] += (p.end - p.start + 1) / RATE
    for e in events:
        if e["type"] == "goal":  # a goal may have no scorer (nobody near the ball before)
            if e.get("assist"):
                out[e["assist"]]["assists"] += 1
            if e.get("keeper"):
                out[e["keeper"]]["goals_conceded"] += 1
        if e.get("player") not in out:
            continue
        s = out[e["player"]]
        if e["type"] == "pass":
            s["passes"] += 1
            s["passes_completed"] += bool(e.get("success"))
        elif e["type"] == "shot":
            s["shots"] += 1
            s["shots_on_target"] += bool(e.get("on_target"))
        elif e["type"] == "goal":
            s["goals"] += not e.get("own_goal")
        elif e["type"] == "interception":
            s["interceptions"] += 1
        elif e["type"] == "save":
            s["saves"] += 1
    for s in out.values():
        s["possession_s"] = round(s["possession_s"], 1)
    return out


KEEPS_S = 5.0  # a team keeps the ball until the other team has it, at most this long after its last touch


def spells(m: Match, held: list[Possession]) -> list[tuple[int, int, str]]:
    """Which team has the ball, spell by spell: (first instant, last instant included, team). A team keeps the ball
    from one of its possessions until the next possession, at most KEEPS_S after its last touch (a longer hole is
    nobody's). The spells of a team in a row are one. `possession_share` is the time of each team's spells; the team
    reading (team_reading.py) reads them too."""
    out = []
    for n, p in enumerate(held):
        team = m.teams[p.player]
        if not team:
            continue
        end = held[n + 1].start if n + 1 < len(held) else p.end + 1
        last = p.start + int(min(end - p.start, p.end - p.start + 1 + KEEPS_S * RATE)) - 1
        if out and out[-1][2] == team and out[-1][1] + 1 >= p.start:
            out[-1] = (out[-1][0], max(out[-1][1], last), team)
        else:
            out.append((p.start, last, team))
    return out


def _per_team(m: Match, events: list[dict], held: list[Possession]) -> dict[str, dict]:
    """Goals, possession share (the time of each team's `spells`), passes, shots."""
    teams = sorted({t for t in m.teams if t})
    out = {
        t: {"goals": 0, "possession_share": None, "passes": 0, "passes_completed": 0, "shots": 0, "shots_on_target": 0}
        for t in teams
    }
    held_s = {t: 0.0 for t in teams}
    for first, last, team in spells(m, held):
        if team in held_s:
            held_s[team] += (last - first + 1) / RATE
    total = sum(held_s.values())
    for t in teams:
        out[t]["possession_share"] = round(held_s[t] / total, 3) if total else None
    for e in events:
        s = out.get(e.get("team"))
        if s is None:
            continue
        if e["type"] == "goal":
            s["goals"] += 1
        elif e["type"] == "pass":
            s["passes"] += 1
            s["passes_completed"] += bool(e.get("success"))
        elif e["type"] == "shot":
            s["shots"] += 1
            s["shots_on_target"] += bool(e.get("on_target"))
    return out


def read_board(run_dir: Path, config) -> dict | None:
    """The score shown on the video (scoreboard.json of `football scoreboard`), in match time; None without one."""
    from .scoreboard import load as load_board

    path = run_dir / "scoreboard.json"
    if not path.exists():
        return None
    camera = json.loads(path.read_text(encoding="utf-8")).get("camera")
    offset = next((c.offset_s or 0.0 for c in config.cameras if c.id == camera), 0.0)
    return load_board(path, offset)


def run(run_dir: Path, config) -> dict:
    """events.json from positions.csv (and players.json for the goalkeepers), pitch from the first calibration; the
    goals from the match file (known), the score shown on the video (scoreboard.json) or the kick-offs. The
    thresholds are those of the game the match file says (formats.py: five-a-side when it says nothing)."""
    from .formats import of as game_of
    from .pitch import Calibration

    camera = config.cameras[0]
    calib = Calibration.load(camera.calibration or Path(config.path).parent / "calib" / f"{camera.id}.json")
    m = load(run_dir, calib.length_m, calib.width_m, calib.goal_width_m)
    game = game_of(config, calib.goal_width_m)
    found = find(
        m,
        config.known.score,
        game.event_definitions(DEFINITIONS),
        board=read_board(run_dir, config),
        known_goals=config.known.goals,
        corrections=config.known.corrections,
    )
    if game.public():
        found["game"] = game.public()
    # what these actions were made with: tells later whether they still match the match file (see app.stages)
    from .config import known_marks

    found["check"]["known"] = known_marks(config.known)
    names = dict(zip(m.ids, m.names))
    for e in found["events"]:  # names, for the people reading the file
        if names.get(e.get("player")):
            e["name"] = names[e["player"]]
    path = run_dir / "events.json"
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    part.replace(path)
    found["path"] = path
    return found
