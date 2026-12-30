"""Who is who over the whole match: every piece of track to one of the players of the match file, all at once
(second half of step `identify`).

`identify.cluster` joins the pieces group by group, the surest first. It finds what each player looks like, but a
wrong piece in a group keeps the right ones out (seen at the same time, or too far to run), and what it is not sure
of is left out: on a 54-minute match, 18 % of the track time went to nobody, and a quarter of the moments named by
the owner, once hidden, were not found again. So its groups are only the starting point here:

- the players are known: as many per team as the match file says, each with a look (the pieces the owner named,
  else the pieces `cluster` joined);
- the pieces are taken in time order. Each goes to a player who is free then (none of his pieces seen at that
  time) and who can have run there from where he was last seen: it costs less the more it looks like him, the
  clearer it was seen; or it goes to nobody (somebody who is not a player, a second box on someone), which costs
  more the longer the piece is: ten players are on the pitch, a box followed for a minute is one of them;
- many line-ups are followed at once (a beam): the one putting a piece on the wrong player pays for it on the
  pieces that follow, which then look like nobody free, and the right one overtakes it. The cheapest line-up at
  the end of the match wins;
- then each player's look is measured again on the pieces he got, and the line-up is made again;
- last, the pieces still given to nobody go to the only player they can be (`complete`): the one player of their
  team seen nowhere then.

"Can have run there" is judged on where a piece starts and where the one before ended. Tracks die and are born
where players hide each other, where the boxes are the least sure. So two junctions are let through whatever the
pitch says: a piece born in the image inside the last box of one that just died (`touching`: the same box going
on, smaller), and two pieces seen at once for a few seconds that were on the same player at some moment (`joins`:
the first is cut there).

A team is a clue too, not a wall: a bib seen orange over a red shirt goes to the player it looks like, for a price.
On a pitch where goalkeepers stay in goal, a goalkeeper found by his own colour or by the goal he keeps is a side of
his own (whoever is in goal): only the pieces found keeping goal are him, never an outfield piece, never one far
from both goals that the owner gave his team.
A camera that follows play hardly shows the goalkeepers: left free, a goalkeeper took the substitutes sitting by
the touch line and outfield players' pieces (the 4K test match: both goalkeepers' average places 30 m out).
What the owner said in names.yaml always holds: a named piece is that player.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from .identify import (
    CAP,
    CLUES,
    GAP_COST,
    MAX_GAP_S,
    MIN_LOOKS,
    NEAR_M,
    OVERLAP_S,
    PACE,
    REACH_M,
    SCALES,
    SPEED,
    Piece,
    Player,
    overlap,
    prototype,
)

BEAM = 2000  # line-ups followed at once
ROUNDS = 3  # line-up, looks measured again, line-up...
NEUTRAL = 2.8  # look_cost between a piece and a player: below, rather him (about 1 for himself); above,
#                       rather someone else (4 or more for a teammate). Measured on the 23 Nov match: one player
#                       against himself 90 % below 3, two teammates 90 % above 2.5 to 3
LOOK = 1.0  # weight of the look against the way to run
CLEAR_LOOKS = 8.0  # a piece seen clearly this many times weighs 1; from half as much (hardly seen: the look of
CLEAR_MAX = 3.0  # 3 crops is noisy) to CLEAR_MAX times as much (seen all along)
UNLIKE_MAX = 2.5  # ...but no further above NEUTRAL than this: a player can take a jacket off (23 Nov match: one
#                       did), a piece unlike everybody is still the one player missing then
NEW_LOOK = 0.5  # a player nobody has seen yet: any clear piece is a little less likely his than not
TEAM_COST = 2.5  # a piece of the other team's colour: possible (a bib seen orange over a red shirt, all match
#                       long on 23 Nov), for this price
SKIP_BASE = 1.0  # a piece given to nobody costs this...
SKIP_PER_S = 0.5  # ...plus this per second seen...
SKIP_MAX_S = 60.0  # ...up to this long
OUTFIT_S = 30.0  # a second outfit: this much of a player's pieces, seen clearly, that look like no player (him
OUTFIT_LOOKS = 10  # included) but like each other; then pieces may look like either of his outfits
NAMED_SKIP = 60.0  # a piece the owner named, left out (it is seen at the same time as another piece of that name)
TELEPORT = 20.0  # a piece the owner named, too far to have run to: the owner is right, the positions are not
NAMED_WEIGHT = 5  # the look of a player: his pieces that look like him, the named ones counting this many times
TELL_MIN = 1.0  # a clue counts for a team when its players are this far apart on it (see telling_clues)
TRIM_S = 1.0  # the end of a piece can be wrong (its box slides onto someone else as the track dies, two tracks
TRIM_BASE = 1.0  # hold one player for an instant): a piece may follow another as if up to this much of that end
TRIM_PER_S = 2.0  # had not been seen, for this price (and this per second); the end is then cut off
JOIN_CUT_S = 4.0  # ...or for longer, up to this long, when the two pieces were on the same player at some moment
JOIN_M = 1.5  # while both were seen (this close: two boxes on him, then the first went on with someone
#                       crossing): the first stops there and the second starts there, for the same price
TOUCH_S = 0.5  # a piece born in the image where another one just died (this long before or after, its first
TOUCH_SHARE = 0.5  # box covering this share of the smaller of the two): the same box going on, smaller or larger
TOUCH_COST = 0.5  # (the player half hidden). It can follow it wherever the pitch puts it, for this price
FILL_MIN_S = 1.0  # a piece left out, seen this long at least, is the one player it can be (see `complete`)...
SHADOW_M = 1.2  # ...unless it is a second box on a player already there: this close to him...
SHADOW_SHARE = 0.5  # ...this share of the time they are both seen


@dataclass
class Looks:
    """The looks of several pieces or players as arrays, one row each (see identify.Piece.looks)."""

    values: dict = field(default_factory=dict)
    valid: dict = field(default_factory=dict)

    @classmethod
    def of(cls, looks: list[dict]) -> "Looks":
        out = cls()
        for name in SCALES:
            size = 128 if name == "hist" else 1 if name == "height" else 3
            out.values[name] = np.zeros((len(looks), size))
            out.valid[name] = np.zeros(len(looks), bool)
            for k, look in enumerate(looks):
                value = look.get(name)
                if value is not None:
                    out.values[name][k] = np.ravel(value)
                    out.valid[name][k] = True
        return out

    def known(self) -> np.ndarray:
        return np.any([self.valid[name] for name in SCALES], axis=0)


def clue_costs(a: Looks, b: Looks, name: str) -> np.ndarray:
    """One clue of each row of a against each row of b: 0 the same, 1 a typical gap, CAP at most."""
    from .teams import WEIGHTS

    x, y = a.values[name], b.values[name]
    if name == "hist":
        d = 1 - np.sqrt(x) @ np.sqrt(y).T
    elif name == "height":
        d = np.abs(x[:, None, 0] - y[None, :, 0])
    else:
        d = np.linalg.norm((x[:, None] - y[None]) * WEIGHTS, axis=2)
    return np.minimum((d / SCALES[name]) ** 2, CAP)


def look_costs(a: Looks, b: Looks, telling: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """identify.look_cost of each row of a against each row of b: about 1 for one player, 4 or more for two
    teammates; NEUTRAL where nothing can be compared. `telling[clue]` = per row of b, whether that clue counts
    for it (see `telling_clues`)."""
    total = np.zeros((len(a.valid["hist"]), len(b.valid["hist"])))
    weight = np.zeros_like(total)
    for name in SCALES:
        both = a.valid[name][:, None] & b.valid[name][None, :]
        if telling is not None:
            both = both & telling[name][None, :]
        total += np.where(both, CLUES[name] * clue_costs(a, b, name), 0.0)
        weight += both * CLUES[name]
    return np.where(weight > 0, total / np.maximum(weight, 1e-9), NEUTRAL)


def telling_clues(models: Looks, sides: list) -> dict[str, np.ndarray]:
    """Per clue, the players (rows of `models`) it counts for: a clue all the players of a team share tells none
    of them apart and only adds noise. A team in bibs: every torso is the bib, read a little differently on every
    crop (23 Nov match: one player against himself 2.4 on that clue, more than two teammates on most others; two
    players differing by their shoes only were taken for each other). `sides[i]` = the team of player i. A clue
    counts for a team when its players are TELL_MIN apart on it, on average over the pairs (3 players at least)."""
    out = {name: np.ones(len(sides), bool) for name in SCALES}
    for side in set(sides):
        mine = np.array([k for k, s in enumerate(sides) if s == side])
        for name in SCALES:
            known = mine[models.valid[name][mine]]
            if len(known) < 3:
                continue
            part = Looks(
                {n: v[known] for n, v in models.values.items()}, {n: v[known] for n, v in models.valid.items()}
            )
            costs = clue_costs(part, part, name)[np.triu_indices(len(known), 1)]
            if costs.mean() < TELL_MIN:
                out[name][mine] = False
    return out


def ways(gap: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A piece starting `gap` seconds after another one ended, `dist` metres from there: what it costs to be the
    same player, and whether it can be (as identify.motion_costs, but the end of the first piece may be cut:
    TRIM_S)."""
    ahead = np.maximum(gap, 0.0)
    late = np.maximum((dist - REACH_M) / SPEED, 0.0) - gap  # seconds missing to have run there (or seen at once)
    cut = np.maximum(late - np.where(dist <= REACH_M, OVERLAP_S, 0.0), 0.0)
    cost = (
        np.minimum((dist / (NEAR_M + PACE * (ahead + cut))) ** 2, CAP)
        + GAP_COST * np.minimum(ahead, MAX_GAP_S)
        + np.where(cut > 0, TRIM_BASE + TRIM_PER_S * cut, 0.0)
    )
    return cost, cut <= TRIM_S


def junction(a: Piece, b: Piece) -> tuple[float, float] | None:
    """Two pieces seen at once for a while, b born after a: how close they come during that time, and when
    (metres, seconds). None when they are never seen at once, or without their ways (Piece.path)."""
    lo, hi = b.start_t, min(a.end_t, b.end_t)
    if a.path is None or b.path is None or len(a.path) < 2 or len(b.path) < 2 or hi < lo or a.start_t > lo:
        return None
    inside = [path[(path[:, 0] > lo) & (path[:, 0] < hi), 0] for path in (a.path, b.path)]
    times = np.unique(np.r_[lo, hi, inside[0], inside[1]])
    apart = np.hypot(
        np.interp(times, a.path[:, 0], a.path[:, 1]) - np.interp(times, b.path[:, 0], b.path[:, 1]),
        np.interp(times, a.path[:, 0], a.path[:, 2]) - np.interp(times, b.path[:, 0], b.path[:, 2]),
    )
    k = int(np.argmin(apart))
    return float(apart[k]), float(times[k])


def joins(pieces: list[Piece], start: np.ndarray, end: np.ndarray) -> list[tuple]:
    """Per piece (in time order), the pieces it can follow although they are still seen when it starts, for longer
    than `ways` lets by: (their indices, what it costs). A track rarely dies where its player is last seen: two
    players cross, a new track is born on the one behind and the old box goes on with the other for a second or
    three (or the new one is born on someone else and comes to him). Its end is then far from where the new track
    starts, and that track could not be its player's any more (23 Nov match: 21 s of a player left to nobody that
    way, two scraps of track given to him instead). What tells is whether the two tracks were on the same player
    at some moment while both were seen (JOIN_M): there the first one stops and the second one starts."""
    out = []
    for c in range(len(pieces)):
        lasts = end[:c] - start[c] - OVERLAP_S  # how long both are seen: what would be cut
        who = np.flatnonzero((lasts > 0) & (lasts <= JOIN_CUT_S))
        keep, price = [], []
        for a in who:
            met = junction(pieces[a], pieces[c])
            if met is not None and met[0] <= JOIN_M:
                keep.append(a)
                price.append(min((met[0] / NEAR_M) ** 2, CAP) + TRIM_BASE + TRIM_PER_S * lasts[a])
        out.append((np.array(keep, int), np.array(price, float)))
    return out


def covered(a: np.ndarray, b: np.ndarray) -> float:
    """Share of the smaller of two boxes (x1, y1, x2, y2) that the other one covers."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    least = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return float(width * height / least) if width > 0 and height > 0 and least > 0 else 0.0


def touching(pieces: list[Piece], start: np.ndarray, end: np.ndarray) -> list[np.ndarray]:
    """Per piece (in time order), the pieces it carries on in the image: they end within TOUCH_S of its start and
    their last box covers its first one (TOUCH_SHARE), or the other way round. A track dies when its player goes
    half behind someone: the box left is the top of his body, too unlike the whole one for the tracker, and a
    new track is born on it. On the pitch that half box stands metres further than he does (its bottom is his
    waist, and it is as tall, in metres, as a whole player seen further away): too far to have run, the new track
    could not be his (23 Nov match: 21 s of a player left to nobody, born inside the last box of his own track).
    In the image nothing moved: the same box went on."""
    out = []
    for c in range(len(pieces)):
        mine = pieces[c].boxes
        who = np.flatnonzero(np.abs(end[:c] - start[c]) <= TOUCH_S) if mine is not None else []
        out.append(
            np.array(
                [a for a in who if pieces[a].boxes is not None and covered(pieces[a].boxes[1], mine[0]) >= TOUCH_SHARE],
                int,
            )
        )
    return out


def assign(
    pieces: list[Piece], costs: np.ndarray, skip: np.ndarray, named: np.ndarray | None = None, beam: int = BEAM
) -> np.ndarray:
    """The cheapest line-up: for each piece (in time order) the index of its player, -1 for nobody.
    costs[p, i] = what it costs to say piece p is player i, apart from the way to run (inf: never; below zero:
    it looks like him); skip[p] = what it costs to give it to nobody; named[p] = the player the owner named it
    (-1: none): then a piece out of his reach still goes to him (TELEPORT)."""
    count, players = costs.shape
    if not count:
        return np.zeros(0, int)
    named = np.full(count, -1) if named is None else named
    start = np.array([p.start_t for p in pieces])
    end = np.array([p.end_t for p in pieces])
    sxy = np.array([p.start_xy for p in pieces], float).reshape(-1, 2)
    exy = np.array([p.end_xy for p in pieces], float).reshape(-1, 2)
    rng = np.random.default_rng(0)
    salt = rng.integers(1, 2**62, size=players, dtype=np.uint64) | np.uint64(1)
    last = np.full((1, players), -1)  # per line-up, the last piece of each player
    total = np.zeros(1)
    mark = np.zeros(1, np.uint64)  # a number per line-up state: two line-ups in the same state are one
    parents, choices = [], []
    joined, carried = joins(pieces, start, end), touching(pieces, start, end)
    for c in range(count):
        way, possible = ways(start[c] - end, np.linalg.norm(sxy[c] - exy, axis=1))
        over = end <= start[c] + OVERLAP_S + TRIM_S  # ended by then, or nearly
        who, price = joined[c]
        if len(who):  # still seen, but at the same place when this one starts: their end can be cut
            better = ~(possible[who] & over[who]) | (price < way[who])
            way[who[better]], possible[who[better]], over[who[better]] = price[better], True, True
        who = carried[c]
        if len(who):  # the same box going on in the image, wherever the pitch puts it
            way[who] = np.where(possible[who] & over[who], np.minimum(way[who], TOUCH_COST), TOUCH_COST)
            possible[who], over[who] = True, True
        seen = last >= 0
        step = np.where(seen, way[last], 0.0)
        reach = np.where(seen, possible[last], True)
        free = np.where(seen, over[last], True)
        if named[c] >= 0:  # the owner's word: reachable or not
            step[:, named[c]] = np.where(reach[:, named[c]], step[:, named[c]], TELEPORT)
            reach[:, named[c]] = True
        step = np.where(reach & free, step + costs[c][None, :], np.inf)
        options = np.concatenate([total[:, None] + step, (total + skip[c])[:, None]], axis=1)
        flat = options.ravel()
        keep = min(len(flat), 4 * beam)
        order = np.argpartition(flat, keep - 1)[:keep] if keep < len(flat) else np.arange(len(flat))
        order = order[np.isfinite(flat[order])]
        order = order[np.argsort(flat[order], kind="stable")]
        b, i = order // (players + 1), order % (players + 1)
        moved = i < players
        column = np.minimum(i, players - 1)
        with np.errstate(over="ignore"):
            jump = (np.uint64(c + 1) - (last[b, column] + 1).astype(np.uint64)) * salt[column]
            new_mark = np.where(moved, mark[b] + jump, mark[b])
        _, first = np.unique(new_mark, return_index=True)
        first = np.sort(first)[:beam]
        b, i, moved = b[first], i[first], moved[first]
        total = flat[order[first]]
        mark = new_mark[first]
        last = last[b].copy()
        rows = np.flatnonzero(moved)
        last[rows, i[rows]] = c
        parents.append(b.astype(np.int32))
        choices.append(np.where(moved, i, -1).astype(np.int16))
    out = np.full(count, -1)
    at = int(np.argmin(total))
    for c in range(count - 1, -1, -1):
        out[c] = choices[c][at]
        at = int(parents[c][at])
    return out


def skip_costs(pieces: list[Piece]) -> np.ndarray:
    return np.array([SKIP_BASE + SKIP_PER_S * min(p.seen_s, SKIP_MAX_S) for p in pieces])


def clearness(pieces: list[Piece]) -> np.ndarray:
    """How much the look of each piece weighs: the more clear views, the more."""
    looks = np.array([p.looks.get("n", 0) for p in pieces], float)
    return np.clip(looks / CLEAR_LOOKS, 0.5, CLEAR_MAX)


def keeps_goal(player: Player) -> bool:
    """A goalkeeper of a colour of his own, or of the goal he keeps (teams.keepers_by_end, keepers_in_goal)."""
    return player.role == "goalkeeper" and player.group.endswith("-goalkeeper")


def from_goal(piece: Piece, length_m: float) -> float:
    """How far a piece stands from the nearer goal line, as a rule (metres): the median of its path."""
    x = (
        piece.path[:, 1]
        if piece.path is not None and len(piece.path)
        else np.array([piece.start_xy[0], piece.end_xy[0]])
    )
    return float(np.median(np.minimum(np.abs(x), np.abs(length_m - x))))


def model_of(pieces: list[Piece], named: list[Piece]) -> dict:
    """A player's look: his pieces, the ones the owner named counting more."""
    return prototype(list(pieces) + list(named) * (NAMED_WEIGHT - 1))


def lineup(
    pieces: list[Piece],
    players: list[Player],
    named: dict[str, list[Piece]] | None = None,
    refused: dict[int, set] | None = None,
    forced: dict[int, str] | None = None,
    rounds: int = ROUNDS,
    beam: int = BEAM,
    length_m: float | None = None,
    keeper_reach_m: float | None = None,
) -> tuple[list[Player], list[Piece]]:
    """Every piece to one of `players` (found by identify.identify: their id, team, name and first pieces), or to
    nobody. `named` = name -> pieces the owner named; `refused` = id(piece) -> names it must not get; `forced` =
    id(piece) -> team the owner gave it. `keeper_reach_m` (with the pitch's `length_m`): a piece standing further
    than this from both goal lines is no goalkeeper, unless teams.py found him there (None: no such rule, a small
    pitch). Returns the players with their pieces, and the pieces left out."""
    named, refused, forced = named or {}, refused or {}, forced or {}
    if not players or not pieces:
        return players, [p for p in pieces if all(p is not q for pl in players for q in pl.pieces)]
    pieces = sorted(pieces, key=lambda p: (p.start_t, p.end_t))
    index = {id(p): k for k, p in enumerate(pieces)}
    said = np.full(len(pieces), -1)
    for i, player in enumerate(players):
        kept = []
        for piece in sorted(named.get(player.name, []) if player.name else [], key=lambda p: -p.seen_s):
            if id(piece) in index and not any(overlap(piece, q) for q in kept):  # two at once: the longest
                kept.append(piece)
                said[index[id(piece)]] = i
    theirs = [[pieces[k] for k in np.flatnonzero(said == i)] for i in range(len(players))]
    piece_looks = Looks.of([p.looks for p in pieces])
    weight = clearness(pieces)
    fixed = np.zeros((len(pieces), len(players)))
    teams = {player.team for player in players if player.team}
    # on a pitch where goalkeepers stay in goal (`keeper_reach_m` given) a goalkeeper is a side of his own: only the
    # pieces teams.py found keeping goal; elsewhere (five-a-side) his team's pieces may be him too
    keepers = {player.group for player in players if keeps_goal(player)} if keeper_reach_m is not None else set()
    # the side of a piece: the team the owner gave it, else its goalkeeper's colour, else its team, else its colour
    # group (a colour of no team)
    side = np.array(
        [
            forced.get(id(p)) or (p.group if p.group in keepers else p.team if p.team in teams else p.group)
            for p in pieces
        ],
        dtype=object,
    )
    given = np.array([id(p) in forced for p in pieces])
    far = (
        np.array([from_goal(p, length_m) > keeper_reach_m for p in pieces])
        if keeper_reach_m is not None and length_m
        else np.zeros(len(pieces), bool)
    )
    for i, player in enumerate(players):
        own = player.group in keepers
        other = side != (player.group if own else (player.team or player.group))
        fixed[:, i] = np.where(other, np.where(given, np.inf, TEAM_COST), 0.0)
        if own:  # no outfield piece, nor one far from both goals; one the owner gave his team may be him
            fixed[:, i] = np.where(other & ~(given & (side == player.team)), np.inf, fixed[:, i])
            fixed[far & other, i] = np.inf  # (teams.py found him that far out, alone at the back: it is him)
        if player.name:
            fixed[np.array([player.name in refused.get(id(p), ()) for p in pieces]), i] = np.inf
    skip = skip_costs(pieces)
    for k in np.flatnonzero(said >= 0):
        fixed[k] = np.inf
        fixed[k, said[k]] = 0.0
        skip[k] = NAMED_SKIP
    groups = [list(player.pieces) for player in players]
    choice = np.full(len(pieces), -1)
    for turn in range(max(1, rounds)):
        # first the owner's word alone when it shows the player clearly, else what `identify` joined
        clear = [turn == 0 and any(p.looks.get("n", 0) >= MIN_LOOKS for p in theirs[i]) for i in range(len(players))]
        models = [model_of([] if clear[i] else groups[i], theirs[i]) for i in range(len(players))]
        table = Looks.of(models)
        telling = telling_clues(table, [player.team or player.group for player in players])
        unlike = look_costs(piece_looks, table, telling)
        if turn:  # a second outfit, found on the pieces of the line-up before
            for i, outfit in enumerate(second_outfits(pieces, choice, unlike, piece_looks)):
                if outfit is not None:
                    one = {name: flags[i : i + 1] for name, flags in telling.items()}
                    unlike[:, i] = np.minimum(unlike[:, i], look_costs(piece_looks, Looks.of([outfit]), one)[:, 0])
        look = LOOK * weight[:, None] * np.minimum(unlike - NEUTRAL, UNLIKE_MAX)
        look[:, ~table.known()] = np.where(piece_looks.known(), NEW_LOOK, 0.0)[:, None]
        costs = np.where(said[:, None] >= 0, fixed, fixed + look)
        choice = assign(pieces, costs, skip, said, beam)
        sure = (unlike[np.arange(len(pieces)), np.maximum(choice, 0)] <= NEUTRAL) | (said >= 0)
        groups = [[pieces[k] for k in np.flatnonzero((choice == i) & sure)] for i in range(len(players))]
    sides = [player.group if player.group in keepers else (player.team or player.group) for player in players]
    mine = np.array([[s == own for own in sides] for s in side], bool)
    choice = complete(pieces, choice, np.isfinite(fixed), mine.reshape(len(pieces), len(players)), unlike)
    out = []
    rate = frame_rate(pieces)
    for i, player in enumerate(players):
        mine = []
        for piece in (pieces[k] for k in np.flatnonzero(choice == i)):
            if mine and piece.start_t < mine[-1].end_t:
                # seen at once for a while: the first stops and the second starts where they are on the same player
                # (see `joins`), else where the second is born
                met = junction(mine[-1], piece)
                at = min(met[1], piece.end_t) if met is not None and met[0] <= JOIN_M else piece.start_t
                until = min(mine[-1].last_frame, int(round(at * rate)) - 1)
                mine[-1] = replace(
                    mine[-1],
                    last_frame=max(until, mine[-1].first_frame),
                    end_t=at,
                    seen_s=max(at - mine[-1].start_t, 0.0),
                )
                if at > piece.start_t:
                    first = min(max(int(round(at * rate)), piece.first_frame), piece.last_frame)
                    piece = replace(piece, first_frame=first, start_t=at, seen_s=max(piece.end_t - at, 0.0))
            mine.append(piece)
        out.append(Player(player.id, player.group, player.team, player.role, mine, player.name))
    return out, [pieces[k] for k in np.flatnonzero(choice < 0)]


def shadow(piece: Piece, others: list[Piece]) -> bool:
    """A second box on somebody already there: the piece goes along one of `others` (SHADOW_M) for SHADOW_SHARE
    of the time they are both seen. Without the ways of the pieces (Piece.path), nothing can be said: no."""
    if piece.path is None or len(piece.path) < 2:
        return False
    for other in others:
        if other.path is None or len(other.path) < 2:
            continue
        both = (piece.path[:, 0] >= other.path[0, 0]) & (piece.path[:, 0] <= other.path[-1, 0])
        if both.sum() < 2:
            continue
        t = piece.path[both, 0]
        there = np.c_[
            np.interp(t, other.path[:, 0], other.path[:, 1]), np.interp(t, other.path[:, 0], other.path[:, 2])
        ]
        close = np.linalg.norm(piece.path[both, 1:3] - there, axis=1) <= SHADOW_M
        if close.sum() >= SHADOW_SHARE * len(piece.path):
            return True
    return False


def complete(
    pieces: list[Piece], choice: np.ndarray, allowed: np.ndarray, mine: np.ndarray, unlike: np.ndarray | None = None
) -> np.ndarray:
    """The pieces the line-up left out that can only be one player. The players are a closed world: when every
    player of a team but one is seen elsewhere on the pitch, a box followed in that team's colours is the one
    missing, whatever he looks like then (23 Nov match: a player in a white T-shirt once his jacket was off was
    left out on 3 of the 9 actions the owner found wrong, each of them given to the nearest player with a name).
    `pieces` in time order, `choice` the line-up (-1: nobody), `allowed[p, i]` = piece p may be player i (the owner
    did not say otherwise), `mine[p, i]` = it wears his team's colours, `unlike[p, i]` = how unlike him it looks.
    A piece goes to a player when he is the only one of its team who is seen nowhere then and can have run there
    and on to his next piece; a player of the other team it looks like (below NEUTRAL), free too, comes first
    (a bib seen in the wrong colour). Not a second box on someone already placed (`shadow`). The longest first,
    again and again: a piece given leaves one candidate less to the others."""
    choice = choice.copy()
    count, players = allowed.shape
    start = np.array([p.start_t for p in pieces])
    end = np.array([p.end_t for p in pieces])
    sxy = np.array([p.start_xy for p in pieces], float).reshape(-1, 2)
    exy = np.array([p.end_xy for p in pieces], float).reshape(-1, 2)
    todo = [
        c
        for c in np.argsort([-p.seen_s for p in pieces], kind="stable")
        if choice[c] < 0 and pieces[c].seen_s >= FILL_MIN_S and allowed[c].any()
    ]

    def follows(a: int, b: int) -> bool:
        """Piece b starts while a is still seen, where a is then: the end of a can be cut there (see `joins`)."""
        lasts = end[a] - start[b] - OVERLAP_S
        if not (start[a] <= start[b] and 0 < lasts <= JOIN_CUT_S):
            return False
        met = junction(pieces[a], pieces[b])
        return met is not None and met[0] <= JOIN_M

    def carries(a: int, b: int) -> bool:
        """Piece b is born in the image where a just died: the same box going on (see `touching`)."""
        return (
            abs(end[a] - start[b]) <= TOUCH_S
            and pieces[a].boxes is not None
            and pieces[b].boxes is not None
            and covered(pieces[a].boxes[1], pieces[b].boxes[0]) >= TOUCH_SHARE
        )

    def can_be(c: int, i: int) -> bool:
        his = np.flatnonzero(choice == i)
        if not len(his):
            return True
        lap = OVERLAP_S + TRIM_S  # the end of a piece may be wrong for that long (it is then cut, as in `lineup`)
        for k in his[(start[his] < end[c] - lap) & (start[c] < end[his] - lap)]:
            if not (follows(k, c) if start[k] <= start[c] else follows(c, k)):
                return False  # seen elsewhere at that time
        before, after = his[start[his] <= start[c]], his[start[his] > start[c]]
        links = [(before[np.argmax(end[before])], c)] if len(before) else []
        links += [(c, after[np.argmin(start[after])])] if len(after) else []
        for a, b in links:
            if not (
                ways(np.array([start[b] - end[a]]), np.array([np.linalg.norm(sxy[b] - exy[a])]))[1][0]
                or follows(a, b)
                or carries(a, b)
            ):
                return False  # too far to have run
        return True

    changed = True
    while changed and todo:
        changed = False
        for c in list(todo):
            free = [i for i in range(players) if allowed[c, i] and can_be(c, i)]
            team = [i for i in free if mine[c, i]]
            alike = [i for i in free if not mine[c, i] and unlike is not None and unlike[c, i] <= NEUTRAL]
            who = None
            if len(alike) == 1 and len(team) != 1:
                who = alike[0]
            elif len(team) == 1 and not alike:
                who = team[0]
            if who is None:
                continue
            placed = [pieces[k] for k in np.flatnonzero((choice >= 0) & (start < end[c]) & (end > start[c]))]
            todo.remove(c)
            if shadow(pieces[c], placed):
                continue
            choice[c] = who
            changed = True
    return choice


def second_outfits(pieces: list[Piece], choice: np.ndarray, unlike: np.ndarray, looks: Looks) -> list[dict | None]:
    """Per player, the look of a second outfit (a jacket taken off, a bib put on), or None: the pieces he got that
    were seen clearly and look like nobody, when they make OUTFIT_S together and most of them look like each other.
    `unlike[p, i]` = how unlike piece p is from player i's first look."""
    out = []
    clear = np.array([p.looks.get("n", 0) >= OUTFIT_LOOKS for p in pieces])
    nobody = unlike.min(axis=1) > NEUTRAL
    for i in range(unlike.shape[1]):
        odd = np.flatnonzero((choice == i) & clear & nobody)
        outfit = None
        if len(odd) and sum(pieces[k].seen_s for k in odd) >= OUTFIT_S:
            outfit = prototype([pieces[k] for k in odd])
            alike = look_costs(Looks.of([pieces[k].looks for k in odd]), Looks.of([outfit]))[:, 0] <= NEUTRAL
            kept = [pieces[k] for k, ok in zip(odd, alike) if ok]
            outfit = prototype(kept) if sum(p.seen_s for p in kept) >= OUTFIT_S else None
        out.append(outfit)
    return out


def frame_rate(pieces: list[Piece]) -> float:
    """Frames per second of the video, from the longest piece."""
    longest = max(pieces, key=lambda p: p.seen_s)
    if longest.seen_s <= 0:
        return 25.0
    return max((longest.last_frame - longest.first_frame) / longest.seen_s, 1.0)
