"""What depends on how many play, and on which pitch: said once, here.

Football is analysed from five-a-side to eleven-a-side. The match file says how many players each team has ON THE
PITCH (`match.players_per_side`, 5 to 11, goalkeeper included: `teams[].size` is the squad, substitutes included)
and whether there is a referee (`match.referee`). Every step asks `formats.of(config, goal width)` for what
changes with them, instead of holding its own constants:

- the squad a team is taken to have when the match file gives neither its size nor all its names;
- the kind of pitch (small, reduced, full-size): the marks offered at calibration, the usual size and goal width,
  and who is set aside around the pitch (the public behind a goal line, a goalkeeper's colour far from the goals);
- the thresholds of the actions that change with the scale of the game, and where a goalkeeper stands;
- whether somebody is set aside as the referee.

A match file that does not say the number of players is analysed exactly as before this module existed: five a
side, on a full-size pitch when its goals are 7 m wide or more, which then changes the marks and who is set aside
around the pitch, not the thresholds of the actions.

Only five-a-side on a small pitch and eleven-a-side on a full-size one were measured on videos. The reduced pitch
(its marks, its thresholds) and the thresholds of a full-size pitch are set by proportion: to check on the first
match of each kind.
"""

from dataclasses import dataclass

MIN_PLAYERS, MAX_PLAYERS = 5, 11
DEFAULT_PLAYERS = 5  # a match file that does not say: five-a-side, as always before
FULL_GOAL_M = 7.0  # goals this wide or more: a full-size pitch, whatever the number of players
SMALL, REDUCED, FULL = "small", "reduced", "full"


@dataclass(frozen=True)
class Area:
    """A rectangle marked in front of each goal."""

    name: str  # as in the names of its marks and lines: "<side> <name>, top corner"
    depth_m: float  # from the goal line
    beyond_m: float  # past each post, along the goal line


@dataclass(frozen=True)
class PitchKind:
    """A kind of pitch: what is marked on it, how big it usually is, and the distances of the game played on it."""

    name: str
    size: tuple[float, float, float]  # usual length, width and goal width (m): the map before anything
    #                                             is known, and where the search for an unknown size starts
    areas: tuple[Area, ...] = ()  # marked in front of each goal
    spot: tuple[str, float] | None = None  # the penalty spot: its name, how far from the goal line
    circle: tuple[str, float] | None = None  # the centre circle, when its ends are marks: its name, its radius
    arc: bool = False  # an arc on the first area, of the circle's radius around the spot
    circle_drawn_m: float = 3.0  # the centre circle drawn on the map (a small pitch: not a mark)
    # who is set aside around the pitch (teams.py)
    open_ends: bool = False  # open behind the goal lines: somebody standing there, away from
    #                                             the goal, is the public (a small pitch has walls or nets)
    keeper_beside_m: float = 0.0  # ...this far past a post at least (nearer: the goalkeeper)
    keeper_reach: float | None = None  # a goalkeeper's colour seen further than this share of the length
    #                                             from both goal lines is somebody else (None: no such rule)
    assistants_m: float | None = None  # an assistant referee runs along each long side, in the referee's shirt,
    #                                             within this of it as the pitch is measured (None: no assistants)
    # the scale of the game: what `events` and `stats` take instead of their five-a-side values
    goal_zone_m: tuple[float, float] | None = None  # where a goalkeeper stands: depth, width around the goal
    keeping_m: tuple[float, float] | None = None  # where only who keeps goal stays twenty seconds: the stats'
    #                                                  time in goal (defenders stay that long in a penalty area)
    # the players far away are small in the picture: RF-DETR looks at it in this many tiles, columns and rows
    # (detect.py; None: the whole picture at once, as on a small pitch, where nobody is far)
    tiles: tuple[int, int] | None = None
    events: tuple[tuple[str, float], ...] = ()  # thresholds of the actions (events.DEFINITIONS)

    @property
    def marked(self) -> bool:
        """Has it marks of its own, beyond the corners, the posts and the halfway line of every pitch?"""
        return bool(self.areas or self.spot or self.circle)


PITCHES = {
    # five- and six-a-side, indoor or on a small outdoor pitch: walls or nets all around, goals of about 3 m. Its
    # own marks (a D in front of each goal) differ from one venue to the next: none is offered
    SMALL: PitchKind(SMALL, (30.0, 18.0, 3.0)),
    # seven- to nine-a-side, across half a full-size pitch (the French "foot à 8": goals 6 m wide, a penalty area
    # 13 m deep reaching 10 m past each post, the spot at 9 m, a centre circle of 6 m). Not seen on a video yet
    REDUCED: PitchKind(
        REDUCED,
        (60.0, 45.0, 6.0),
        areas=(Area("13 m area", 13.0, 10.0),),
        spot=("9 m spot", 9.0),
        circle=("centre circle (6 m)", 6.0),
        circle_drawn_m=6.0,
        open_ends=True,
        keeper_beside_m=4.0,
        keeper_reach=1 / 3,
        goal_zone_m=(13.0, 26.0),
        keeping_m=(4.0, 12.0),
        events=(
            ("shot_max_m", 28.0),
            ("shot_wide_m", 3.0),
            ("shot_close_m", 10.0),
            ("shot_end_m", 10.0),
            ("save_zone_m", 7.0),
            ("goal_area_m", 4.0),
            ("goal_area_side_m", 4.0),
            ("goal_side_m", 13.0),
            ("goal_away_m", 20.0),
            ("goal_back_m", 6.0),
        ),
    ),
    # ten- and eleven-a-side: the laws of the game place the marks whatever the size of the pitch
    FULL: PitchKind(
        FULL,
        (100.0, 64.0, 7.32),
        areas=(Area("penalty area", 16.5, 16.5), Area("goal area", 5.5, 5.5)),
        spot=("penalty spot", 11.0),
        circle=("centre circle", 9.15),
        arc=True,
        circle_drawn_m=9.15,
        open_ends=True,
        keeper_beside_m=5.5,
        keeper_reach=1 / 3,
        # on the line itself, but a camera that follows play puts the far one up to 4 m inside (28 Dec, wide 4K)
        assistants_m=5.0,
        goal_zone_m=(16.5, 40.32),
        keeping_m=(5.5, 18.32),
        tiles=(3, 2),
        events=(
            ("shot_max_m", 35.0),
            ("shot_wide_m", 4.0),
            ("shot_close_m", 12.0),
            ("shot_end_m", 14.0),
            ("save_zone_m", 9.0),
            ("goal_area_m", 5.5),
            ("goal_area_side_m", 5.5),
            ("goal_side_m", 16.5),
            ("goal_away_m", 30.0),
            ("goal_back_m", 8.0),
        ),
    ),
}


def pitch_of(players: int | None, goal_width_m: float | None = None) -> PitchKind:
    """The kind of pitch a match is played on. Full-size goals make a full-size pitch, whoever plays on it; else
    the number of players tells (not said: a small pitch, as before)."""
    if goal_width_m is not None and goal_width_m >= FULL_GOAL_M:
        return PITCHES[FULL]
    if players is None or players <= 6:
        return PITCHES[SMALL]
    return PITCHES[REDUCED if players <= 9 else FULL]


def table() -> dict:
    """For the interface, before a match exists: how many players a team can have on the pitch, and the kind and
    usual size of the pitch of each game."""
    return {
        "min": MIN_PLAYERS,
        "max": MAX_PLAYERS,
        "default": DEFAULT_PLAYERS,
        "pitches": {
            str(n): {"kind": kind.name, "length_m": kind.size[0], "width_m": kind.size[1], "goal_width_m": kind.size[2]}
            for n in range(MIN_PLAYERS, MAX_PLAYERS + 1)
            for kind in [pitch_of(n)]
        },
    }


def kickoff_seen(players: int) -> int:
    """A kick-off is read when this many players at least are seen, all in their own half: six, as at five-a-side,
    up to eight a side, then four players in ten (7, 8 and 9 at nine-, ten- and eleven-a-side). Not six in ten of
    any game: a camera that follows play shows a part of a big pitch only (the kick-off of the eleven-a-side test
    match: 11 of the 22 players in the picture, the taker and ten opponents in their half)."""
    return max(6, round(0.4 * 2 * players))


@dataclass(frozen=True)
class Format:
    """The game of one match. `said`: the match file gives the number of players; else everything is as for
    five-a-side, but the marks and the surroundings of a full-size pitch when the goals are full-size."""

    players: int  # of a team, on the pitch at one time, goalkeeper included
    said: bool
    pitch: PitchKind  # what is marked, the usual size, who is set aside around it
    play: PitchKind  # the distances of the actions and of the goalkeeper's place
    referee: bool = False  # somebody referees on the pitch
    referee_colour: str | None = None  # ...in this colour: set aside by `teams`. None: not known, or no referee

    def squad(self, config, team_id: str) -> int:
        """How many different players a team is taken to have. The match file's number first (`teams[].size`,
        substitutes included, at least the players it lists); else the players listed, and at least a full side
        when the match file says how many play. Shirt numbers and identities are kept for this many."""
        known = config.team_size(team_id)
        if not self.said:
            return known or self.players
        return known if config.team(team_id).size else max(known or 0, self.players)

    def event_definitions(self, base: dict) -> dict:
        """`events.DEFINITIONS` for this game: `base` itself for five-a-side, else a copy with what changes."""
        changes = dict(self.play.events)
        if self.play.goal_zone_m:
            changes["goal_zone_m"] = list(self.play.goal_zone_m)
        if self.players != DEFAULT_PLAYERS:
            changes.update(players_per_side=self.players, kickoff_seen=kickoff_seen(self.players))
        return {**base, **changes} if changes else base

    def stat_definitions(self, base: dict) -> dict:
        """`stats.DEFINITIONS` for this game: `base` itself on a small pitch. On a bigger one "in goal" is the goal
        area, not the penalty area: a defender stays twenty seconds in his penalty area, and would lose that time
        from his heat map (eleven-a-side test match: five outfield players "in goal" for 21 to 40 s each)."""
        return {**base, "goal_zone_m": list(self.play.keeping_m)} if self.play.keeping_m else base

    def keeper_definitions(self, base: dict) -> dict:
        """`stats.DEFINITIONS` to find who keeps goal over a whole match (the player of a team most often in a
        goal zone): the goalkeeper's place of this game, `base` itself on a small pitch."""
        return {**base, "goal_zone_m": list(self.play.goal_zone_m)} if self.play.goal_zone_m else base

    def public(self) -> dict | None:
        """What a result file says of the game, when the match file said it (None otherwise)."""
        return (
            {"players_per_side": self.players, "pitch": self.pitch.name, "referee": self.referee} if self.said else None
        )


def of(config=None, goal_width_m: float | None = None) -> Format:
    """The game of a match file (config.MatchConfig; None: nothing said), on a pitch with goals of this width
    (None: not known yet, the match file's is taken)."""
    said = getattr(config, "players_per_side", None)
    if goal_width_m is None and getattr(config, "pitch", None) is not None:
        goal_width_m = config.pitch.goal_width_m
    pitch = pitch_of(said, goal_width_m)
    referee = bool(getattr(config, "has_referee", False))
    return Format(
        players=said or DEFAULT_PLAYERS,
        said=said is not None,
        pitch=pitch,
        play=pitch if said is not None else PITCHES[SMALL],
        referee=referee,
        referee_colour=config.referee_colour if referee else None,
    )
