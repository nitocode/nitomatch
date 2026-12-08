"""The match file (match.yaml): everything known before the analysis.

Pitch size, cameras, teams, players (names, bib numbers, goalkeeper habits) and facts already known
(final score, scorers...). Every pipeline step reads it; nothing in it is required beyond teams and cameras,
and the analysis uses whatever is given to make better guesses and to check its own results.
Template: templates/match.yaml (`football match --new <path>` copies it).
"""

import hashlib
import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

TEMPLATE = Path(__file__).parent / "templates" / "match.yaml"
GOALKEEPER_MODES = ("rotating", "fixed", "none")


class ConfigError(ValueError):
    """The match file is invalid; the message says what to fix."""


@dataclass
class Pitch:
    """Pitch size in metres. None = not known: `calibrate` estimates it (measuring stays more accurate)."""

    length_m: float | None = None
    width_m: float | None = None
    goal_width_m: float | None = None


@dataclass
class Camera:
    id: str
    file: Path
    offset_s: float | None = 0.0  # seconds to add to this video's time to get match time; None = run `sync`
    calibration: Path | None = None  # output of `football calibrate`
    height_m: float | None = None  # mounting height, informative (higher = fewer occlusions)
    note: str | None = None
    source: Path | None = None  # the original video, when `file` is a part of it cut out (`prepare`)
    cut: tuple[float, float | None] | None = None  # ...seconds of the original kept: start, end (None = to the end)
    # the colours of each team as THIS camera sees them (light and white balance change them: a fluo yellow bib can
    # look grey), given in the interface: team id, or "other" (not a player), -> ["#rrggbb", ...]
    colours: dict[str, list[str]] = field(default_factory=dict)
    # does this camera follow play (it turns and zooms from one place, the usual way to film a full-size pitch)?
    # True or False: said by the owner (the calibration page); None: the video tells (`football drift`)
    follows: bool | None = None


@dataclass
class Team:
    id: str
    name: str
    colour: str | None = None  # shirt or bib colour, helps split the teams
    goalkeeper: str = "rotating"  # rotating | fixed | none
    goalkeeper_colour: str | None = None  # e.g. a yellow goalkeeper bib
    size: int | None = None  # how many different players it has in this match (substitutes
    #                                       included), when the names are not all listed


@dataclass
class Player:
    name: str
    team: str
    number: int | None = None  # bib number, the strongest clue to recognise someone
    goalkeeper: bool = False  # True = always in goal (team goalkeeper mode "fixed")
    note: str | None = None  # anything that helps tell them apart: "red shoes", "headband"


@dataclass
class Goal:
    team: str | None = None  # None: the analysis finds it (the goal mouth the ball went into)
    scorer: str | None = None
    assist: str | None = None
    t: float | None = None  # match time in seconds (the time of the analysed video, as the Vidéo tab shows it),
    #                             from "mm:ss" or a number; approximate is enough (the ball entry within 30 s is used)


@dataclass
class Correction:
    """What the owner saw at one moment of the match when he looked at the actions the analysis found (the list of
    the interface): it wins over the analysis, which is run again with it every time. Written by hand in the match
    file, or by the interface (the Video tab), which gives the very time of the action it corrects."""

    t: float  # match time in seconds, as the interface shows the action (a few seconds off is fine)
    kind: str  # "goal", "shot", "pass", "interception", "save", or "none": no such action there
    player: str | None = None  # who scored, shot, passed, intercepted or saved; None: whoever the analysis found
    assist: str | None = None  # goal: who gave the ball...
    no_assist: bool = False  # ...or nobody (assist: false)
    on_target: bool | None = None  # shot: on target or not; None: as found
    saved_by: str | None = None  # shot: the goalkeeper who stopped it...
    saved: bool | None = None  # ...or true: stopped, by the goalkeeper of the moment; false: not stopped
    to: str | None = None  # pass: who got the ball
    team: str | None = None  # a goal to add: the team that scored, when nobody is named
    new: bool = False  # an action the analysis did not find: added, whatever was found near that time
    what: str | None = None  # none: the kind of action that did not happen there ("goal", "shot", "pass"...)


ACTIONS = ("goal", "shot", "pass", "interception", "save")  # the kinds of actions a correction is about


@dataclass
class Known:
    score: dict[str, int] | None = None
    goals: list[Goal] = field(default_factory=list)
    corrections: list[Correction] = field(default_factory=list)
    # when the play starts and ends, in match time (as `Goal.t`): before and after, nothing is counted (the ball
    # kicked around before the kick-off, people walking on the pitch after the end). None = the whole video
    start: float | None = None
    end: float | None = None


@dataclass
class MatchConfig:
    name: str
    date: str | None
    pitch: Pitch
    cameras: list[Camera]
    teams: list[Team]
    players: list[Player]
    known: Known
    path: Path | None = None
    referee_colour: str | None = None  # a referee on the pitch, and their shirt colour: not a player
    runs: Path | None = None  # where the results go (default: runs/<match folder name>)
    # how many players each team has ON THE PITCH at one time, goalkeeper included: 5 to 11 (`teams[].size` is the
    # squad, substitutes included). None = not said: five-a-side, as before this key existed (formats.py)
    players_per_side: int | None = None
    # is there a referee on the pitch? None = not said: there is one when `referee_colour` is given
    referee: bool | None = None

    @property
    def has_referee(self) -> bool:
        """Somebody referees on the pitch: said (`referee`), or a referee's colour is given. `referee: false`
        wins over a colour left in the file."""
        return self.referee_colour is not None if self.referee is None else self.referee

    def team(self, team_id: str) -> Team:
        return next(t for t in self.teams if t.id == team_id)

    def players_of(self, team_id: str) -> list[Player]:
        return [p for p in self.players if p.team == team_id]

    def team_size(self, team_id: str) -> int | None:
        """How many different players the team has: its `size`, at least as many as its listed players; None when
        the match file says neither."""
        found = max(self.team(team_id).size or 0, len(self.players_of(team_id)))
        return found or None

    def team_of(self, name: str) -> str | None:
        """The team of a player of the match file, None for a name it does not list."""
        return next((p.team for p in self.players if p.name == name), None)

    def play_of(self, camera_id: str) -> tuple[float | None, float | None]:
        """When play starts and ends in the video of one camera, in its own time (seconds): `known.start` and
        `known.end` less the camera's offset; None = from the start / to the end of the video. Before and after,
        a camera films the warm-up, the bibs being handed out, people leaving: not the match."""
        camera = next((c for c in self.cameras if c.id == camera_id), None)
        offset = (camera.offset_s or 0.0) if camera else 0.0
        start, end = (None if t is None else t - offset for t in (self.known.start, self.known.end))
        return start, end


def parse_clock(value) -> float | None:
    """'12:34' or '1:02:03' or a number of seconds -> seconds. None stays None."""
    if value is None or isinstance(value, (int, float)):
        return None if value is None else float(value)
    match = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{2})", str(value).strip())
    if not match:
        raise ConfigError(f"time {value!r}: write it as mm:ss (e.g. 02:51) or as seconds")
    hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    return float(hours * 3600 + minutes * 60 + seconds)


def _need(data: dict, key: str, where: str):
    if key not in data or data[key] in (None, ""):
        raise ConfigError(f"{where}: '{key}' is missing")
    return data[key]


def _number(value, where: str, positive: bool = True) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{where}: {value!r} is not a number") from None
    if positive and number <= 0:
        raise ConfigError(f"{where}: must be greater than 0")
    return number


def _cut(value, where: str) -> tuple[float, float | None] | None:
    """cut: [start, end] in seconds of the original video (end null = to the end)."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{where}.cut: give [start, end] in seconds (end: null for the end of the video)")
    start = _number(value[0], f"{where}.cut", positive=False)
    end = None if value[1] is None else _number(value[1], f"{where}.cut", positive=False)
    if start < 0 or (end is not None and end <= start):
        raise ConfigError(f"{where}.cut: the end must come after the start")
    return start, end


def from_dict(data: dict, base: Path | None = None) -> MatchConfig:
    """Builds and checks a MatchConfig. Relative file paths are resolved against `base` (the yaml's folder)."""
    if not isinstance(data, dict):
        raise ConfigError("the match file must be a mapping (key: value)")
    base = base or Path(".")

    def path_of(value):
        if value in (None, ""):
            return None
        p = Path(value)
        return p if p.is_absolute() else base / p

    match = data.get("match") or {}
    per_side = match.get("players_per_side")
    if per_side is not None:
        from .formats import MAX_PLAYERS, MIN_PLAYERS

        if isinstance(per_side, bool) or not isinstance(per_side, int) or not MIN_PLAYERS <= per_side <= MAX_PLAYERS:
            raise ConfigError(
                f"match.players_per_side: {per_side!r} must be a whole number from {MIN_PLAYERS} to "
                f"{MAX_PLAYERS} (the players of a team on the pitch, goalkeeper included)"
            )
    referee = match.get("referee")
    if referee is not None and not isinstance(referee, bool):
        raise ConfigError(
            f"match.referee: {referee!r} must be true or false (their colour goes in match.referee_colour)"
        )
    pitch_data = data.get("pitch") or {}
    pitch = Pitch(
        **{
            k: _number(pitch_data[k], f"pitch.{k}")
            for k in ("length_m", "width_m", "goal_width_m")
            if pitch_data.get(k) is not None
        }
    )

    cameras = []
    for i, c in enumerate(data.get("cameras") or []):
        where = f"cameras[{i}]"
        offset = c.get("offset_s", 0.0)
        cameras.append(
            Camera(
                id=str(_need(c, "id", where)),
                file=path_of(_need(c, "file", where)),
                offset_s=None if offset is None else _number(offset, f"{where}.offset_s", positive=False),
                calibration=path_of(c.get("calibration")),
                height_m=None if c.get("height_m") is None else _number(c["height_m"], f"{where}.height_m"),
                note=c.get("note"),
                source=path_of(c.get("source")),
                cut=_cut(c.get("cut"), where),
                colours=_colours(c.get("colours"), where),
                follows=None if c.get("follows") is None else bool(c["follows"]),
            )
        )
    if not cameras:
        raise ConfigError("cameras: at least one camera (video file) is needed")
    _unique([c.id for c in cameras], "cameras: two cameras have the same id")

    teams = []
    for i, t in enumerate(data.get("teams") or []):
        where = f"teams[{i}]"
        mode = t.get("goalkeeper", "rotating")
        if mode not in GOALKEEPER_MODES:
            raise ConfigError(f"{where}.goalkeeper: {mode!r} must be one of {', '.join(GOALKEEPER_MODES)}")
        size = t.get("size")
        if size is not None:
            size = int(_number(size, f"{where}.size"))
            if not 1 <= size <= 30:
                raise ConfigError(f"{where}.size: between 1 and 30 players")
        teams.append(
            Team(
                id=str(_need(t, "id", where)),
                name=str(t.get("name") or t["id"]),
                colour=t.get("colour"),
                goalkeeper=mode,
                goalkeeper_colour=t.get("goalkeeper_colour"),
                size=size,
            )
        )
    if len(teams) != 2:
        raise ConfigError(f"teams: exactly 2 teams are expected, found {len(teams)}")
    _unique([t.id for t in teams], "teams: the two teams have the same id")
    team_ids = {t.id for t in teams}
    for camera in cameras:
        wrong = sorted(set(camera.colours) - team_ids - {"other"})
        if wrong:
            raise ConfigError(f"cameras {camera.id}.colours: {wrong[0]!r} is not a team id (or other)")

    players = []
    for i, p in enumerate(data.get("players") or []):
        where = f"players[{i}]"
        team = str(_need(p, "team", where))
        if team not in team_ids:
            raise ConfigError(f"{where}.team: {team!r} is not a team id ({', '.join(sorted(team_ids))})")
        number = p.get("number")
        players.append(
            Player(
                name=str(_need(p, "name", where)),
                team=team,
                number=None if number is None else int(_number(number, f"{where}.number", positive=False)),
                goalkeeper=bool(p.get("goalkeeper", False)),
                note=p.get("note"),
            )
        )
    _unique([p.name for p in players], "players: two players have the same name (add an initial)")
    for team in teams:
        numbers = [p.number for p in players if p.team == team.id and p.number is not None]
        _unique(numbers, f"players: two players of team {team.id} wear the same number")
        keepers = [p.name for p in players if p.team == team.id and p.goalkeeper]
        # a fixed goalkeeper can be said without saying who: the video finds them (`fuse`, time in front of a goal)
        if team.goalkeeper == "fixed" and len(keepers) > 1:
            raise ConfigError(f"team {team.id} has a fixed goalkeeper: mark one player only with goalkeeper: true")
        if team.goalkeeper != "fixed" and keepers:
            raise ConfigError(
                f"team {team.id}: {keepers[0]} is marked goalkeeper but the team mode is "
                f"{team.goalkeeper!r} (use goalkeeper: fixed)"
            )

    known_data = data.get("known") or {}
    names = {p.name for p in players}
    score = known_data.get("score")
    if score is not None:
        if set(score) != team_ids:
            raise ConfigError(f"known.score: give one number per team ({', '.join(sorted(team_ids))})")
        score = {k: int(_number(v, f"known.score.{k}", positive=False)) for k, v in score.items()}
    goals = []
    for i, g in enumerate(known_data.get("goals") or []):
        where = f"known.goals[{i}]"
        if not isinstance(g, dict):  # just a time: "12:30"
            g = {"t": g}
        team = None if g.get("team") in (None, "") else str(g["team"])
        if team is not None and team not in team_ids:
            raise ConfigError(f"{where}.team: {team!r} is not a team id")
        if team is None and g.get("t") is None:
            raise ConfigError(f'{where}: give its time (t: "mm:ss") or its team')
        for role in ("scorer", "assist"):
            if g.get(role) is not None and g[role] not in names:
                raise ConfigError(f"{where}.{role}: {g[role]!r} is not in players")
        goals.append(Goal(team=team, scorer=g.get("scorer"), assist=g.get("assist"), t=parse_clock(g.get("t"))))
    corrections = []
    for i, c in enumerate(known_data.get("corrections") or []):
        where = f"known.corrections[{i}]"
        kinds = [k for k in (*ACTIONS, "none") if isinstance(c, dict) and c.get(k) not in (None, False)]
        if len(kinds) != 1 or c.get("t") is None:
            raise ConfigError(
                f'{where}: give its time (t: "mm:ss") and one of goal, shot, pass, interception, '
                f"save (a player's name, or true for whoever the analysis found), or none (the kind "
                f"of action that did not happen)"
            )
        kind = kinds[0]
        if kind == "none":
            if c["none"] not in ACTIONS:
                raise ConfigError(f"{where}.none: one of {', '.join(ACTIONS)}")
            corrections.append(Correction(t=parse_clock(c["t"]), kind="none", what=c["none"]))
            continue
        people = {"player": None if c[kind] is True else c[kind]}
        for key in ("assist", "saved_by", "to"):
            people[key] = None if c.get(key) in (None, True, False) else c[key]
        for key, name in people.items():
            if name is not None and name not in names:
                raise ConfigError(f"{where}.{kind if key == 'player' else key}: {name!r} is not in players")
        if kind == "pass" and people["player"] is None:
            raise ConfigError(f"{where}: say who passed (pass: a player's name)")
        team = c.get("team")
        if team is not None and team not in team_ids:
            raise ConfigError(f"{where}.team: {team!r} is not a team id")
        if kind == "goal" and c.get("new") and people["player"] is None and team is None:
            raise ConfigError(f"{where}: a goal to add needs who scored (goal: a player's name) or its team")
        on_target = c.get("on_target")
        if on_target is not None and not isinstance(on_target, bool):
            raise ConfigError(f"{where}.on_target: true or false")
        saved = True if c.get("saved_by") is True else c.get("saved")
        if saved is not None and not isinstance(saved, bool):
            raise ConfigError(f"{where}.saved: true or false")
        if kind == "shot" and (people["saved_by"] or saved):
            if on_target is False:
                raise ConfigError(f"{where}: a shot off target is not saved")
            on_target = True
        corrections.append(
            Correction(
                t=parse_clock(c["t"]),
                kind=kind,
                player=people["player"],
                assist=people["assist"],
                no_assist=c.get("assist") is False,
                on_target=on_target,
                saved_by=people["saved_by"],
                saved=saved,
                to=people["to"],
                team=team,
                new=bool(c.get("new")),
            )
        )
    start, end = (parse_clock(known_data.get(k)) for k in ("start", "end"))
    if start is not None and start < 0:
        raise ConfigError("known.start: a time of the video (mm:ss), not negative")
    if start is not None and end is not None and end <= start:
        raise ConfigError("known.end: the end of play must come after its start")
    if score is not None and goals:
        for team_id in team_ids:
            listed = sum(g.team == team_id for g in goals)
            if listed > score[team_id]:
                raise ConfigError(
                    f"known: {listed} goals listed for team {team_id} but the score says {score[team_id]}"
                )

    return MatchConfig(
        name=str(match.get("name") or base.name or "match"),
        date=None if match.get("date") is None else str(match["date"]),
        pitch=pitch,
        cameras=cameras,
        teams=teams,
        players=players,
        known=Known(score=score, goals=goals, corrections=corrections, start=start, end=end),
        referee_colour=match.get("referee_colour") or None,
        runs=path_of(match.get("runs")),
        players_per_side=per_side,
        referee=referee,
    )


HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def _colours(value, where: str) -> dict[str, list[str]]:
    """colours: {A: ["#a03a30"], other: ["#202a40"]}: the colours a camera sees for each team (hex)."""
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f'{where}.colours: give {{team id: ["#rrggbb", ...]}}')
    out = {}
    for team, found in value.items():
        found = found if isinstance(found, list) else [found]
        for colour in found:
            if not HEX.match(str(colour)):
                raise ConfigError(f"{where}.colours.{team}: {colour!r} is not a colour like #a03a30")
        if found:
            out[str(team)] = [str(c).lower() for c in found]
    return out


def _unique(values: list, message: str):
    if len(values) != len(set(values)):
        raise ConfigError(message)


def clock_text(seconds: float):
    """Seconds as the match file writes a time: mm:ss (h:mm:ss from an hour on) for a whole second, else the
    seconds themselves (an action's own time, to the tenth)."""
    if abs(seconds - round(seconds)) > 1e-6:
        return round(float(seconds), 2)
    whole = int(round(seconds))
    if whole >= 6000:
        return f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d}"
    return f"{whole // 60:02d}:{whole % 60:02d}"


def correction_entry(c: Correction) -> dict:
    """The line of the match file (known.corrections) for a correction: the reverse of what `from_dict` reads."""
    entry: dict = {"t": clock_text(c.t)}
    if c.kind == "none":
        entry["none"] = c.what
        return entry
    entry[c.kind] = c.player if c.player is not None else True
    if c.kind == "goal":
        if c.assist:
            entry["assist"] = c.assist
        elif c.no_assist:
            entry["assist"] = False
        if c.team:
            entry["team"] = c.team
    elif c.kind == "shot":
        if c.on_target is not None:
            entry["on_target"] = c.on_target
        if c.saved_by:
            entry["saved_by"] = c.saved_by
        elif c.saved is not None:
            entry["saved"] = c.saved
    elif c.kind == "pass" and c.to:
        entry["to"] = c.to
    if c.new:
        entry["new"] = True
    return entry


def known_marks(known: Known) -> dict:
    """Short fingerprints of what the actions depend on in `known`: the score and the goals given (`facts`), and
    each correction. They are kept with the actions computed from them (events.json), to tell later whether those
    still match the match file, whatever the dates of the files."""

    def mark(value) -> str:
        return hashlib.sha1(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]

    return {
        "facts": mark([known.score, [asdict(g) for g in known.goals]]),
        "corrections": [mark(asdict(c)) for c in known.corrections],
    }


def load(path: Path) -> MatchConfig:
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: not valid YAML ({error})") from None
    config = from_dict(data, base=path.parent)
    config.path = path
    return config


def new(path: Path) -> Path:
    """Copies the commented template, to be filled in."""
    if path.exists():
        raise ConfigError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TEMPLATE, path)
    return path


def summary(config: MatchConfig) -> str:
    size = config.pitch
    known = (
        f"pitch {size.length_m:g} x {size.width_m:g} m"
        if size.length_m and size.width_m
        else "pitch size not given: calibrate will estimate it (measure it to be sure)"
    )
    lines = [f"{config.name} ({config.date or 'no date'}) - {known}"]
    if config.players_per_side is not None or config.referee is not None:
        from .formats import of

        game = of(config)
        referee = (
            "no referee"
            if not game.referee
            else f"a referee in {game.referee_colour}"
            if game.referee_colour
            else "a referee (colour not given: not set aside)"
        )
        lines.append(
            f"  {game.players}-a-side" + ("" if game.said else " (not said)") + f", {game.pitch.name} pitch, {referee}"
        )
    for c in config.cameras:
        offset = "to compute (football sync)" if c.offset_s is None else f"{c.offset_s:+.2f} s"
        state = "" if c.file.exists() else "  [file not found]"
        lines.append(
            f"  camera {c.id}: {c.file.name}, offset {offset}"
            f"{', calibrated' if c.calibration and c.calibration.exists() else ''}{state}"
        )
    for t in config.teams:
        roster = config.players_of(t.id)
        lines.append(
            f"  team {t.id} '{t.name}' ({t.colour or 'colour ?'}, goalkeeper {t.goalkeeper}): "
            f"{config.team_size(t.id) or len(roster)} players"
            + (
                ": " + ", ".join(p.name + (f" #{p.number}" if p.number is not None else "") for p in roster)
                if roster
                else ""
            )
        )
    if config.known.score:
        lines.append("  known score: " + " - ".join(f"{k} {v}" for k, v in config.known.score.items()))
    if config.known.goals:
        lines.append(f"  known goals: {len(config.known.goals)}")
    if config.known.corrections:
        lines.append(f"  corrections of the owner: {len(config.known.corrections)}")
    if config.known.start is not None or config.known.end is not None:
        lines.append(
            f"  play: from {config.known.start or 0:g} s to "
            + ("the end" if config.known.end is None else f"{config.known.end:g} s")
        )
    return "\n".join(lines)
