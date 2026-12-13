"""The goal a goalkeeper keeps: its size, its named marks and lines, and what is painted in front of it.

Goal frame, in metres: the origin is the middle of the goal line, on the ground. x runs along the goal line,
positive towards the post that is on the right when the goal is seen from behind (the goalkeeper's right when
they face the pitch); y goes into the pitch, away from the goal (a camera behind the line has y < 0); z goes up.

A camera is calibrated on the goal itself (camera.py): the foot of each post, the two top corners, and points
along the posts and the bar. What is painted in front of the goal at a set distance (the penalty spot, the front
of the goal area) helps when it can be seen, and is drawn on the maps of the results.

Pure Python: used by the tests and the interface's tables.
"""

from dataclasses import dataclass

BALL_M = 0.22  # width of a size 5 ball (size 4, futsal included: 0.20 to 0.21)


@dataclass(frozen=True)
class Goal:
    id: str
    width: float  # between the posts
    height: float  # under the bar
    ball_m: float = BALL_M
    spot_m: float | None = None  # the penalty spot, from the goal line
    area_m: tuple[float, float] | None = None  # the goal area: its depth, how far it goes past each post
    box_m: tuple[float, float] | None = None  # the penalty area: the same
    arc_m: float | None = None  # futsal: the penalty area is a quarter circle of this radius around each post
    hold_s: float = 8.0  # how long the laws let a goalkeeper keep the ball in their hands

    @property
    def half(self) -> float:
        return self.width / 2

    def marks(self) -> dict[str, tuple[float, float, float]]:
        """Named points whose place is known: name -> (x, y, z)."""
        w, h = self.half, self.height
        out = {
            "left_foot": (-w, 0.0, 0.0),  # where the left post (seen from behind the goal) meets the ground
            "right_foot": (w, 0.0, 0.0),
            "left_top": (-w, 0.0, h),  # where the left post meets the bar
            "right_top": (w, 0.0, h),
        }
        if self.spot_m:
            out["spot"] = (0.0, self.spot_m, 0.0)
        if self.area_m:
            depth, past = self.area_m
            out["area_left"] = (-w - past, depth, 0.0)  # the two front corners of the goal area
            out["area_right"] = (w + past, depth, 0.0)
        return out

    def lines(self) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
        """Named straight lines: name -> (one end, the other end)."""
        w, h = self.half, self.height
        out = {
            "left_post": ((-w, 0.0, 0.0), (-w, 0.0, h)),
            "right_post": ((w, 0.0, 0.0), (w, 0.0, h)),
            "bar": ((-w, 0.0, h), (w, 0.0, h)),
            "goal_line": ((-w, 0.0, 0.0), (w, 0.0, 0.0)),
        }
        if self.area_m:
            depth, past = self.area_m
            out["area_front"] = ((-w - past, depth, 0.0), (w + past, depth, 0.0))
        if self.arc_m:  # futsal: the straight part of the area, in front of the goal, as wide as the goal
            out["area_front"] = ((-w, self.arc_m, 0.0), (w, self.arc_m, 0.0))
        return out

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "width_m": self.width,
            "height_m": self.height,
            "ball_m": self.ball_m,
            "spot_m": self.spot_m,
            "area_m": list(self.area_m) if self.area_m else None,
            "box_m": list(self.box_m) if self.box_m else None,
            "arc_m": self.arc_m,
            "hold_s": self.hold_s,
        }


# The goals of the games NitoMatch knows. `eleven`: the laws of the game. `eight`: the French "foot à 8" (half a
# full-size pitch, goals of 6 x 2.10 m, an area 13 m deep reaching 10 m past each post, the spot at 9 m). `five`:
# five-a-side on grass or turf, goals of 4 x 2 m. `futsal`: the handball goal futsal is played in (3 x 2 m), the
# area a quarter circle of 6 m around each post, the mark at 6 m, 4 seconds to play the ball.
GOALS = {
    "eleven": Goal("eleven", 7.32, 2.44, spot_m=11.0, area_m=(5.5, 5.5), box_m=(16.5, 16.5)),
    "eight": Goal("eight", 6.0, 2.10, ball_m=0.21, spot_m=9.0, box_m=(13.0, 10.0)),
    "five": Goal("five", 4.0, 2.0, ball_m=0.21),
    "futsal": Goal("futsal", 3.0, 2.0, ball_m=0.20, spot_m=6.0, arc_m=6.0, hold_s=4.0),
}
DEFAULT = "eleven"
MIN_WIDTH, MAX_WIDTH = 1.5, 8.0
MIN_HEIGHT, MAX_HEIGHT = 1.0, 2.6


def goal_of(data: dict | None) -> Goal:
    """The goal a session file describes: {"format": one of GOALS} or {"format": "custom", "width_m", "height_m"}
    (or what Goal.to_json wrote). Anything else is the full-size goal."""
    data = data or {}
    kind = str(data.get("format") or data.get("id") or DEFAULT)  # "id": what Goal.to_json writes
    if kind in GOALS:
        return GOALS[kind]
    try:
        width, height = float(data["width_m"]), float(data["height_m"])
    except (KeyError, TypeError, ValueError):
        return GOALS[DEFAULT]
    if not (MIN_WIDTH <= width <= MAX_WIDTH and MIN_HEIGHT <= height <= MAX_HEIGHT):
        raise ValueError(
            f"a goal is {MIN_WIDTH} to {MAX_WIDTH} m wide and {MIN_HEIGHT} to {MAX_HEIGHT} m high: "
            f"{width} x {height} m given"
        )
    return Goal("custom", width, height)


# ---- where a shot goes in, as coaches log it: three columns by three rows, seen from behind the goalkeeper ----

COLUMNS = ("left", "centre", "right")  # the goalkeeper's left when they face the pitch: x < 0
ROWS = ("low", "mid", "high")


def zone(goal: Goal, x: float, z: float) -> dict:
    """Where the point (x across, z up) of the goal plane is: its column and row of the 3 x 3 grid, and whether it
    is between the posts and under the bar at all (a ball's width of margin: its middle crosses inside)."""
    third = goal.width / 3
    column = COLUMNS[min(2, max(0, int((x + goal.half) // third)))]
    row = ROWS[min(2, max(0, int(z // (goal.height / 3))))]
    inside = abs(x) <= goal.half and 0.0 <= z <= goal.height
    return {"column": column, "row": row, "on_target": bool(inside)}


def bisector(goal: Goal, ball: tuple[float, float]) -> tuple[tuple[float, float], float]:
    """The line a goalkeeper stands on to cover both posts alike, for a ball at (x, y) on the ground: the
    bisector of the angle the two posts make seen from the ball. Returns the point where it meets the goal line
    (x, 0) and the angle the goal fills from there, in degrees. A ball on the goal line: the near post, 0."""
    import math

    bx, by = ball
    if by <= 1e-6:
        return ((-goal.half if bx < 0 else goal.half), 0.0), 0.0
    left = math.hypot(bx + goal.half, by)
    right = math.hypot(bx - goal.half, by)
    # the bisector from the ball cuts the opposite side (the goal line) in the ratio of the two other sides
    x = -goal.half + goal.width * left / (left + right)
    a = math.atan2(-goal.half - bx, by)
    b = math.atan2(goal.half - bx, by)
    return (x, 0.0), abs(math.degrees(b - a))


def cover(goal: Goal, ball: tuple[float, float], keeper: tuple[float, float], reach_m: float) -> dict:
    """How a goalkeeper standing at `keeper` (x, y) covers the goal against a ball at `ball`, both on the ground:

    - `off_line_m`: how far the goalkeeper is from the bisector (negative: towards their left post);
    - `depth_m`: how far they are from the goal line;
    - `ball_m`: how far the ball is from the middle of the goal, and `angle_deg` the angle the goal fills from it;
    - `open_left_m`, `open_right_m`: the width of goal left open each side of them, measured on the goal line:
      what the lines from the ball past the goalkeeper's reach (`reach_m` each side of where they stand, square
      to the ball) leave uncovered.
    """
    import math

    bx, by = ball
    kx, ky = keeper
    (ax, _), angle = bisector(goal, ball)
    out = {
        "depth_m": float(ky),
        "ball_m": float(math.hypot(bx, by)),
        "angle_deg": float(angle),
        "off_line_m": None,
        "open_left_m": None,
        "open_right_m": None,
    }
    dx, dy = ax - bx, -by  # along the bisector, from the ball to the goal line
    length = math.hypot(dx, dy)
    if length < 1e-6 or by <= ky:
        return out
    ux, uy = dx / length, dy / length
    # across the bisector, pointing to the goalkeeper's right (x > 0) for a ball straight in front
    px, py = -uy, ux
    if px < 0:
        px, py = -px, -py
    rx, ry = kx - bx, ky - by
    out["off_line_m"] = float(rx * px + ry * py)
    along = rx * ux + ry * uy
    if along <= 1e-6:
        return out

    def on_goal_line(side: float) -> float | None:
        """Where the line from the ball past the goalkeeper's reach on that side meets the goal line."""
        ex, ey = kx + side * reach_m * px, ky + side * reach_m * py
        if by - ey <= 1e-6:
            return None
        t = by / (by - ey)
        return bx + t * (ex - bx)

    left, right = on_goal_line(-1.0), on_goal_line(1.0)
    if left is not None and right is not None:
        out["open_left_m"] = float(max(0.0, min(goal.width, left + goal.half)))
        out["open_right_m"] = float(max(0.0, min(goal.width, goal.half - right)))
    return out
