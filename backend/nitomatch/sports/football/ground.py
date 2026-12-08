"""Where a followed person stands on the pitch, from the boxes of their track.

The feet are at the bottom of the box: through the lens model, one point on the pitch. Except when the legs are
hidden (behind another player, cut by the edge of the image): the box stops at the waist and its bottom lands
metres further from the camera. On the 23 Nov match a player walking behind a teammate "jumped" 4.3 m that way,
and the piece of track that followed could not be his any more.

Such a box shows: measured in metres as if it stood on the ground, it is much shorter than its track usually is (or
much taller: two people in one box). Its direction from the camera is still right (the middle of the box), its
distance is not. The distance is then taken from the boxes of the same track seen whole before and after, in time.
The head is no help: from a camera 2.5 m high, 10 cm on a head 30 m away move the feet by 5 m.

Far from the camera a track can have its feet hidden all along (the foot of the boards, a goalkeeper in his goal):
nothing to take the distance from, and the bottom of the boxes puts the person up to 20 m behind the goal line.
`place` knows the pitch: nobody stands behind a goal line but in the goal. Someone seen behind it is on it, where
their line of sight crosses it; through the goal mouth, in the goal.
"""
import numpy as np

from .lens import CameraModel, heights

SHORT, TALL = 0.8, 1.25   # a box this much shorter or taller than its track's usual height is not seen whole
USUAL = 70                # the usual height of a track: this percentile of its boxes (hidden legs only shorten)
EDGE_PX = 3               # a box touching the edge of the image (this close) is cut
GOAL_SEEN_M = 0.5         # seen "through a goal mouth": the line of sight crosses the goal line this close to a post
IN_GOAL_M = 0.4           # ...then the person stands in the goal, this far behind the line


def at_edge(model: CameraModel, boxes: np.ndarray) -> np.ndarray:
    """True for the boxes (x1, y1, x2, y2) the edge of the image cuts."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return ((boxes[:, 0] <= EDGE_PX) | (boxes[:, 2] >= model.width - EDGE_PX)
            | (boxes[:, 3] >= model.height - EDGE_PX) | (boxes[:, 1] <= EDGE_PX))


def whole(model: CameraModel, boxes: np.ndarray, cut: np.ndarray | None = None) -> np.ndarray:
    """True for the boxes (x1, y1, x2, y2) of one track that show the person from head to feet. `cut` = the boxes
    the edge of the image cuts, when the boxes given are not where the image showed them (a camera that moved:
    they are then where the calibration frame would show them, see `place`)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if not len(boxes):
        return np.zeros(0, bool)
    if cut is None:
        cut = at_edge(model, boxes)
    with np.errstate(invalid="ignore"):
        tall = heights(model, boxes)
    known = np.isfinite(tall) & ~cut
    if not known.any():
        return ~cut
    usual = np.percentile(tall[known], USUAL)
    with np.errstate(invalid="ignore"):
        return known & (tall >= SHORT * usual) & (tall <= TALL * usual)


def stand(model: CameraModel, times: np.ndarray, boxes: np.ndarray,
          cut: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One track, in time order: where the person stands at each box, in pitch metres (N, 2), and whether the box
    showed them whole (N,). Boxes not seen whole keep their direction from the camera and get the distance of the
    whole ones around them in time (the nearest one before the first and after the last). `cut`: see `whole`."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    feet = model.to_ground(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    seen = whole(model, boxes, cut) & np.isfinite(feet[:, 0])
    if not seen.any() or seen.all():
        return feet, seen
    camera = model.position()[:2]
    away = feet - camera
    far = np.linalg.norm(away, axis=1)
    fix = ~seen & np.isfinite(far) & (far > 0)
    times = np.asarray(times, float)
    distance = np.interp(times[fix], times[seen], far[seen])
    out = feet.copy()
    out[fix] = camera + away[fix] / far[fix][:, None] * distance[:, None]
    return out, seen


def place(calibration, times: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`stand` for a camera of a match, which knows the pitch: a person whose feet land behind a goal line, the
    line of sight from the camera crossing that line on the pitch, stands on the line there; crossing it between
    the posts, in the goal (IN_GOAL_M behind). On the 23 Nov match the far goalkeeper, feet hidden on every box of
    his tracks, was 12 m behind his line: off the pitch, so nobody, 12 minutes out of 54. People beside the pitch
    (a neighbouring pitch along a touchline) are not seen through a goal line: they stay where the boxes say.
    A camera that turned since it was calibrated (drift.py): the boxes are first sent back to where the calibration
    frame would show them."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    metres, seen = stand(calibration.model, times, calibration.still(times, boxes), at_edge(calibration.model, boxes))
    camera = calibration.model.position()[:2]
    half = calibration.width_m / 2
    out = metres.copy()
    for line, behind in ((0.0, metres[:, 0] < 0.0), (calibration.length_m, metres[:, 0] > calibration.length_m)):
        with np.errstate(invalid="ignore", divide="ignore"):
            share = (line - camera[0]) / (metres[:, 0] - camera[0])     # where the line of sight meets the goal line
            y = camera[1] + share * (metres[:, 1] - camera[1])
            through = behind & (share > 0) & (share < 1) & (y >= 0.0) & (y <= calibration.width_m)
            mouth = through & (np.abs(y - half) <= calibration.goal_width_m / 2 + GOAL_SEEN_M)
        inside = line - IN_GOAL_M if line == 0.0 else line + IN_GOAL_M
        out[through] = np.c_[np.where(mouth[through], inside, line), y[through]]
    return out, seen
