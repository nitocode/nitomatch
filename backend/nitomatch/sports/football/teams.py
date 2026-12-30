"""Team of each track, piece by piece, from the colour of the shirts (step `teams`).

For each track whose feet are on the pitch: a crop of the torso every half second (left out when someone in front
hides it), grass pixels masked, the rest summed up by its median in Lab (a colour space where distances match what
the eye sees). The team colours are then found from all the crops: k-means with two centres started from the
colours of the match file (plus the goalkeeper colours it gives). Each crop goes to the nearest colour, or to
`other` when it is far from all of them (a goalkeeper in another colour, a referee...).

A track can jump from one player to another, sometimes of the other team: about 1 track in 6 on the test clips.
So a track is cut where its colour changes for good (several crops in a row), and teams.csv has one row per piece:
the track id, its first and last frame, the team. People standing on a touchline all along (a coach, a substitute)
are put aside as `sideline`. teams.jpg shows crops per team, to check by eye.

A colour name in the match file is only a starting point: a camera can see a fluo yellow bib as grey. What the
owner shows is surer, and it stays put: the colours given for this camera in the interface (`cameras[].colours` in
the match file), and the crops of the players they named in names.yaml (a name of the match file gives the team,
"@A" too; "@none" is someone who is not a player). The crops measured are kept in colours.npz next to teams.csv:
running the step again (after naming players...) takes seconds instead of reading the video again.

Grass is left out of the crops by comparing with the turf right around the player's feet, not by a fixed range of
greens: a fluo yellow bib has the hue of an artificial turf, only brighter and yellower. And one colour per crop
cannot describe a bib over any shirt: each crop also keeps a small histogram of its colours. Once the owner has shown
players of both teams (names.yaml), every crop goes to the team whose shown crops look most like it (the nearest
ones, on these histograms); the palette is kept for the crops like nothing shown.

When one team wears a colour of the match file (bibs) and the other anything, the bib decides: a crop showing enough
vivid pixels of the bib's hue is of the bib team, one without of the other team. The median colour of a crop and the
crops shown both mislead there: a bib over a white shirt has a pale greenish median, and the players named in bibs
also wear white, dark or red shirts under them, so white or dark shirts of the other team looked like them.

Two teams in colours of about the same hue (blue against purple, on the first full-size match) are a case of their
own. A camera sees both shirts dark and washed out, nearer to each other than to the colours their names stand
for, and the distance between colours no longer tells them apart: k-means put both teams in one colour and the
dark clothes of the public in the other. Their hue still does: among the crops coloured enough, the hues fall in
two groups (`close_hues`). The crops clearly in a group are then that team's examples, used as the players the
owner names are: they give the team its colour, and every crop showing enough pixels of the teams' hues goes to
the team whose examples look most like it (96 % of the crops right on that match, against 90 % by the hue of the
median colour alone). The pixels count, not the median: a player on the far side has bare ground behind him, not
turf, and the median of his crop is the colour of that ground.

A full-size pitch is open all around: the public sits behind the goal lines, assistant referees run along the
touchlines. People who stay on a short side away from the goal are put aside like those on a long side, and
somebody in a goalkeeper's colour far from both goals is not a goalkeeper (the public in dark clothes on the far
side, when a goalkeeper plays in black).

The goalkeepers stay in goal there, and the match file often does not say what they wear. A kit seen often makes a
colour of its own (`keepers_by_end`); a dark one reads as a team's, and only the place tells: who stays in a goal area
(`keepers_in_goal`), or, further out, who is alone at the back in a kit no outfield player wears (`keepers_alone`).
"""

import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...images import write_image
from .formats import FULL, PITCHES
from .frames import GRID_S

SAMPLE_S = 0.5  # one torso crop every this many seconds of a track
TORSO = (0.15, 0.50, 0.25, 0.75)  # top, bottom (share of the box height), left, right (share of its width)
HIDDEN_SHARE = 0.10  # torso more hidden than this by a box in front (lower feet): crop left out
WEIGHTS = np.array([0.5, 1.0, 1.0])  # colour distances count the lightness (L) for half, the hue (a, b) fully
OTHER_SPREAD = 4.0  # a crop further than this many typical distances from every colour is `other`
OTHER_MIN = 12.0  # ...and at least this far (Lab units: ~2 = just noticeable, white-black ~ 50 here)
EXTRA_HUE = 15.0  # crops with a hue this far from the team colours may form a colour of their own...
EXTRA_RADIUS = 10.0  # ...gathered within this distance...
EXTRA_SHARE, EXTRA_MIN = 0.01, 25  # ...if at least 1 % of all crops (and 25): a goalkeeper, a referee
TURF_NEAR = 8.0  # a green pixel this close to the turf around the feet is turf (Lab, L for half)
HUE_BINS = 12  # colour histogram of a crop: 12 hues x 2 saturations, 4 greys (dark to light)
HIST_SIZE = 2 * HUE_BINS + 4
KNN = 5  # a crop goes to the team whose 5 nearest shown crops look most like it...
MIN_EXAMPLES = 20  # ...when two teams (or a team and "not a player") have this many shown crops...
MIN_SIMILAR = 0.55  # ...and they look this much like it (1 = the same colours); else the palette
COLOUR_VERSION = 2  # colours.npz made otherwise (before the turf around the feet) is measured again
BIB_SHARE = 0.05  # one team in a colour, the other in anything: a crop with this share of vivid pixels
#                                   of the colour's hue wears it (match of 23 Nov: 90 % of the crops of the players
#                                   named in bibs, none of the others; a white shirt under warm light is pale yellow)
BIB_CHROMA = 20.0  # ...when that colour has a hue (white, black or grey: the palette tells them)
BIB_STEADY = 12  # fewer crops in a row than this (6 s) with or without the bib, between two runs of
#                                   the other kind on one track: a bib seen pale for a moment (back, blur), not a jump
#                                   of the track to someone else and back
EXAMPLE_S = 3.0  # a player named at a moment: the crops of the track this close are examples
MODES, MODE_SHARE = 3, 0.15  # a team's examples: up to this many colours (light, shade), each this share
EXTRA_OWN = 25.0  # a colour of its own this close to a team's shown colour belongs to that team
CLOSE_CHROMA = 8.0  # two teams in colours of about the same hue: the crops coloured this much (Lab
CLOSE_SPAN = 40.0  # chroma), of a hue within this of the two colours' (degrees), are their players'.
CLOSE_GAP = 8.0  # Their hues must fall in two groups this far apart (degrees), each with this
CLOSE_SHARE, CLOSE_DIP = 0.15, 0.8  # share of them, and fewer crops between the groups than this share of the
#                                   smaller group's middle (one group cut in two halves has more, not fewer)
CLOSE_PIXELS = 0.08  # a crop with this share of its pixels in the hues of those two teams is a player
#                                   of one of them (first full-size match: 0.24 for the players of the far side,
#                                   whose median colour is the ground behind them; 0.00 for the public, the
#                                   assistant referees, the goalkeepers)
CLOSE_BIN = 0.05  # a hue is one of a team's when this share of its examples have it
OWN_MOST = 1500  # examples of a team the step takes from its own palette (`own_colours`): no more than this
# (how far from a goal line a goalkeeper's colour is still a goalkeeper, and how far past a post the public
# stands behind a goal line, depend on the kind of pitch: formats.py)
CACHE = "colours.npz"  # the crops measured, next to teams.csv
SMOOTH = 5  # crops: majority vote over this many to ignore a single odd crop
MIN_RUN = 3  # crops in a row of one colour needed to cut a track there
SIDELINE_M = 1.0  # within this distance of a long side...
SIDELINE_SHARE = 0.8  # ...for this share of the time...
SIDELINE_SPEED = 0.8  # ...moving slower than this on average (m/s): not a player
STEADY_S = 0.5  # a camera that follows play shakes every box: who "hardly moves" is then told by the way between
#                 his mean places over this long (a coach standing still was seen walking 3 m/s, frame by frame)
FRONT_SHARE = 0.25  # ...and a box the bottom of the picture cuts this share of the time, of someone hardly moving,
#                     is someone standing in front of the camera: a bench, a coach, the public (cut 31 to 99 % of
#                     the time on the 4K test match, when no player hardly moving was cut more than 15 %)
KEEPER_STAYS = 0.16  # in a colour of no team, within this share of the length of a goal line (its penalty area)
#                      most of the time: that goal's keeper, when the match file says no goalkeeper colour
KEEPING_MARGIN = 1.5  # in a team's colour, in its goal area (formats.keeping_m), this much larger (the goalkeeper
#                       of the 4K test match stood 3.6 to 7.7 m out while play came near)...
KEEPING_SHARE = 0.8  # ...this share of the time at least...
KEEPING_MIN_S = 3.0  # ...for this long at least, and the deepest piece there at that time: that goal's keeper,
#                      whose dark shirt read as a team's (4K test match: both goalkeepers in black, one taken for
#                      navy, the other's orange shorts for orange; a corner crowds the goal area, one at a time)
KEEPING_FRONT_M = 0.5  # ...standing in front of the goal line: the public behind it is put on the line itself
#                        (4K test match: people sitting on the wall behind a goal, at 0.05 m, boxes 40 px high
#                        where the goalkeeper's were 140)
# a goalkeeper out of his goal, his shirt read as a team's (28 Dec match, wide 4K: both in black, up to 40 m out while
# the other half was filmed, a blue player for a minute and a half): who is alone at the back, in a kit no outfield
# player wears
KEEPER_ALONE = 0.9  # the deepest of everybody seen towards a goal line, this share of the time...
KEEPER_ALONE_S = 1.0  # ...for this long at least...
KEEPER_AHEAD_M = 2.5  # ...with this far to the next one (a defender on the line of the last ones: 0 to 3 m)
KEEPER_ODD = 0.25  # ...and crops less like the outfield players' than all but this share of those are like each
#                    other: a defender alone at the back, his goalkeeper out of the picture, looks like his team
KEEPER_SURE_M = 1.2  # sure by the place alone: within this many depths of his penalty area (formats.goal_zone_m)...
KEEPER_SURE_AHEAD_M = 6.0  # ...with this far to the next one (goalkeepers 7 to 25 m, defenders 3 m at most)...
KEEPER_SURE_S = 1.5  # ...for this long. The others, anywhere in their half, must wear the kit of a sure one there:
KEEPER_KIT = 0.9  # this much like it (1 = the same colours; the same goalkeeper 0.93 to 0.99, defenders 0.85 at most)
BESIDE_M = 5.0  # an assistant referee runs this close to a long side, often deeper than anybody: he does not count
RANK_S = 0.1  # who is the deepest is looked at this often
FIELDS = [
    "track_id",
    "first_frame",
    "last_frame",
    "team",
    "role",
    "group",
    "confidence",
    "colour",
    "L",
    "a",
    "b",
    "samples",
]

# shirt colours in the match file (English or French), as sRGB
NAMED = {
    "white": (245, 245, 245),
    "blanc": (245, 245, 245),
    "black": (25, 25, 25),
    "noir": (25, 25, 25),
    "grey": (128, 128, 128),
    "gray": (128, 128, 128),
    "gris": (128, 128, 128),
    "red": (200, 30, 30),
    "rouge": (200, 30, 30),
    "blue": (30, 70, 200),
    "bleu": (30, 70, 200),
    "navy": (20, 30, 90),
    "marine": (20, 30, 90),
    "sky blue": (110, 170, 230),
    "bleu ciel": (110, 170, 230),
    # pale and greener than sky blue (16 Dec, wide 4K: a referee in it taken for sky blue went to the blue team)
    "turquoise": (148, 198, 211),
    "green": (30, 150, 60),
    "vert": (30, 150, 60),
    "yellow": (240, 220, 40),
    "jaune": (240, 220, 40),
    "orange": (245, 130, 30),
    "purple": (110, 40, 150),
    "violet": (110, 40, 150),
    "pink": (240, 110, 170),
    "rose": (240, 110, 170),
    "fluo": (200, 255, 40),
    "fluo yellow": (220, 255, 40),
    "jaune fluo": (220, 255, 40),
}


def lab_of(colour: str | None) -> np.ndarray | None:
    """Lab of a colour name ('white', 'jaune') or '#rrggbb'; None when unknown."""
    import cv2

    if not colour:
        return None
    text = str(colour).strip().lower()
    if text.startswith("#") and len(text) == 7:
        rgb = tuple(int(text[i : i + 2], 16) for i in (1, 3, 5))
    elif text in NAMED:
        rgb = NAMED[text]
    else:
        return None
    pixel = np.array([[rgb[::-1]]], np.float32) / 255.0
    return cv2.cvtColor(pixel, cv2.COLOR_BGR2Lab)[0, 0].astype(float)


def hex_of(lab) -> str:
    import cv2

    bgr = cv2.cvtColor(np.array([[lab]], np.float32), cv2.COLOR_Lab2BGR)[0, 0]
    r, g, b = (int(round(255 * float(np.clip(c, 0, 1)))) for c in bgr[::-1])
    return f"#{r:02x}{g:02x}{b:02x}"


def greenish(hsv: np.ndarray) -> np.ndarray:
    """Pixels that could be grass (HSV, OpenCV): green to yellow-green, coloured, not dark."""
    return (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 50) & (hsv[..., 2] > 40)


def turf_colour(image: np.ndarray, box) -> np.ndarray | None:
    """The Lab colour of the turf around a player's feet (beside the box, low down), None when too little is seen."""
    import cv2

    x1, y1, x2, y2 = (int(round(v)) for v in box)
    w, h = x2 - x1, y2 - y1
    r0, r1 = max(y2 - h // 4, 0), min(y2 + h // 6, image.shape[0])
    c0, c1 = max(x1 - w, 0), min(x2 + w, image.shape[1])
    if r1 - r0 < 2 or c1 - c0 < 2:
        return None
    area = image[r0:r1, c0:c1]
    outside = np.ones(area.shape[:2], bool)
    outside[max(y1 - r0, 0) : max(y2 - r0, 0), max(x1 - c0, 0) : max(x2 - c0, 0)] = False
    grass = outside & greenish(cv2.cvtColor(area, cv2.COLOR_BGR2HSV))
    if grass.sum() < 20:
        return None
    return np.median(cv2.cvtColor(area.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[grass], axis=0)


def torso_pixels(image: np.ndarray, box, turf: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Lab and HSV pixels (N, 3) of the torso in a box (x1, y1, x2, y2), grass left out: the green pixels close to
    the turf colour around the feet when it is given (a bright yellow-green bib stays), all green pixels otherwise."""
    import cv2

    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    top, bottom, left, right = TORSO
    r0, r1 = max(int(round(y1 + top * h)), 0), min(int(round(y1 + bottom * h)), image.shape[0])
    c0, c1 = max(int(round(x1 + left * w)), 0), min(int(round(x1 + right * w)), image.shape[1])
    if r1 - r0 < 2 or c1 - c0 < 2:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    crop = image[r0:r1, c0:c1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    grass = greenish(hsv)
    if turf is not None:
        grass &= np.linalg.norm((lab - turf) * WEIGHTS, axis=1) < TURF_NEAR
    return lab[~grass], hsv[~grass]


def torso_lab(image: np.ndarray, box, turf: np.ndarray | None = None) -> np.ndarray:
    """Lab pixels (N, 3) of the torso in a box (x1, y1, x2, y2), grass left out (see torso_pixels)."""
    return torso_pixels(image, box, turf)[0]


def colour_hist(hsv: np.ndarray) -> np.ndarray:
    """The colours of some pixels (HSV, OpenCV) as shares: HUE_BINS hues x (pale, vivid), then 4 greys from dark to
    light for the pixels without a clear hue. A bib over a shirt is two colours, both kept."""
    hsv = np.asarray(hsv, int).reshape(-1, 3)
    if not len(hsv):
        return np.zeros(HIST_SIZE)
    grey = (hsv[:, 1] < 40) | (hsv[:, 2] < 50)
    coloured = (hsv[:, 0] * HUE_BINS // 180) * 2 + (hsv[:, 1] >= 120)
    index = np.where(grey, 2 * HUE_BINS + np.minimum(hsv[:, 2] // 64, 3), coloured)
    return np.bincount(index, minlength=HIST_SIZE)[:HIST_SIZE] / len(index)


def vivid_bins(lab) -> tuple[int, ...]:
    """The bins of colour_hist holding the vivid pixels of a colour's hue (and of the next hue when it is close to
    the edge between them)."""
    import cv2

    bgr = cv2.cvtColor(np.array([[lab]], np.float32), cv2.COLOR_Lab2BGR)
    hue = int(cv2.cvtColor((np.clip(bgr, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)[0, 0, 0])
    width = 180 // HUE_BINS
    found = {hue // width}
    if hue % width < 4:
        found.add((hue // width - 1) % HUE_BINS)
    if hue % width >= width - 4:
        found.add((hue // width + 1) % HUE_BINS)
    return tuple(2 * b + 1 for b in sorted(found))


def hidden_share(box, others: list) -> float:
    """Share of the torso of `box` covered by a box standing in front of it (feet lower in the image)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    top, bottom, left, right = TORSO
    t = (x1 + left * w, y1 + top * h, x1 + right * w, y1 + bottom * h)
    area = max((t[2] - t[0]) * (t[3] - t[1]), 1e-9)
    worst = 0.0
    for o in others:
        if o[3] <= y2:  # feet higher in the image: behind, does not hide this one
            continue
        iw = min(t[2], o[2]) - max(t[0], o[0])
        ih = min(t[3], o[3]) - max(t[1], o[1])
        if iw > 0 and ih > 0:
            worst = max(worst, iw * ih / area)
    return worst


@dataclass
class TrackColour:
    samples: list = field(default_factory=list)  # one median Lab per crop
    frames: list = field(default_factory=list)  # the frame of each crop
    crops: list = field(default_factory=list)  # (frame, small image) for the sheet
    hists: list = field(default_factory=list)  # the colours of each crop (colour_hist)


def plan_samples(
    rows: dict[int, np.ndarray], frames: dict[int, list], keep: set[int], on: set[int] | None = None
) -> dict[int, list]:
    """Which crops to take: frame -> [(track_id, box)], every SAMPLE_S seconds of each kept track, the torso not
    hidden. rows = track_id -> array (frame, time, x1, y1, x2, y2); frames = frame -> every person box. `on`: the
    frames to take them from (frames.shared), the same for every track; None: any frame. A track the grid gives no crop
    (shorter than its step, or hidden on each of its frames there) takes them from its own frames, as without it."""
    plan = defaultdict(list)
    for tid in keep:
        taken = _samples(rows[tid], frames, on) if on is not None else []
        for frame, box in taken or _samples(rows[tid], frames, None):
            plan[frame].append((tid, box))
    return plan


def _samples(rows: np.ndarray, frames: dict[int, list], on: set[int] | None) -> list:
    out, last = [], -1e9
    soon = SAMPLE_S - (GRID_S / 2 if on is not None else 0.0)  # on the grid, a frame or so short of SAMPLE_S is fine
    for frame, time, *box in rows:
        if time - last < soon or (on is not None and int(frame) not in on):
            continue
        others = [b for b in frames[int(frame)] if tuple(b) != tuple(box)]
        if hidden_share(box, others) > HIDDEN_SHARE:
            continue
        out.append((int(frame), box))
        last = time
    return out


def read_colours(video: Path, plan: dict[int, list], crops_every: int = 20) -> dict[int, TrackColour]:
    """Reads the video once and measures the torso colour of each planned crop (keeps one image every
    `crops_every` crops, for the sheet). Only the planned frames become pictures (frames.py)."""
    import cv2

    from .frames import frames

    colours = defaultdict(TrackColour)
    for frame_no, image in frames(video, plan):
        for tid, box in plan[frame_no]:
            pixels, hsv = torso_pixels(image, box, turf_colour(image, box))
            if len(pixels) < 4:
                continue
            colour = colours[tid]
            if len(colour.samples) % crops_every == 0:
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                crop = image[max(y1, 0) : y2, max(x1, 0) : x2]
                if crop.size:
                    colour.crops.append((frame_no, cv2.resize(crop, (32, 64))))
            colour.samples.append(np.median(pixels, axis=0))
            colour.frames.append(frame_no)
            colour.hists.append(colour_hist(hsv))
    return dict(colours)


def distance(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Colour distances (N, K), lightness counted for half: shadows change it much more than the hue."""
    return np.linalg.norm((np.asarray(points)[:, None] - np.asarray(centres)[None]) * WEIGHTS, axis=2)


def hue_distance(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Distances (N, K) on the hue alone (a, b): white and grey have the same hue, blue and black do not."""
    return np.linalg.norm(np.asarray(points)[:, None, 1:] - np.asarray(centres)[None, :, 1:], axis=2)


def angle_gap(lab1, lab2) -> float:
    """Difference of hue angle between two colours, in degrees (0 to 180)."""
    gap = abs(np.degrees(np.arctan2(lab1[2], lab1[1]) - np.arctan2(lab2[2], lab2[1]))) % 360
    return float(min(gap, 360 - gap))


def same_hue(lab1, lab2, max_gap: float = 45.0, min_chroma: float = 10.0) -> bool:
    """Two coloured (not white, grey or black) colours of about the same hue: a dull blue and a bright blue."""
    return (
        np.hypot(lab1[1], lab1[2]) > min_chroma
        and np.hypot(lab2[1], lab2[2]) > min_chroma
        and angle_gap(lab1, lab2) < max_gap
    )


def strayed(named, found) -> bool:
    """A colour of the match file that k-means carried to another hue, or through grey to the other side of it (a
    sky blue referee ending as the grey-brown that blue shirts with yellow sleeves average to). A paler colour of
    the same hue has not strayed: the camera sees a "blue" bib greyish blue."""
    if np.hypot(named[1], named[2]) <= 10:
        return False
    if np.hypot(found[1], found[2]) > 10:
        return not same_hue(named, found)
    return float(named[1] * found[1] + named[2] * found[2]) < 0


def worn_hues(samples: np.ndarray) -> np.ndarray:
    """The hues of colour_hist (0 to HUE_BINS - 1) in which the median colours of some crops fall, CLOSE_BIN of
    them at least: the hues those players wear, as the pixels show them."""
    import cv2

    samples = np.asarray(samples, float).reshape(-1, 3)
    bgr = cv2.cvtColor(samples[None].astype(np.float32), cv2.COLOR_Lab2BGR)
    hsv = cv2.cvtColor((np.clip(bgr, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)[0]
    share = np.bincount(hsv[:, 0].astype(int) * HUE_BINS // 180, minlength=HUE_BINS) / max(len(hsv), 1)
    return np.flatnonzero(share >= CLOSE_BIN)


def close_hues(samples: np.ndarray, hists: np.ndarray, teams: list[tuple[str, np.ndarray | None]]) -> dict:
    """Examples of each team, {team: {"lab": (N, 3), "hist": (N, HIST_SIZE), "hues": bins}}, when the match file
    gives the two teams colours of about the same hue (blue and purple, red and orange) and the hues of the crops
    fall in two groups: the crops clearly in one group, the team whose colour comes first on the colour wheel
    getting the group that comes first. "hues": the hues of colour_hist (0 to HUE_BINS - 1) in which the median
    colours of those crops fall, CLOSE_BIN of them at least: the hues that team wears, as the pixels show them. {} when the colours are not of the same hue (the palette tells them apart) or when no two
    groups are found (one team seen, or colours that differ by their lightness: the palette again).
    `samples`: the median colour of every crop, `hists`: its colours (colour_hist), `teams`: [(id, Lab)] x 2."""
    (first, lab1), (second, lab2) = teams
    samples, hists = np.asarray(samples, float).reshape(-1, 3), np.asarray(hists, float).reshape(-1, HIST_SIZE)
    if lab1 is None or lab2 is None or not same_hue(lab1, lab2) or len(samples) != len(hists):
        return {}
    hue1, hue2 = (float(np.degrees(np.arctan2(lab[2], lab[1]))) for lab in (lab1, lab2))
    half = ((hue2 - hue1 + 180.0) % 360.0 - 180.0) / 2  # from the first colour's hue to the middle of the two
    if abs(half) < 1.0:
        return {}
    hue = np.degrees(np.arctan2(samples[:, 2], samples[:, 1]))
    offset = (hue - (hue1 + half) + 180.0) % 360.0 - 180.0  # of each crop from that middle, -180 to 180
    coloured = (np.hypot(samples[:, 1], samples[:, 2]) >= CLOSE_CHROMA) & (np.abs(offset) <= abs(half) + CLOSE_SPAN)
    if coloured.sum() < 2 * MIN_EXAMPLES:
        return {}
    among = offset[coloured]
    centres = np.array([-half, half])
    for _ in range(30):  # two groups of hues, started from the hues of the two colours; each group's middle is its
        nearer = np.abs(among[:, None] - centres[None]).argmin(axis=1)  # median: skin and other shirts make a
        if not ((nearer == 0).any() and (nearer == 1).any()):  # long tail on one side, that pulls a mean
            return {}
        moved = np.array([np.median(among[nearer == k]) for k in (0, 1)])
        if np.allclose(moved, centres):
            break
        centres = moved
    gap, cut = abs(centres[1] - centres[0]), centres.mean()
    middles = [int((np.abs(among - c) < gap / 6).sum()) for c in centres]
    between = int((np.abs(among - cut) < gap / 6).sum())
    if (
        gap < CLOSE_GAP
        or np.bincount(nearer, minlength=2).min() < CLOSE_SHARE * len(among)
        or between > CLOSE_DIP * min(middles)
    ):
        return {}
    out = {}
    for k, team in enumerate((first, second)):  # clearly in a group: nearer to its middle than to the cut
        sure = (
            coloured
            & (np.abs(offset - centres[k]) < np.abs(offset - centres[1 - k]))
            & (np.abs(offset - cut) >= gap / 4)
        )
        out[team] = {"lab": samples[sure], "hist": hists[sure], "hues": worn_hues(samples[sure])}
    return out if min(len(e["lab"]) for e in out.values()) >= MIN_EXAMPLES else {}


def own_colours(samples: np.ndarray, hists: np.ndarray, pal: "Palette") -> dict:
    """Examples of each team taken from the palette itself, as `close_hues` gives them, when the two teams have a
    colour each and the palette left crops in colours of no team: the crops it put in each team's colour. A shirt
    of two colours (blue with yellow sleeves, red with orange sides) has no one colour: seen from the side or in
    the shade its median falls between the two, in a "colour" of its own, while its pixels still show the hues of
    its team. {} when there is nothing to tell (no colour of no team, a team without a colour, too few crops)."""
    samples, hists = np.asarray(samples, float).reshape(-1, 3), np.asarray(hists, float).reshape(-1, HIST_SIZE)
    teams = [k for k, (t, role, group) in enumerate(pal.names) if role == "player" and group == t]
    stray = any(role == "unknown" for _, role, _ in pal.names)
    if pal.mixed or len(teams) != 2 or not stray or len(samples) != len(hists):
        return {}
    label = pal.classify(samples)
    out = {}
    for k in teams:
        sure = label == k
        if sure.sum() < MIN_EXAMPLES:
            return {}
        if sure.sum() > OWN_MOST:  # enough to know a team's looks: every crop is compared with each of them
            sure = np.flatnonzero(sure)[np.random.default_rng(0).choice(int(sure.sum()), OWN_MOST, replace=False)]
        coloured = samples[sure][np.hypot(samples[sure][:, 1], samples[sure][:, 2]) >= CLOSE_CHROMA]
        out[pal.names[k][0]] = {"lab": samples[sure], "hist": hists[sure], "hues": worn_hues(coloured)}
    return out


def kmeans(points: np.ndarray, centres: np.ndarray, rounds: int = 30, fixed=0) -> np.ndarray:
    """k-means from the given starting centres; `fixed` = how many of the first ones stay put, or a mask of those
    that do. Returns the final centres."""
    centres = np.asarray(centres, float).copy()
    if np.ndim(fixed) == 0:
        fixed = np.arange(len(centres)) < int(fixed)
    fixed = np.asarray(fixed, bool)
    for _ in range(rounds):
        label = np.argmin(distance(points, centres), axis=1)
        moved = np.array(
            [
                points[label == k].mean(axis=0) if (label == k).any() and not fixed[k] else centres[k]
                for k in range(len(centres))
            ]
        )
        if np.allclose(moved, centres):
            break
        centres = moved
    return centres


def crops_of(samples: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """How many crops each colour gathers, each crop going to the nearest."""
    return np.bincount(np.argmin(distance(samples, centres), axis=1), minlength=len(centres))


def extra_colours(points: np.ndarray, min_size: int) -> list[np.ndarray]:
    """Compact groups of colour among crops that fit no known colour (goalkeepers in their own colour, a
    referee): the densest crop's neighbourhood, again and again, while big enough."""
    if len(points) > 2000:  # the search compares every pair: keep it small on long matches
        keep = np.random.default_rng(0).choice(len(points), 2000, replace=False)
        min_size = max(3, int(min_size * 2000 / len(points)))
        points = points[keep]
    found, left = [], points
    while len(left) >= min_size:
        d = distance(left, left)
        near = d < EXTRA_RADIUS
        best = int(np.argmax(near.sum(axis=1)))
        if near[best].sum() < min_size:
            break
        found.append(left[near[best]].mean(axis=0))
        left = left[~near[best]]
    return found


def modes(points: np.ndarray, most: int = MODES, share: float = MODE_SHARE) -> list[np.ndarray]:
    """The main colours of some crops (a team's examples): one, or a few when they fall apart (a red shirt in the
    light and in the shade, a team in odd shirts), each at least `share` of them; the biggest first."""
    points = np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return []
    starts = [np.median(points, axis=0)]
    for _ in range(most - 1):  # each next start: the crop furthest from those chosen
        far = distance(points, np.array(starts)).min(axis=1)
        if far.max() < EXTRA_RADIUS:
            break
        starts.append(points[int(np.argmax(far))])
    centres = kmeans(points, np.array(starts))
    label = np.argmin(distance(points, centres), axis=1)
    sizes = np.bincount(label, minlength=len(centres)) / len(points)
    kept = [centres[k] for k in np.argsort(-sizes) if sizes[k] >= share]
    return kept or [np.median(points, axis=0)]


def unique_group(base: str, names: list) -> str:
    """A group name not used yet: A-red, then A-red2..."""
    group, n = base, 2
    while any(g == group for *_, g in names):
        group, n = f"{base}{n}", n + 1
    return group


@dataclass
class Palette:
    """The colours found: one per team, one per colour the match file gives (goalkeepers, referee), then the other
    colours seen often enough: `B-yellow` when team B has no colour of its own (odd shirts: everything that is not
    team A is team B), `other-yellow` otherwise."""

    names: list  # (team, role, group) per colour
    centres: np.ndarray  # Lab per colour
    spread: np.ndarray  # typical distance of a crop to its colour
    mixed: str | None = None  # the team without a colour of its own, if any
    bib: str | None = None  # the other team, when its colour has a hue: its bib tells its players
    bib_bins: tuple = ()  # the colour_hist bins of the bib's hue (vivid)
    given: frozenset = frozenset()  # the colours the owner gave for this camera (indices): never overruled

    def classify(self, samples: np.ndarray) -> np.ndarray:
        """Index of the colour of each crop, -1 for a crop far from every colour."""
        d = distance(samples, self.centres)
        best = np.argmin(d, axis=1)
        far = d[np.arange(len(d)), best] > np.maximum(OTHER_SPREAD * self.spread[best], OTHER_MIN)
        return np.where(far, -1, best)

    def by_bib(self, labels: np.ndarray, hists: np.ndarray) -> np.ndarray:
        """One team in bibs, the other in anything: the crops of a team's players go to the bib team when they show
        enough of the bib's hue, to the other team otherwise. Goalkeeper and referee colours, people shown as not
        players and the colours the owner gave stay as they are."""
        if not self.bib or not self.mixed:
            return labels
        share = np.asarray(hists, float).reshape(len(labels), -1)[:, list(self.bib_bins)].sum(axis=1)
        wears = steady(share >= BIB_SHARE, BIB_STEADY)
        main = {t: k for k, (t, role, group) in enumerate(self.names) if group == t}
        out = np.array(labels)
        for i, label in enumerate(labels):
            if label in self.given:
                continue
            team = self.names[label][0] if label >= 0 else None
            if label >= 0 and (self.names[label][1] != "player" or team not in (self.bib, self.mixed)):
                continue
            if wears[i] and team != self.bib:
                out[i] = main[self.bib]
            elif not wears[i] and team != self.mixed:
                out[i] = main[self.mixed]
        return out


def steady(flags: np.ndarray, shortest: int) -> np.ndarray:
    """Runs of fewer than `shortest` values between two runs of the other value take that value, shortest first."""
    flags = np.array(flags, bool)
    while True:
        edges = np.flatnonzero(np.diff(flags.astype(int))) + 1
        starts, ends = np.r_[0, edges], np.r_[edges, len(flags)]
        inner = [(e - s, s, e) for s, e in zip(starts[1:-1], ends[1:-1]) if e - s < shortest]
        if not inner:
            return flags
        _, s, e = min(inner)
        flags[s:e] = ~flags[s:e]


def palette(
    samples: np.ndarray,
    teams: list[tuple[str, np.ndarray | None]],
    known: list[tuple[str, str, str, np.ndarray]] | None = None,
    examples: dict[str, np.ndarray] | None = None,
    seen: dict[str, list] | None = None,
    close: tuple = (),
) -> Palette:
    """Finds the shirt colours from all the crops. teams = [(id, Lab from the match file or None)] x 2; known =
    other colours the match file gives, as (team or "other", role, group, Lab): goalkeepers, a referee.
    What the owner showed for this camera comes first and stays put: `seen` = {team id or "other": [Lab]}, colours
    given in the interface; `examples` = {team id or "other": crops (N, 3)} of the players they named. A team shown
    this way gets one colour per main colour of what was shown (A, then A-red, A-grey...); "other" means not a
    player (group `outsider`). `close`: the teams whose examples the step found itself (`close_hues`): they wear
    one colour each, so another colour seen often is not theirs, however close (a goalkeeper in red)."""
    known = known or []
    seen = {t: [np.asarray(c, float) for c in v] for t, v in (seen or {}).items() if len(v)}
    examples = {t: np.asarray(v, float).reshape(-1, 3) for t, v in (examples or {}).items() if len(v)}
    samples = np.asarray(samples, float).reshape(-1, 3)
    shown = {}  # team or "other" -> the colours shown: given ones, then the main colours of the examples
    for t in sorted(set(seen) | set(examples)):
        centres = list(seen.get(t, []))
        for c in modes(examples[t]) if t in examples else []:
            if not centres or distance(c[None], np.array(centres)).min() > EXTRA_RADIUS:
                centres.append(c)
        shown[t] = centres
    have = {t: [lab] for t, lab in teams if lab is not None}
    have.update({t: shown[t] for t, _ in teams if t in shown})
    # one team with a colour, the other without: the other one wears anything else (odd shirts), even when some of
    # its players were shown (those are some of its colours, not all); no colour in the match file at all: the team
    # not shown, if only one is
    sheet = [t for t, lab in teams if lab is not None]
    if len(sheet) == 1:
        mixed = next(t for t, _ in teams if t != sheet[0])
    elif not sheet and len([t for t, _ in teams if t in shown]) == 1:
        mixed = next(t for t, _ in teams if t not in shown)
    else:
        mixed = None
    # the team with a colour, when the other wears anything and that colour has a hue: its bib tells its players
    bib, bins = None, ()
    if mixed and len(sheet) == 1:
        lab = next(lab for t, lab in teams if t == sheet[0])
        if np.hypot(lab[1], lab[2]) >= BIB_CHROMA:
            bib, bins = sheet[0], vivid_bins(lab)
    names, starts, fixed, given = [], [], [], set()
    for k, (t, lab) in enumerate(teams):
        if t in shown:
            for n, c in enumerate(shown[t]):
                if n < len(seen.get(t, [])):
                    given.add(len(names))
                names.append((t, "player", t if n == 0 else unique_group(f"{t}-{colour_name(c)}", names)))
                starts.append(c)
                fixed.append(True)
            continue
        others = [c for u, found in have.items() if u != t for c in found]
        if lab is None and t == mixed and others and len(samples):
            # start from the commonest colour among the half of the crops least like the other team (the main
            # colour of the odd shirts, not a rare one)
            far = distance(samples, np.vstack(others)).min(axis=1)
            half = samples[far >= np.median(far)]
            found = extra_colours(half, max(3, len(half) // 20))
            lab = found[0] if found else np.median(half, axis=0)
        elif lab is None:  # no colour at all: start from the lightest / darkest crops
            lab = np.percentile(samples, 90 if k == 0 else 10, axis=0) if len(samples) else np.zeros(3)
        names.append((t, "player", t))
        starts.append(lab)
        fixed.append(False)
    first_known = len(starts)
    for t, role, group, lab in known:
        names.append((t, role, group))
        starts.append(lab)
        fixed.append(False)
    last_known = len(starts)
    for c in shown.get("other", []):  # shown as "not a player": a referee, the public, the next pitch
        names.append(("other", "outsider", unique_group("outsider", names)))
        starts.append(c)
        fixed.append(True)
    if not len(samples):
        return Palette(
            names, np.array(starts, float), np.full(len(starts), OTHER_MIN), mixed, bib, bins, frozenset(given)
        )
    centres = kmeans(samples, np.array(starts), fixed=np.array(fixed))
    min_size = max(EXTRA_MIN, int(EXTRA_SHARE * len(samples)))
    back = set()  # the colours put back: they are where the match file says, not yet where their crops are
    # a team left without crops: its name is so far from what the camera sees (a "blue" for navy shirts) that
    # another colour of the match file, a referee's, was nearer to every one of them and took the whole team. One
    # person's colour does not lead a team's: the teams are found first, alone, then the others from their names
    lost = [k for k in np.flatnonzero(crops_of(samples, centres)[:first_known] < min_size) if not fixed[k]]
    if lost and first_known < last_known:
        alone = kmeans(samples, np.array(starts[:first_known]), fixed=np.array(fixed[:first_known]))
        held = np.array(fixed) | (np.arange(len(starts)) >= first_known)
        again = kmeans(samples, np.vstack([alone, starts[first_known:]]), fixed=held)
        if (crops_of(samples, again)[lost] >= min_size).all():
            centres = again
            back.update(range(first_known, last_known))
    # a colour of the match file keeps its hue: k-means can carry the red of a goalkeeper, seen on few crops, onto
    # the yellow of the assistant referees, seen on many. Such a colour goes back where the match file puts it:
    # what it had gathered is then a colour seen often that fits no known one, found again below with the others,
    # and the named colour is looked for among them
    for k in range(first_known, last_known):
        if strayed(starts[k], centres[k]):
            centres[k] = starts[k]
            back.add(k)
    stray = samples[hue_distance(samples, centres).min(axis=1) > EXTRA_HUE]
    extras = extra_colours(stray, min_size)
    if extras:  # the colours so far stay put; an extra colour that drifts back to one of them is dropped
        count = len(centres)
        moved = kmeans(samples, np.vstack([centres, extras]), fixed=count)[count:]
        members = np.argmin(distance(samples, np.vstack([centres, moved])), axis=1)
        extras = [
            c
            for k, c in enumerate(moved)
            if hue_distance(c[None], centres).min() > EXTRA_HUE and (members == count + k).sum() >= min_size
        ]
        # a colour found with the hue of a colour of the match file (goalkeeper, referee) is that person: the camera
        # sees it washed out (a "blue" bib looks greyish blue), so its centre replaces the named colour
        hued = [centres[j] for j in range(first_known) if np.hypot(centres[j][1], centres[j][2]) > 10]
        for k in range(first_known, last_known):
            close = [i for i, c in enumerate(extras) if same_hue(c, centres[k])]
            if k in back:
                # put back: its crops are the colour found nearest to it with its hue, whatever fell on the name
                # itself; not a colour nearer to a team's hue (that team's shirts in the shade)
                close = [
                    i
                    for i in close
                    if all(angle_gap(extras[i], centres[k]) <= angle_gap(extras[i], team) for team in hued)
                ]
                if close:
                    centres[k] = extras.pop(
                        min(close, key=lambda i: float(distance(extras[i][None], centres[k][None])[0, 0]))
                    )
            elif close and (members == k).sum() < min_size:  # it found no crops of its own
                centres[k] = extras.pop(min(close, key=lambda i: angle_gap(extras[i], centres[k])))
        if extras:
            centres = np.vstack([centres, extras])
        team_shown = [(t, c) for t, found in shown.items() if t != "other" and t not in close for c in found]
        for c in extras:
            # a colour of its own: the team the owner showed a colour close to, else the team without a colour
            gaps = [(float(distance(c[None], tc[None])[0, 0]), t) for t, tc in team_shown]
            if gaps and min(gaps)[0] < EXTRA_OWN:
                owner, role = min(gaps)[1], "player"
            else:
                owner, role = (mixed, "player") if mixed else ("other", "unknown")
            names.append((owner, role, unique_group(f"{owner}-{colour_name(c)}", names)))
    d = distance(samples, centres)
    label = np.argmin(d, axis=1)
    spread = np.array(
        [np.median(d[label == k, k]) if (label == k).any() else OTHER_MIN / OTHER_SPREAD for k in range(len(centres))]
    )
    return Palette(names, centres, spread, mixed, bib, bins, frozenset(given))


def colour_name(lab) -> str:
    """A plain English name for a colour seen by the camera: white, grey, black, or the nearest hue."""
    if np.hypot(lab[1], lab[2]) < 12:
        return "white" if lab[0] > 70 else "black" if lab[0] < 35 else "grey"
    hues = ("red", "orange", "yellow", "green", "blue", "purple", "pink")
    return min(hues, key=lambda h: angle_gap(lab, lab_of(h)))


REFEREES_AT_ONCE = 1  # at most this many people referee in the middle of the pitch at the same time (and one
#                       assistant along each long side: `along_side`). More pieces in the referee's colour at once
#                       are players of a team whose shirt looks like it (16 Dec, wide 4K: navy blue against a black
#                       referee, 8.3 "referees" seen at once on average, up to 17, more than half of the blue team's
#                       time set aside)
REFEREE_FREE = 0.8  # a piece stays the referee when those kept before leave room for it this share of its time
REFEREE_ALIKE = 2.0  # away from the long sides, this many people at once on average in the referee's colour: a team
#                      wears nearly the same, and somebody of it along a line is no assistant (three matches, the
#                      referee's colour said right or nearly: 1.0 to 1.1; said black or navy, near a team's: 3.8 to 7)
REFEREE_SURE = 0.5  # a colour this much nearer the referee's than any team's (share of the gap) is his shirt: an
#                     assistant too, away from the line when the pitch is misplaced (28 Dec, wide 4K: 13 m, for 5 s)


def referees_at_once(
    pieces: list["Piece"],
    pal: "Palette",
    team_ids: set[str],
    at_most: int = REFEREES_AT_ONCE,
    side_of=None,
    still=None,
) -> int:
    """Keeps at most `at_most` pieces in the referee's colour at each instant: the most like that colour first (the
    gap to the referee's colour against the gap to the nearest team's), the others go to the team whose colour is
    nearest. `side_of(piece)` = the long side it runs along (`along_side`), None elsewhere; not given: a pitch
    without assistants. An assistant referee wears the referee's shirt: one is kept at a time on each side, and
    takes the referee's place only where it is free. Then, of those left, who stands still on a line (`still(piece)`:
    a coach, the public) is set aside as `sideline`. None of this when a team wears nearly the referee's colour
    (REFEREE_ALIKE). Returns how many pieces went to a team. Nothing to do without a referee colour in the palette."""
    referee = [k for k, (_, role, _) in enumerate(pal.names) if role == "referee"]
    team = {
        group: k for k, (t, role, group) in enumerate(pal.names) if role == "player" and t in team_ids and group == t
    }
    found = [p for p in pieces if p.role == "referee" and p.lab is not None]
    if not referee or not team or not found:
        return 0
    ref = pal.centres[referee[0]][None]
    teams = np.array([pal.centres[k] for k in team.values()])
    names = list(team)

    def gaps(p: "Piece") -> tuple[float, float]:
        """How far its colour is from the referee's, and from the nearest team's."""
        lab = np.asarray(p.lab, float)[None]
        return float(distance(lab, ref)[0, 0]), float(distance(lab, teams).min())

    def margin(p: "Piece") -> float:
        to_referee, to_team = gaps(p)
        return to_referee - to_team

    found.sort(key=lambda p: (margin(p), -(p.last_frame - p.first_frame)))
    end = max(p.last_frame for p in found) + 1
    sides = {id(p): side_of(p) if side_of else None for p in found}
    middle = np.zeros(end + 1, int)  # how many wear the referee's colour away from the long sides, frame by frame
    for p in found:
        if sides[id(p)] is None:
            middle[p.first_frame : p.last_frame + 1] += 1
    assistants = side_of is not None and not (middle.any() and middle[middle > 0].mean() >= REFEREE_ALIKE)
    if not assistants:
        sides = dict.fromkeys(sides)
    room = {None: at_most, 0: 1, 1: 1}  # who can be kept at once: in the middle, along each side
    taken = {place: np.zeros(end + 1, int) for place in room}

    def keep(p: "Piece", places) -> bool:
        """Kept as the referee, in the first of these places with room for it."""
        for place in places:
            span = taken[place][p.first_frame : p.last_frame + 1]
            if np.mean(span < room[place]) >= REFEREE_FREE:
                span += 1
                return True
        return False

    # the referee first: who runs along a side does not take his place
    left = [p for p in found if sides[id(p)] is None and not keep(p, (None,))]
    left += [p for p in found if sides[id(p)] is not None and not keep(p, (sides[id(p)], None))]
    changed = 0
    for p in left:
        if assistants:
            to_referee, to_team = gaps(p)
            if to_referee <= REFEREE_SURE * to_team and keep(p, (0, 1)):
                continue
            if still is not None and still(p):
                p.team, p.role, p.group = "other", "sideline", "sideline"
                continue
        nearest = names[int(np.argmin(distance(np.asarray(p.lab, float)[None], teams)[0]))]
        p.team, p.role, p.group = nearest, "player", nearest
        changed += 1
    return changed


@dataclass
class Piece:
    track_id: int
    first_frame: int
    last_frame: int
    team: str  # a team id of the match file, "other" or "unknown" (no crop could be measured)
    role: str  # "player", "goalkeeper", "referee" (colours of the match file), "sideline" or "unknown"
    confidence: float  # share of the piece's crops that have its colour
    lab: np.ndarray | None
    samples: int
    group: str = ""  # the colour: a team id, "<team>-goalkeeper", "referee", "other1", "other2"..., "other",
    #                   "sideline"


def vote(labels: np.ndarray, window: int = SMOOTH) -> np.ndarray:
    """Majority vote over a sliding window (odd), to ignore a single odd crop."""
    if len(labels) < 3:
        return labels
    half = window // 2
    out = labels.copy()
    for i in range(len(labels)):
        values, counts = np.unique(labels[max(0, i - half) : i + half + 1], return_counts=True)
        out[i] = values[np.argmax(counts)]
    return out


def cut(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Runs of one colour along a track: (first index, last index, label). Runs shorter than MIN_RUN crops are
    joined to the previous run (or the next one, at the start)."""
    labels = vote(labels)
    runs = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append([start, i - 1, int(labels[start])])
            start = i
    merged = []
    for run in runs:
        if merged and (run[1] - run[0] + 1 < MIN_RUN or merged[-1][2] == run[2]):
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    if len(merged) > 1 and merged[0][1] - merged[0][0] + 1 < MIN_RUN:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    return [tuple(r) for r in merged]


def pieces_of(
    tid: int, track_frames: np.ndarray, colour: TrackColour | None, pal: Palette, shown: "Shown | None" = None
) -> list[Piece]:
    """Cuts a track where its colour changes for good; one Piece per run of one colour. With crops shown by the
    owner (`shown`), a crop that looks like those of a team goes to that team, whatever the palette says."""
    first, last = int(track_frames[0]), int(track_frames[-1])
    if colour is None or not colour.samples:
        return [Piece(tid, first, last, "unknown", "unknown", 0.0, None, 0, "unknown")]
    samples, frames = np.array(colour.samples), np.array(colour.frames)
    raw = pal.classify(samples)
    if shown is not None and shown.ready and len(colour.hists) == len(samples):
        index = {t: k for k, (t, role, group) in enumerate(pal.names) if group == t}
        index.update({"other": k for k, (t, role, _) in enumerate(pal.names) if role == "outsider"})
        learnt, _ = shown.classify(np.array(colour.hists))
        # examples found by the step itself (two teams of close hues) only tell the crops showing those hues
        # apart: a referee, a goalkeeper or the public keep the colour the palette found for them
        wears = shown.wears(np.array(colour.hists))
        if shown.unplaced:
            wears &= np.array([r < 0 or pal.names[r][1] == "unknown" for r in raw])
        raw = np.array([index.get(c, r) if c is not None and w else r for c, r, w in zip(learnt, raw, wears)])
    if pal.bib and len(colour.hists) == len(samples):
        raw = pal.by_bib(raw, np.array(colour.hists))
    out = []
    runs = cut(raw)
    for n, (i, j, label) in enumerate(runs):
        lo = first if n == 0 else (int(frames[runs[n - 1][1]]) + int(frames[i])) // 2 + 1
        hi = last if n == len(runs) - 1 else (int(frames[j]) + int(frames[runs[n + 1][0]])) // 2
        if label >= 0:
            team, role, group = pal.names[label]
        elif pal.mixed:  # like no colour seen often: not the team with a colour, so the one without
            team, role, group = pal.mixed, "player", pal.mixed
        else:
            team, role, group = "other", "unknown", "other"
        out.append(
            Piece(
                tid,
                lo,
                hi,
                team,
                role,
                float((raw[i : j + 1] == label).mean()),
                np.median(samples[i : j + 1], axis=0),
                j - i + 1,
                group,
            )
        )
    return out


def on_sideline(
    metres: np.ndarray,
    times: np.ndarray,
    width_m: float,
    length_m: float | None = None,
    goal_width_m: float = 0.0,
    beside_m: float | None = None,
) -> bool:
    """Stands on a long side all along and hardly moves: a coach, a substitute, a spectator at the boards. With
    `length_m` (a pitch open all around: reduced or full-size), on a short side too, away from the goal and its
    area, where the goalkeeper stands (`beside_m` past a post: formats.py; a full-size pitch's by default): the
    public behind a goal line."""
    if len(times) < 2 or times[-1] - times[0] < 1:
        return False
    near = np.minimum(np.abs(metres[:, 1]), np.abs(width_m - metres[:, 1])) < SIDELINE_M
    if length_m:
        if beside_m is None:
            beside_m = PITCHES[FULL].keeper_beside_m
        end = np.minimum(np.abs(metres[:, 0]), np.abs(length_m - metres[:, 0])) < SIDELINE_M
        near |= end & (np.abs(metres[:, 1] - width_m / 2) > goal_width_m / 2 + beside_m)
    path = np.linalg.norm(np.diff(metres, axis=0), axis=1).sum()
    return near.mean() >= SIDELINE_SHARE and path / (times[-1] - times[0]) < SIDELINE_SPEED


def steady_speed(metres: np.ndarray, times: np.ndarray) -> float:
    """Metres a second along the mean places of each STEADY_S: the way walked, without the shake of the boxes."""
    if len(times) < 2 or times[-1] <= times[0]:
        return 0.0
    step = ((times - times[0]) // STEADY_S).astype(int)
    places = np.array([metres[step == k].mean(axis=0) for k in np.unique(step)])
    return float(np.linalg.norm(np.diff(places, axis=0), axis=1).sum() / (times[-1] - times[0]))


def stands_by(metres: np.ndarray, times: np.ndarray, width_m: float) -> bool:
    """Near a long side nearly all along and hardly moving, the shake of the boxes left out (`steady_speed`). A
    winger waiting for the ball stands like that too: only who wears a colour of no team is set aside for it."""
    if len(times) < 2 or times[-1] - times[0] < 1:
        return False
    near = np.minimum(np.abs(metres[:, 1]), np.abs(width_m - metres[:, 1])) < SIDELINE_M
    return bool(near.mean() >= SIDELINE_SHARE and steady_speed(metres, times) < SIDELINE_SPEED)


def along_side(across: np.ndarray, width_m: float, within_m: float) -> int | None:
    """The long side somebody stays along, standing or running: 0 (y = 0) or 1 (y = `width_m`), None for nobody's.
    Within `within_m` of it for SIDELINE_SHARE of the time: an assistant referee, when he wears the referee's shirt.
    `across` = his y on the pitch, frame by frame (metres)."""
    y = np.asarray(across, float)
    y = y[np.isfinite(y)]
    if not len(y):
        return None
    for side, gap in enumerate((y, width_m - y)):
        if np.mean(gap < within_m) >= SIDELINE_SHARE:
            return side
    return None


def in_front(cut: np.ndarray, metres: np.ndarray, times: np.ndarray) -> bool:
    """Stands in front of a camera that follows play: the bottom of the picture cuts his box (`cut`, per box) much
    of the time and he hardly moves. Whoever films keeps the players whole; a bench, a coach or the public at the
    touchline under the camera are cut, and their feet, not seen, were put on the pitch."""
    if len(times) < 2 or times[-1] - times[0] < 1:
        return False
    return bool(np.mean(cut) >= FRONT_SHARE and steady_speed(metres, times) < SIDELINE_SPEED)


def write(path: Path, pieces: list[Piece]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for p in sorted(pieces, key=lambda p: (p.track_id, p.first_frame)):
            lab = [round(float(v), 1) for v in p.lab] if p.lab is not None else ["", "", ""]
            writer.writerow(
                [
                    p.track_id,
                    p.first_frame,
                    p.last_frame,
                    p.team,
                    p.role,
                    p.group,
                    round(p.confidence, 3),
                    hex_of(p.lab) if p.lab is not None else "",
                    *lab,
                    p.samples,
                ]
            )
    return path


def read(path: Path) -> dict[int, list[dict]]:
    """teams.csv -> {track_id: [pieces in time order]}; {} when the file is not there."""
    if not path.exists():
        return {}
    out = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[int(r["track_id"])].append(
                {
                    **r,
                    "first_frame": int(r["first_frame"]),
                    "last_frame": int(r["last_frame"]),
                    "confidence": float(r["confidence"]),
                    "samples": int(r["samples"]),
                }
            )
    return {t: sorted(v, key=lambda p: p["first_frame"]) for t, v in out.items()}


def team_at(pieces: list[dict], frame: int) -> str | None:
    """The team of a track at a given frame, from its pieces."""
    return next((p["team"] for p in pieces if p["first_frame"] <= frame <= p["last_frame"]), None)


def main_team(pieces: list[dict]) -> str | None:
    """The team a track spends most of its frames in (a team id, not other / unknown / sideline)."""
    span = defaultdict(int)
    for p in pieces:
        if p["role"] in ("player", "goalkeeper"):
            span[p["team"]] += p["last_frame"] - p["first_frame"] + 1
    return max(span, key=span.get) if span else None


def sheet(pieces: list[Piece], colours: dict[int, TrackColour], order: list[str], per_team: int = 30):
    """One row of crops per colour group (biggest pieces first), to check the split by eye."""
    import cv2

    rows = []
    for team in order:
        chosen = sorted((p for p in pieces if p.group == team), key=lambda p: -p.samples)
        crops = []
        for p in chosen:
            crops += [
                img for f, img in colours.get(p.track_id, TrackColour()).crops if p.first_frame <= f <= p.last_frame
            ][:1]
        crops = crops[:per_team]
        row = np.full((84, per_team * 34 + 90, 3), 30, np.uint8)
        cv2.putText(row, team, (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        for i, crop in enumerate(crops):
            row[10:74, 90 + i * 34 : 90 + i * 34 + 32] = crop
        rows.append(row)
    return np.concatenate(rows) if rows else None


def load_people(tracks_csv: Path) -> tuple[dict[int, np.ndarray], dict[int, list]]:
    """Person rows of tracks.csv: per track (frame, time, x1, y1, x2, y2), and every person box per frame
    (followed or not, to know who hides whom)."""
    table = people_table(tracks_csv)
    frames = defaultdict(list)
    for frame, box in zip(table[:, 0].astype(int).tolist(), table[:, 3:7].tolist()):
        frames[frame].append(box)
    followed = table[table[:, 2] >= 0]
    followed = followed[
        np.lexsort(
            (
                followed[:, 6],
                followed[:, 5],
                followed[:, 4],
                followed[:, 3],
                followed[:, 1],
                followed[:, 0],
                followed[:, 2],
            )
        )
    ]
    tracks, starts = np.unique(followed[:, 2], return_index=True)
    rows = {int(t): part[:, [0, 1, 3, 4, 5, 6]] for t, part in zip(tracks, np.split(followed, starts[1:]))}
    return rows, frames


PEOPLE = "people.npz"  # the person rows of tracks.csv, quicker to read again (a match: 115 MB of text, 20 s)


def people_table(tracks_csv: Path) -> np.ndarray:
    """The person rows of tracks.csv: (frame, time, track_id, x1, y1, x2, y2), kept in people.npz next to it."""
    cache = tracks_csv.with_name(PEOPLE)
    if cache.exists() and cache.stat().st_mtime >= tracks_csv.stat().st_mtime:
        try:
            return np.load(cache)["people"]
        except (OSError, KeyError, ValueError):
            pass
    found = []
    with tracks_csv.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        head = next(reader, [])
        at = {name: k for k, name in enumerate(head)}
        if head:
            kind, frame, time, track = at["kind"], at["frame"], at["time"], at["track_id"]
            box = [at[k] for k in ("x1", "y1", "x2", "y2")]
            for r in reader:
                if r[kind] == "person":
                    found.append([float(r[frame]), float(r[time]), float(r[track]), *(float(r[k]) for k in box)])
    table = np.array(found, float).reshape(-1, 7)
    try:  # written whole, then renamed: never half a file (two steps can read it at once)
        part = cache.with_name(f"people.{os.getpid()}.npz")
        np.savez(part, people=table)
        os.replace(part, cache)
    except OSError:
        pass
    return table


def save_colours(path: Path, colours: dict[int, TrackColour], planned: set[int]) -> Path:
    """The crops measured (colour, frame) and the small pictures kept, to classify again without the video."""
    tracks = [t for t, c in colours.items() for _ in c.samples]
    crops = [(t, f, img) for t, c in colours.items() for f, img in c.crops]
    np.savez_compressed(
        path,
        version=np.array(COLOUR_VERSION),
        planned=np.array(sorted(planned), np.int64),
        track=np.array(tracks, np.int64),
        hist=np.array([h for c in colours.values() for h in c.hists], np.float16).reshape(-1, HIST_SIZE),
        frame=np.array([f for c in colours.values() for f in c.frames], np.int64),
        lab=np.array([s for c in colours.values() for s in c.samples], np.float32).reshape(-1, 3),
        crop_track=np.array([t for t, _, _ in crops], np.int64),
        crop_frame=np.array([f for _, f, _ in crops], np.int64),
        crop=np.array([img for *_, img in crops], np.uint8).reshape(-1, 64, 32, 3),
    )
    return path


def load_colours(path: Path, tracks_csv: Path, wanted: set[int]) -> tuple[dict[int, TrackColour], set[int]] | None:
    """The crops measured last time, if they are still good (newer than tracks.csv), and the tracks wanted that were
    not measured then (a new calibration, a goalkeeper now kept: only those are read in the video). None when there
    is nothing to take: the whole video is read again."""
    if not path.exists() or path.stat().st_mtime < tracks_csv.stat().st_mtime:
        return None
    try:
        data = np.load(path)
        if "version" not in data or int(data["version"]) != COLOUR_VERSION:
            return None
        missing = wanted - set(data["planned"].tolist())
        colours = defaultdict(TrackColour)
        for t, f, lab, hist in zip(
            data["track"].tolist(), data["frame"].tolist(), data["lab"].astype(float), data["hist"].astype(float)
        ):
            if t in wanted:
                colours[t].samples.append(lab)
                colours[t].frames.append(f)
                colours[t].hists.append(hist)
        for t, f, img in zip(data["crop_track"].tolist(), data["crop_frame"].tolist(), data["crop"]):
            if t in wanted:
                colours[t].crops.append((f, img))
        return dict(colours), missing
    except (OSError, KeyError, ValueError):  # an old or broken file: measured again
        return None


def examples_of(
    colours: dict[int, TrackColour], rows: dict[int, np.ndarray], anchors: dict[str, list[tuple[int, float | None]]]
) -> dict[str, dict[str, np.ndarray]]:
    """The crops of the tracks the owner named: {team or "other": {"lab": (N, 3), "hist": (N, HIST_SIZE)}}. A track
    named at a moment gives its crops within EXAMPLE_S of it (a track can jump to someone else later), a bare track
    number all of them."""
    labs, hists = defaultdict(list), defaultdict(list)
    for team, found in anchors.items():
        for track, at in found:
            colour = colours.get(track)
            if colour is None or not colour.samples or track not in rows:
                continue
            near = np.ones(len(colour.samples), bool)
            if at is not None:
                r = rows[track]
                times = np.interp(np.array(colour.frames, float), r[:, 0], r[:, 1])
                near = np.abs(times - at) <= EXAMPLE_S
            labs[team] += [x for x, ok in zip(colour.samples, near) if ok]
            hists[team] += [x for x, ok in zip(colour.hists, near) if ok] if len(colour.hists) == len(near) else []
    return {
        t: {"lab": np.array(labs[t]).reshape(-1, 3), "hist": np.array(hists[t]).reshape(-1, HIST_SIZE)}
        for t in labs
        if labs[t]
    }


class Shown:
    """The crops the owner showed (named players, "@A", "@none"), to put every other crop in the class whose shown
    crops look most like it, on colour histograms (Bhattacharyya: 1 = the same colours). Each class is scored on its
    own KNN best matches: a team shown 3 times does not outvote a team shown once. A crop like nothing shown goes to
    the team that wears everything else (`mixed`), if there is one."""

    def __init__(
        self,
        examples: dict[str, dict[str, np.ndarray]],
        mixed: str | None = None,
        between: tuple | None = None,
        unplaced: bool = False,
    ):
        # examples taken from the palette itself (`own_colours`): they only speak for the crops it left in a
        # colour of no team, or far from every colour; what it placed stays
        self.unplaced = unplaced
        found = {t: e["hist"] for t, e in examples.items() if len(e["hist"]) >= MIN_EXAMPLES}
        self.classes = sorted(found)
        self.roots = [np.sqrt(np.clip(found[t], 0, None)) for t in self.classes]
        self.mixed = mixed
        # examples the owner did not show (two teams of close hues, `close_hues`): the hues those teams wear, as
        # bins of colour_hist; only the crops showing them are told apart
        self.between = between
        self.hues = np.zeros(0, int)
        if between:
            hues = sorted({int(h) for t in between for h in examples[t].get("hues", [])})
            self.hues = np.array([2 * h for h in hues] + [2 * h + 1 for h in hues], int)  # pale and vivid

    def wears(self, hists: np.ndarray) -> np.ndarray:
        """True for the crops that may be told apart: all of them when the owner showed the examples, those with
        enough pixels of the two teams' hues otherwise."""
        hists = np.asarray(hists, float).reshape(-1, HIST_SIZE)
        if self.between is None:
            return np.ones(len(hists), bool)
        return hists[:, self.hues].sum(axis=1) >= CLOSE_PIXELS

    @property
    def ready(self) -> bool:
        """Enough to tell crops apart: two classes shown (two teams, or a team and "not a player"), or one team
        against a team that wears everything else."""
        return len(self.classes) >= 2 or (len(self.classes) == 1 and self.mixed not in (None, self.classes[0]))

    def classify(self, hists: np.ndarray) -> tuple[list, np.ndarray]:
        """The class of each crop (the mixed team, or None, when it looks like nothing shown) and how much it looks
        like its class."""
        hists = np.asarray(hists, float).reshape(-1, HIST_SIZE)
        if not self.ready or not len(hists):
            return [None] * len(hists), np.zeros(len(hists))
        roots = np.sqrt(np.clip(hists, 0, None))
        scores = np.vstack([nearest(roots, shown) for shown in self.roots]).T
        best, how = np.argmax(scores, axis=1), scores.max(axis=1)
        return [self.classes[b] if h >= MIN_SIMILAR else self.mixed for b, h in zip(best, how)], how


def nearest(roots: np.ndarray, shown: np.ndarray, own: np.ndarray | None = None) -> np.ndarray:
    """How much each crop looks like the KNN crops shown that look most like it (Bhattacharyya: 1 = the same
    colours). Both as square roots of colour histograms; `own[i, j]` = the crop shown j is not to compare with i."""
    similar = roots @ shown.T
    if own is not None:
        similar = np.where(own, 0.0, similar)
    k = min(KNN, similar.shape[1])
    return np.partition(similar, similar.shape[1] - k, axis=1)[:, -k:].mean(axis=1)


def owner_anchors(names_yaml: Path, team_of, team_ids=("A", "B")) -> dict[str, list[tuple[int, float | None]]]:
    """What names.yaml says of teams: {team id or "other": [(track, time)]}. A first name gives its team in the
    match file (`team_of(name)`, None for a name it does not list), "@A" its team, "@none" "other"."""
    from .naming import read_names, read_tags

    out = defaultdict(list)
    for name, found in read_names(names_yaml, team_ids).items():
        team = team_of(name) if team_of else None
        if team:
            out[team] += found
    for key, found in read_tags(names_yaml).items():
        out["other" if key == "none" else key] += found
    return dict(out)


def keepers_by_end(
    pieces: list[Piece], along, length_m: float, first: str, second: str, within: float | None = None
) -> int:
    """Goalkeepers the colours cannot tell: nothing says whose they are but the goal each keeps. A goalkeeper's
    piece goes to `first`'s goalkeeper when it stands in the half of the low x, to `second`'s in the other: two
    people for `identify`, one per end. Which team each of them keeps goal for is told later, by the goal
    (`fuse.goalkeepers_by_goal`); after a change of ends each of the two is still "the goalkeeper of that end".
    `within` None: the two goalkeepers wear the same colour in the match file (both in black: common), and the
    pieces are those in it. `within` given (metres): the match file says no goalkeeper colour, and the pieces are
    those in a colour of no team seen often (`other-black`) that stay this close to a goal line. `along(piece)` = its x on the pitch (metres,
    NaN where unknown). Returns how many pieces changed."""
    moved = 0
    for p in pieces:
        if within is None and p.role != "goalkeeper":
            continue
        if within is not None and not (p.role == "unknown" and p.group.startswith("other-")):
            continue  # only a colour of its own, seen often: not a crop like nothing else
        x = np.asarray(along(p), float)
        if not np.isfinite(x).any():
            continue
        if within is not None and np.nanmedian(np.minimum(np.abs(x), np.abs(length_m - x))) > within:
            continue
        team = first if np.nanmedian(x) < length_m / 2 else second
        moved += team != p.team or p.role != "goalkeeper"
        p.team, p.role, p.group = team, "goalkeeper", f"{team}-goalkeeper"
    return moved


def keepers_in_goal(
    pieces: list[Piece],
    place_of,
    length_m: float,
    width_m: float,
    keeping_m: tuple[float, float],
    first: str,
    second: str,
) -> int:
    """Goalkeepers whose shirt read as a team's: a piece of a team's colour that stays in a goal area (`keeping_m`:
    depth from the goal line, width around the goal; KEEPING_MARGIN larger, inside the pitch) KEEPING_SHARE of its
    time (KEEPING_FRONT_M in front of the line at least) and KEEPING_MIN_S long at least, and the deepest of those
    there at that time (a corner crowds the goal area:
    one goalkeeper at a time, the goalkeepers already found first). Named like `keepers_by_end`: `first`'s
    goalkeeper at the low x end, `second`'s at the other (`fuse.goalkeepers_by_goal` tells their teams). `place_of(p)`
    = its (time, x, y) on the pitch, frame by frame. Returns how many pieces changed."""
    depth, wide = keeping_m[0] * KEEPING_MARGIN, keeping_m[1] * KEEPING_MARGIN / 2
    found = []  # (depth, piece, end)
    for p in pieces:
        if p.role not in ("player", "goalkeeper"):
            continue
        where = place_of(p)
        ok = np.isfinite(where[:, 1:]).all(axis=1)
        if ok.sum() < 2:
            continue
        t, x, y = where[ok].T
        end = 0 if np.median(x) < length_m / 2 else 1
        deep = x if end == 0 else length_m - x
        inside = (deep >= KEEPING_FRONT_M) & (deep <= depth) & (np.abs(y - width_m / 2) <= wide)
        if p.role == "goalkeeper":
            found.append((-1.0, p, end))  # already one: kept, and first
        elif inside.mean() >= KEEPING_SHARE and t[-1] - t[0] >= KEEPING_MIN_S:
            found.append((float(np.median(deep[inside])), p, end))
    taken: list[tuple[Piece, int]] = []
    moved = 0
    for _, p, end in sorted(found, key=lambda f: f[0]):
        if any(e == end and p.first_frame <= q.last_frame and q.first_frame <= p.last_frame for q, e in taken):
            continue  # somebody deeper keeps that goal then
        taken.append((p, end))
        if p.role == "goalkeeper":
            continue
        team = first if end == 0 else second
        p.team, p.role, p.group = team, "goalkeeper", f"{team}-goalkeeper"
        moved += 1
    return moved


@dataclass
class Back:
    """How a piece stands towards the goal line of its half."""

    end: int  # 0: the low x half, 1: the other
    deepest: float  # share of its time it is the deepest of everybody there
    ahead_m: float  # how far the next one is then, as a rule
    deep_m: float  # its distance from the goal line, as a rule
    side_m: float  # its distance from the middle of the pitch, across
    lasts_s: float


def at_the_back(places: list[np.ndarray], length_m: float, width_m: float) -> list[Back | None]:
    """How each piece stands among all the others: `places` = its (time, x, y) on the pitch, frame by frame. Who runs
    along a long side (BESIDE_M) or stands behind a goal line is not counted. None for who is never on the pitch."""
    out: list[Back | None] = [None] * len(places)
    if not places:
        return out
    who = np.concatenate([np.full(len(w), k) for k, w in enumerate(places)])
    t, x, y = np.concatenate(places).T
    clock = np.unique(t)
    every = max(1, round(RANK_S / max(float(np.median(np.diff(clock))), 1e-6))) if len(clock) > 1 else 1
    ok = np.isin(t, clock[::every]) & np.isfinite(x) & np.isfinite(y)
    seen = np.bincount(who[ok], minlength=len(places))
    ok &= (x >= KEEPING_FRONT_M) & (x <= length_m - KEEPING_FRONT_M) & (y >= BESIDE_M) & (y <= width_m - BESIDE_M)
    who, t, x, y = who[ok], t[ok], x[ok], y[ok]
    first: dict[int, list[tuple[int, float]]] = defaultdict(list)  # end -> (piece the deepest, how far the next one)
    for end, deep in enumerate((x, length_m - x)):
        order = np.lexsort((deep, t))
        start = np.flatnonzero(np.r_[True, np.diff(t[order]) > 0]) if len(order) else np.zeros(0, int)
        count = np.diff(np.r_[start, len(order)])
        for i, n in zip(start, count):
            gap = deep[order[i + 1]] - deep[order[i]] if n > 1 else np.nan
            first[end].append((int(who[order[i]]), float(gap)))
    gaps = {end: defaultdict(list) for end in (0, 1)}
    for end, found in first.items():
        for k, gap in found:
            gaps[end][k].append(gap)
    by_piece = np.argsort(who, kind="stable")
    bounds = np.searchsorted(who[by_piece], np.arange(len(places) + 1))
    for k, w in enumerate(places):
        mine = by_piece[bounds[k] : bounds[k + 1]]
        if not len(mine):
            continue
        end = 0 if np.median(x[mine]) < length_m / 2 else 1
        there = np.array(gaps[end].get(k, []))
        known = there[np.isfinite(there)]
        out[k] = Back(
            end,
            len(there) / max(int(seen[k]), 1),
            float(np.median(known)) if len(known) else 0.0,  # nobody else in the picture: alone, but of whom?
            float(np.median(x[mine] if end == 0 else length_m - x[mine])),
            float(np.median(np.abs(y[mine] - width_m / 2))),
            float(w[-1, 0] - w[0, 0]),
        )
    return out


def keepers_alone(
    pieces: list[Piece],
    place_of,
    shirts_of,
    length_m: float,
    width_m: float,
    goal_zone_m: tuple[float, float],
    first: str,
    second: str,
) -> int:
    """Goalkeepers out of their goal area whose shirt read as a team's (or as no colour seen often): who is alone at
    the back of an end (`at_the_back`: KEEPER_ALONE, KEEPER_AHEAD_M), in front of the goal (the width of
    `goal_zone_m`, his penalty area), in a kit no outfield player wears (KEEPER_ODD). Near his goal and far behind
    the others (KEEPER_SURE_M, KEEPER_SURE_AHEAD_M) the place is enough; further out, or closer to a defender, he must
    wear the kit of one found like that at the same end (KEEPER_KIT). Named like `keepers_by_end`. `place_of(p)` = its
    (time, x, y) on the pitch, frame by frame; `shirts_of(p)` = the colour histograms of its crops. Returns how many
    pieces changed."""
    someone = [p for p in pieces if p.role in ("player", "goalkeeper", "unknown")]
    backs = at_the_back([place_of(p) for p in someone], length_m, width_m)
    alone, outfield = [], []
    for p, back in zip(someone, backs):
        roots = np.sqrt(np.clip(np.asarray(shirts_of(p), float).reshape(-1, HIST_SIZE), 0, None))
        if not len(roots) or back is None:
            continue
        if (
            back.deepest >= KEEPER_ALONE
            and back.lasts_s >= KEEPER_ALONE_S
            and back.ahead_m >= KEEPER_AHEAD_M
            and back.side_m <= goal_zone_m[1] / 2
        ):
            alone.append((p, back, roots))
        elif p.role == "player":
            outfield.append((np.full(len(roots), p.track_id), roots))
    if not alone or not outfield:
        return 0
    tracks, theirs = np.concatenate([t for t, _ in outfield]), np.vstack([r for _, r in outfield])
    if len(theirs) > OWN_MOST:  # enough to know what the outfield players wear
        some = np.random.default_rng(0).choice(len(theirs), OWN_MOST, replace=False)
        tracks, theirs = tracks[some], theirs[some]
    if len(np.unique(tracks)) < 2 or len(theirs) < MIN_EXAMPLES:
        return 0
    usual = np.quantile(nearest(theirs, theirs, tracks[:, None] == tracks[None]), KEEPER_ODD)
    alone = [
        (p, back, roots)
        for p, back, roots in alone
        if nearest(roots, theirs, np.tile(tracks == p.track_id, (len(roots), 1))).mean() < usual
    ]
    moved = 0
    for end, team in ((0, first), (1, second)):
        waiting = [(p, back, roots) for p, back, roots in alone if back.end == end]
        found = [
            (p, back, roots)
            for p, back, roots in waiting
            if back.deep_m <= KEEPER_SURE_M * goal_zone_m[0]
            and back.ahead_m >= KEEPER_SURE_AHEAD_M
            and back.lasts_s >= KEEPER_SURE_S
        ]
        new = found
        while new:  # each one found shows a little more of the kit
            sure = {id(p) for p, _, _ in found}
            waiting = [w for w in waiting if id(w[0]) not in sure]
            kit = np.vstack([roots for _, _, roots in found])
            new = [w for w in waiting if nearest(w[2], kit).mean() >= KEEPER_KIT]
            found = found + new
        for p, _, _ in found:
            moved += p.role != "goalkeeper" or p.team != team
            p.team, p.role, p.group = team, "goalkeeper", f"{team}-goalkeeper"
    return moved


PLAY = "play.json"  # next to teams.csv: the time of play it was made for


def played(folder: Path) -> tuple | None:
    """The time of play (start, end in the video's seconds) the teams.csv of this folder was made for; None when
    it does not say (made before this was written down: nobody is asked to make it again)."""
    try:
        data = json.loads((Path(folder) / PLAY).read_text(encoding="utf-8"))
        return data.get("start"), data.get("end")
    except (OSError, ValueError, AttributeError):
        return None


def during(rows: dict[int, np.ndarray], play: tuple[float | None, float | None]) -> dict[int, np.ndarray]:
    """The tracks (rows frame, time, box) kept to the time of play (start, end in the video's seconds, None = no
    limit): one that goes on across the kick-off starts there, one seen only before is nobody's."""
    start, end = play
    if start is None and end is None:
        return rows
    out = {}
    for tid, r in rows.items():
        keep = (r[:, 1] >= (-np.inf if start is None else start)) & (r[:, 1] <= (np.inf if end is None else end))
        if keep.sum() >= 2:
            out[tid] = r[keep]
    return out


def run(
    tracks_csv: Path,
    video: Path,
    calibration,
    teams: list,
    out_csv: Path | None = None,
    referee_colour: str | None = None,
    seen: dict[str, list[str]] | None = None,
    team_of=None,
    log=print,
    play: tuple[float | None, float | None] = (None, None),
    game=None,
) -> dict:
    """The whole step for one camera: teams.csv and teams.jpg next to tracks.csv. `teams` = the match file's
    teams (config.Team); `referee_colour` = the referee's shirt, when the match file gives one (and does not say
    there is no referee: formats.py); `game` = the game played (formats.Format: who is set aside around the pitch
    depends on its kind of pitch; None: told by the goals, as before); `seen` = the colours
    the owner gave for this camera ({team id or "other": ["#rrggbb"]}); `team_of(name)` = the team of a first name
    of the match file, to use the players named in names.yaml as examples; `play` = when play starts and ends in
    this video (config.play_of): what is filmed before and after (the warm-up without the bibs, people leaving) is
    in no team, so `identify`, which takes its pieces from teams.csv, does not look for the players in it."""
    from .drift import follow
    from .frames import shared
    from .ground import EDGE_PX, place
    from .formats import of as game_of
    from .stats import DEFINITIONS, on_pitch

    calibration = follow(calibration, tracks_csv.parent)  # the camera may have turned since it was calibrated
    rows, frames = load_people(tracks_csv)
    rows = during(rows, play)
    around = (game or game_of(None, calibration.goal_width_m)).pitch  # the kind of pitch: who stands around it
    keep, sideline, along, across, clock = set(), set(), {}, {}, {}
    front, beside = set(), set()  # a camera that follows play: who stands in front of it, who stands by a long side
    follows = bool(getattr(getattr(calibration, "drift", None), "follows", False))
    for tid, r in rows.items():
        metres, _ = place(calibration, r[:, 1], r[:, 2:6])  # as identify and fuse will place them
        inside = on_pitch(metres, calibration.length_m, calibration.width_m, goal_width_m=calibration.goal_width_m)
        if inside.mean() < DEFINITIONS["on_pitch_share"]:
            continue
        keep.add(tid)
        along[tid] = metres[:, 0]
        across[tid] = metres[:, 1]
        clock[tid] = r[:, 1]
        if on_sideline(
            metres[inside],
            r[inside, 1],
            calibration.width_m,
            calibration.length_m if around.open_ends else None,
            calibration.goal_width_m or 0.0,
            around.keeper_beside_m,
        ):
            sideline.add(tid)
        elif follows and inside.any():
            if in_front(r[inside, 5] >= calibration.model.height - EDGE_PX, metres[inside], r[inside, 1]):
                front.add(tid)
            elif stands_by(metres[inside], r[inside, 1], calibration.width_m):
                beside.add(tid)
    cache = tracks_csv.with_name(CACHE)
    before = load_colours(cache, tracks_csv, keep - sideline)
    on = shared(rows, calibration, around)  # the frames every crop is taken from, when they are the same for all
    if before is None:
        colours = read_colours(video, plan_samples(rows, frames, keep - sideline, on))
        save_colours(cache, colours, keep - sideline)
    elif before[1]:
        colours, missing = before
        log(f"colours measured before ({cache.name}): {len(missing)} more tracks to read in the video")
        colours.update(read_colours(video, plan_samples(rows, frames, missing, on)))
        save_colours(cache, colours, keep - sideline)
    else:
        colours = before[0]
        log(f"colours measured before ({cache.name}): the video is not read again")
    every = [s for c in colours.values() for s in c.samples]
    team_labs = [(t.id, lab_of(t.colour)) for t in teams]
    known = [
        (t.id, "goalkeeper", f"{t.id}-goalkeeper", lab_of(t.goalkeeper_colour))
        for t in teams
        if lab_of(t.goalkeeper_colour) is not None
    ]
    if lab_of(referee_colour) is not None:
        known.append(("other", "referee", "referee", lab_of(referee_colour)))
    examples = examples_of(
        colours, rows, owner_anchors(tracks_csv.with_name("names.yaml"), team_of, [t.id for t in teams])
    )
    given = {t: [lab_of(c) for c in found if lab_of(c) is not None] for t, found in (seen or {}).items()}
    close = {}
    if not any(t.id in examples or given.get(t.id) for t in teams):  # what the owner showed comes first
        close = close_hues(
            np.array(every).reshape(-1, 3),
            np.array([h for c in colours.values() for h in c.hists]).reshape(-1, HIST_SIZE),
            team_labs,
        )
        if close:
            examples = {**examples, **close}
            log(
                "the two teams wear colours of about the same hue: told apart by their hue ("
                + ", ".join(f"{len(e['lab'])} crops clearly {t}" for t, e in close.items())
                + ")"
            )
    pal = palette(
        np.array(every).reshape(-1, 3),
        team_labs,
        known,
        {t: e["lab"] for t, e in examples.items()},
        given,
        tuple(close),
    )
    own = {}
    if not examples and not any(given.values()):  # nothing shown, no close hues: the palette's own teams
        own = own_colours(
            np.array(every).reshape(-1, 3),
            np.array([h for c in colours.values() for h in c.hists]).reshape(-1, HIST_SIZE),
            pal,
        )
        if own:
            log(
                "crops in colours of no team: those showing the hues of a team go to the team they look like ("
                + ", ".join(f"{len(e['lab'])} crops clearly {t}" for t, e in own.items())
                + ")"
            )
    shown = Shown(examples or own, pal.mixed, tuple(close) or tuple(own) or None, unplaced=bool(own))
    pieces = []
    for tid in sorted(keep):
        if tid in sideline:
            pieces.append(
                Piece(tid, int(rows[tid][0, 0]), int(rows[tid][-1, 0]), "other", "sideline", 1.0, None, 0, "sideline")
            )
        else:
            pieces += pieces_of(tid, rows[tid][:, 0], colours.get(tid), pal, shown)
    team_ids = {t.id for t in teams}
    aside = 0
    for p in pieces:
        if p.track_id in front or (p.track_id in beside and p.team not in team_ids and p.role != "referee"):
            p.team, p.role, p.group, p.confidence = "other", "sideline", "sideline", 1.0
            aside += 1
    if aside:
        log(
            f"the camera follows play: {aside} pieces set aside, of people standing in front of it or by a long "
            "side in a colour of no team (a bench, a coach, the public)"
        )

    def frames_of(p: Piece) -> np.ndarray:
        """The rows of a piece among those of its track."""
        return (rows[p.track_id][:, 0] >= p.first_frame) & (rows[p.track_id][:, 0] <= p.last_frame)

    def along_of(p: Piece) -> np.ndarray:
        """The x of a piece on the pitch, frame by frame."""
        return along[p.track_id][frames_of(p)]

    def side_of(p: Piece) -> int | None:
        """The long side a piece runs along, None elsewhere."""
        return along_side(across[p.track_id][frames_of(p)], calibration.width_m, around.assistants_m)

    many = referees_at_once(
        pieces,
        pal,
        team_ids,
        side_of=side_of if around.assistants_m else None,
        still=lambda p: p.track_id in beside,
    )
    if many:
        log(
            f"{many} pieces in the referee's colour while the referee (and the assistant of that side) already "
            "were there: players of the team whose colour is nearest"
        )
    strangers = 0
    if around.keeper_reach:  # in a goalkeeper's colour, far from both goals: somebody else
        for p in pieces:
            if p.role != "goalkeeper":
                continue
            x = along_of(p)
            if not np.isfinite(x).any():
                continue
            from_goal = np.nanmedian(np.minimum(np.abs(x), np.abs(calibration.length_m - x)))
            if from_goal > around.keeper_reach * calibration.length_m:
                p.team, p.role, p.group = "other", "unknown", "other"
                strangers += 1
    keepers = [k for k in known if k[1] == "goalkeeper"]
    by_end = 0
    if len(keepers) == 2 and distance(keepers[0][3][None], keepers[1][3][None])[0, 0] < EXTRA_RADIUS:
        by_end = keepers_by_end(pieces, along_of, calibration.length_m, keepers[0][0], keepers[1][0])
    elif not keepers and around.keeper_reach and len(teams) == 2:
        # a pitch with goalkeepers who stay in goal, in colours the match file does not say
        by_end = keepers_by_end(
            pieces, along_of, calibration.length_m, teams[0].id, teams[1].id, KEEPER_STAYS * calibration.length_m
        )
        if around.keeping_m:  # ...or in a dark shirt read as a team's: who stays in a goal area

            def place_of(p: Piece) -> np.ndarray:
                """(time, x, y) of a piece on the pitch, frame by frame."""
                mine = frames_of(p)
                return np.c_[clock[p.track_id][mine], along[p.track_id][mine], across[p.track_id][mine]]

            by_end += keepers_in_goal(
                pieces, place_of, calibration.length_m, calibration.width_m, around.keeping_m, teams[0].id, teams[1].id
            )

            def shirts_of(p: Piece) -> np.ndarray:
                """The colour histograms of the crops of a piece."""
                colour = colours.get(p.track_id)
                if colour is None or len(colour.hists) != len(colour.frames):
                    return np.zeros((0, HIST_SIZE))
                return np.array([h for f, h in zip(colour.frames, colour.hists) if p.first_frame <= f <= p.last_frame])

            by_end += keepers_alone(  # ...or out of it, alone at the back
                pieces,
                place_of,
                shirts_of,
                calibration.length_m,
                calibration.width_m,
                around.goal_zone_m,
                teams[0].id,
                teams[1].id,
            )
    out_csv = out_csv or tracks_csv.with_name("teams.csv")
    write(out_csv, pieces)
    # the time of play it was made for: when the match file gives another one, the step is to do again
    out_csv.with_name(PLAY).write_text(json.dumps({"start": play[0], "end": play[1]}) + "\n", encoding="utf-8")
    image = sheet(pieces, colours, [n[2] for n in pal.names] + ["other"])
    if image is not None:
        write_image(out_csv.with_suffix(".jpg"), image)
    counts = defaultdict(int)
    for p in pieces:
        counts[p.group] += 1
    return {
        "pieces": pieces,
        "palette": pal,
        "counts": dict(counts),
        "tracks": len(keep),
        "cut": sum(1 for t in keep if sum(p.track_id == t for p in pieces) > 1),
        "path": out_csv,
        "examples": {t: len(v["lab"]) for t, v in examples.items() if t not in close},
        "close_hues": {t: len(v["lab"]) for t, v in close.items()},
        "own_colours": {t: len(v["lab"]) for t, v in own.items()},
        "strangers": strangers,
        "keepers_by_end": by_end,
        "set_aside": aside,
        "too_many_referees": many,
        "given": {t: len(v) for t, v in given.items()},
        "learnt": shown.classes if shown.ready else [],
    }
