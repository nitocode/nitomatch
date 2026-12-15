"""The shirt numbers of the players (read after the detection, used by players.py).

One camera cannot tell two players of one team apart by their colours: after a cut, a crowd at the net or a
substitution, a player found again could be any of their team-mates. The number on the shirt tells them apart.

- **the views**: every STEP_S of the video, the people seen whole (not cut by the picture's edge, nobody over
  them) and MIN_PX tall or more. Their posture is already known (the detection's pose model): the torso is set
  upright in a square patch as football does it (`football.numbers.torso`);
- **the reader**: football's network, taught on drawn volleyball shirts (`football.numbers_train`, kit
  "volleyball": the number higher and smaller than on a football shirt, tank tops, indoor floors, and the
  chest's number read as well). Its weights (READER, in NitoMatch's models folder) are made by `python -m
  nitomatch.sports.volleyball numbers-train`; without them nothing is read and the players are named as before;
- **the cut**: a track that reads one number for a while, then another one for a while, followed two people (the
  tracker went from one to the other when they crossed): it is cut where its box leaps the most between the two
  (`cut`);
- **the slots** (vA, whose tracker keeps one slot per player for the whole video and follows places): two
  team-mates who cross or stand close may come out exchanged. Each slot is cut into pieces where a team-mate
  comes within MEET_M or where it is lost for GAP_S; each slot is named with the number its pieces said the
  most (one number per slot of a side); a piece that says another slot's number is given back to that slot,
  and what that slot held then goes the other way (`repair_slots`);
- **the vote**: a track's number is the one its views said the most (`number_of`). The numbers of a tank top are
  small: the reader is seldom very sure, but what it says fairly surely (SURE) agrees from one view to the next.
  So a number counts from SURE, and a track gets it when two views at least said it and little else was said:
  a wrong number is worse than none (it would join two players).

What was read is kept in numbers.npz next to detections.npz (one line a view: the detection, the number, how
sure, how the player is turned), with the reader that read it: a new reader or a new detection reads again.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

READER = "volleyball-numbers.pt"  # the reader's weights, in the models folder
CACHE = "numbers.npz"
VERSION = 2  # of this file's way of reading: readings made otherwise are read again
STEP_S = 0.1  # the views: one picture every this many seconds
MIN_PX = 90  # a person smaller than this is not read (the digits would be a few pixels)
TURNED = 0.25  # seen from behind or from the front: the shoulders at least this wide over the torso's length
OVER = 0.05  # somebody covers more than this share of the box: not seen whole
SEEK_FRAMES = 120  # reading the video: further than this to the next picture, jump rather than decode
SURE = 0.3  # a view counts when the reader is at least this sure (on the test videos: right at this level)
AGREE = 2  # a track's number: said by this many views at least...
SHARE = 0.6  # ...and this share of all that was said (each view counting for how sure it was)
RUN = 3  # a track is cut between two numbers each read this many times in a row at least
PART = 0.5  # one digit of a two-digit number said more often: counts this much for it (15 half hidden reads 5)
MEET_M = 1.5  # the slots: team-mates closer than this on the floor may have been exchanged by the tracker
GAP_S = 1.0  # ...and so may a slot lost this long


def reader_path() -> Path:
    from nitobad.config import MODELS_DIR

    return MODELS_DIR / READER


def stamp(found: dict) -> str:
    """What the readings depend on: this file, the reader's weights and the detection."""
    from ..football import numbers as football

    return f"{VERSION}:{football.stamp(reader_path())}:{len(found['p_frame'])}"


def views(found: dict) -> np.ndarray:
    """The detections to read (indices into the people of `found`): one picture every STEP_S, people tall
    enough, seen whole, shoulders and hips found."""
    from ..football import numbers as football

    meta = found["meta"]
    width, height = meta["width"], meta["height"]
    step = max(1, int(round(STEP_S * meta["fps"] / meta["stride"])))
    rows = np.searchsorted(found["frame"], found["p_frame"])
    box = found["p_box"].astype(float)
    points = found["p_points"]
    tall = box[:, 3] - box[:, 1]
    torso = points[:, [5, 6, 11, 12], 2].min(axis=1) >= football.POSE_CONF
    inside = (box[:, 0] >= 2) & (box[:, 1] >= 2) & (box[:, 2] <= width - 2) & (box[:, 3] <= height - 2)
    chosen = np.flatnonzero((rows % step == 0) & (tall >= MIN_PX) & torso & inside)
    out = []
    for row in np.unique(rows[chosen]):
        here = np.flatnonzero(rows == row)
        for k in chosen[rows[chosen] == row]:
            x1, y1, x2, y2 = box[k]
            others = box[here[here != k]]
            cover = np.clip(np.minimum(x2, others[:, 2]) - np.maximum(x1, others[:, 0]), 0, None) * np.clip(
                np.minimum(y2, others[:, 3]) - np.maximum(y1, others[:, 1]), 0, None
            )
            if not len(others) or cover.max() <= OVER * (x2 - x1) * (y2 - y1):
                out.append(k)
    return np.array(out, np.int64)


def load(folder: Path, found: dict) -> dict | None:
    """What numbers.npz holds when it was read from this detection by this reader: {index, number, sure,
    turned} (arrays), else None."""
    path = Path(folder) / CACHE
    if not path.is_file():
        return None
    try:
        data = np.load(path)
        if str(data["stamp"]) != stamp(found):
            return None
        return {key: data[key] for key in ("index", "number", "sure", "turned")}
    except (OSError, KeyError, ValueError):
        return None


def wanted(folder: Path, found: dict) -> bool:
    """Is there something to read: a reader, and no reading of this detection by it yet."""
    return reader_path().is_file() and load(folder, found) is None


def read(video: Path, folder: Path, found: dict, say=print) -> dict | None:
    """Reads the numbers of the views (`views`) in the video once, in order, and writes numbers.npz. None
    without a reader."""
    import cv2
    import torch

    from ..football import numbers as football

    weights = reader_path()
    if not weights.is_file():
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reader = football.network().to(device)
    reader.load_state_dict(torch.load(weights, map_location=device))
    reader.eval()
    chosen = views(found)
    plan = defaultdict(list)
    for k in chosen:
        plan[int(found["p_frame"][k])].append(int(k))
    points = found["p_points"].astype(float)
    index, patches, turned = [], [], []
    capture = cv2.VideoCapture(str(video))
    at, done = 0, 0
    try:
        for frame in sorted(plan):
            if frame - at > SEEK_FRAMES or frame < at:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                at = frame
            while at < frame and capture.grab():
                at += 1
            ok, image = capture.read()
            at += 1
            if not ok:
                break
            for k in plan[frame]:
                patch, turn = football.torso(image, points[k])
                if patch is None:
                    continue
                index.append(k)
                patches.append(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
                turned.append(turn)
            done += 1
            if done % 200 == 0:
                say(f"  shirt numbers: {done} of {len(plan)} pictures")
    finally:
        capture.release()
    number, sure = np.zeros(0, int), np.zeros(0)
    if patches:
        said = []
        with torch.no_grad():
            for a in range(0, len(patches), 256):
                x = torch.from_numpy(np.array(patches[a : a + 256])).to(device)
                said.append([torch.softmax(y.float(), dim=1).cpu().numpy() for y in reader(football.normalise(x))])
        number, sure = football.said(*(np.concatenate([s[j] for s in said]) for j in range(3)))
    out = {
        "index": np.array(index, np.int64),
        "number": number.astype(np.int64),
        "sure": sure.astype(np.float32),
        "turned": np.array(turned, np.float32),
    }
    np.savez_compressed(Path(folder) / CACHE, stamp=stamp(found), **out)
    say(f"  shirt numbers: {len(index)} views read, {int(((number >= 0) & (sure >= SURE)).sum())} said one")
    return out


def _firm(readings: dict | None) -> np.ndarray:
    if not readings or not len(readings["index"]):
        return np.zeros(0, bool)
    return (np.abs(readings["turned"]) >= TURNED) & (readings["number"] >= 0) & (readings["sure"] >= SURE)


def cut(track: np.ndarray, row: np.ndarray, box: np.ndarray, readings: dict | None) -> np.ndarray:
    """The tracks (track of each detection, -1: none) cut where the number read changes for good: between two
    runs of RUN readings or more of two numbers, at the detection where the box leaps the most from the one
    before. Returns the new tracks (the pieces after a cut get new numbers)."""
    track = track.copy()
    firm = _firm(readings)
    if not firm.any():
        return track
    index, said = readings["index"][firm], readings["number"][firm]
    keep = (index >= 0) & (index < len(track))
    index, said = index[keep], said[keep]
    fresh = int(track.max()) + 1 if len(track) else 0
    for n in np.unique(track[index]):
        if n < 0:
            continue
        mine = track[index] == n
        order = np.argsort(row[index[mine]])
        at, numbers = index[mine][order], said[mine][order]
        runs = []  # (number, first reading, last reading, how many)
        for k, number in enumerate(numbers):
            if runs and runs[-1][0] == number:
                runs[-1][2], runs[-1][3] = k, runs[-1][3] + 1
            else:
                runs.append([int(number), k, k, 1])
        runs = [r for r in runs if r[3] >= RUN]
        cuts = []
        for before, after in zip(runs[:-1], runs[1:]):
            if before[0] == after[0]:
                continue
            first, last = at[before[2]], at[after[1]]
            between = np.flatnonzero((track == n) & (row > row[first]) & (row <= row[last]))
            between = between[np.argsort(row[between])]
            if not len(between):
                continue
            previous = np.r_[first, between[:-1]]
            centre = lambda k: np.c_[(box[k, 0] + box[k, 2]) / 2, (box[k, 1] + box[k, 3]) / 2]  # noqa: E731
            leap = np.linalg.norm(centre(between) - centre(previous), axis=1) / (box[between, 3] - box[between, 1])
            cuts.append(int(row[between[int(np.argmax(leap))]]))
        for at_row in cuts:
            later = (track == n) & (row >= at_row)
            track[later] = fresh
            n, fresh = fresh, fresh + 1
    return track


def number_of(readings: list[tuple[int, float]]) -> int | None:
    """The number of a track from what its views said, each (number, sure); None when not said firmly."""
    tally, count = defaultdict(float), defaultdict(int)
    for number, sure in readings:
        if number >= 0 and sure >= SURE:
            tally[int(number)] += float(sure)
            count[int(number)] += 1
    for one in sorted(n for n in tally if n < 10):
        holders = [n for n in tally if n >= 10 and one in (n // 10, n % 10) and tally[n] >= tally[one]]
        if holders:
            two = max(holders, key=lambda n: tally[n])
            tally[two] += PART * tally.pop(one)
            count[two] += count.pop(one)
    if not tally:
        return None
    best = max(tally, key=lambda n: tally[n])
    return best if count[best] >= AGREE and tally[best] >= SHARE * sum(tally.values()) else None


def of_tracks(track: np.ndarray, readings: dict | None) -> dict[int, int]:
    """The number of each track (track = the track of each detection) that can be given one."""
    facing = _firm(readings)
    if not facing.any():
        return {}
    said = defaultdict(list)
    for k, n, s in zip(readings["index"][facing], readings["number"][facing], readings["sure"][facing]):
        if 0 <= k < len(track) and track[k] >= 0:
            said[int(track[k])].append((int(n), float(s)))
    out = {}
    for n, readings_of in said.items():
        number = number_of(readings_of)
        if number is not None:
            out[n] = int(number)
    return out


def _said(readings: dict | None) -> dict[int, tuple[int, float]]:
    """detection -> (number, sure) of the firm readings."""
    firm = _firm(readings)
    if not firm.any():
        return {}
    return {
        int(k): (int(n), float(s))
        for k, n, s in zip(readings["index"][firm], readings["number"][firm], readings["sure"][firm])
    }


def _slot_pieces(held: np.ndarray, floor: np.ndarray, per_side: int, gap: int) -> list[tuple[int, int, int]]:
    """(slot, first row, last row) of each piece of the slots (held[slot, row]: the detection, -1): a piece ends
    where a team-mate stands within MEET_M (those rows belong to no piece) or the slot is lost more than `gap`."""
    out = []
    for slot in range(held.shape[0]):
        side = slot // per_side
        mates = [m for m in range(side * per_side, (side + 1) * per_side) if m != slot]
        start = last = None
        for row in np.flatnonzero(held[slot] >= 0):
            here = floor[held[slot, row]]
            meet = any(held[m, row] >= 0 and float(np.linalg.norm(floor[held[m, row]] - here)) < MEET_M for m in mates)
            if start is not None and (meet or row - last > gap):
                out.append((slot, start, last))
                start = None
            if start is None and not meet:
                start = int(row)
            last = int(row)
        if start is not None:
            out.append((slot, start, last))
    return out


def _between(held: np.ndarray, said: dict, slot: int, a: int, b: int) -> list[tuple[int, float]]:
    return [said[k] for k in held[slot, a : b + 1] if k >= 0 and k in said]


def _weight(readings: list[tuple[int, float]], number: int) -> float:
    return sum(sure for n, sure in readings if n == number)


def repair_slots(
    slot: np.ndarray, row: np.ndarray, floor: np.ndarray, per_side: int, readings: dict | None, fps: float
) -> tuple[np.ndarray, dict[int, int], int]:
    """A fixed-slot tracking (slot of each detection, -1: none; `row` its frame among the frames read, `floor` its
    place on the court) with the team-mates it exchanged put back by their shirt numbers. Returns the slots, the
    number of each slot that has one, and how many frames changed slot."""
    from scipy.optimize import linear_sum_assignment

    said = _said(readings)
    slots = 2 * per_side
    if not said or not len(row):
        return slot, {}, 0
    held = np.full((slots, int(row.max()) + 1), -1, np.int64)
    for k in np.flatnonzero((slot >= 0) & (slot < slots)):
        held[slot[k], row[k]] = k
    pieces = _slot_pieces(held, floor, per_side, max(1, round(GAP_S * fps)))
    named: dict[int, int] = {}
    for side in (0, 1):
        mine = list(range(side * per_side, (side + 1) * per_side))
        weight: dict[tuple[int, int], float] = defaultdict(float)
        for s, a, b in pieces:
            if s in mine:
                reads = _between(held, said, s, a, b)
                number = number_of(reads)
                if number is not None:
                    weight[s, number] += _weight(reads, number)
        candidates = sorted({n for _, n in weight})
        if not candidates:
            continue
        cost = np.array([[-weight.get((s, n), 0.0) for n in candidates] for s in mine])
        for r, c in zip(*linear_sum_assignment(cost)):
            if cost[r, c] < 0:
                named[mine[r]] = candidates[c]
    owner = {number: s for s, number in named.items()}
    todo = []
    for s, a, b in pieces:
        reads = _between(held, said, s, a, b)
        number = number_of(reads)
        other = owner.get(number)
        if number is None or named.get(s) == number or other is None or other // per_side != s // per_side:
            continue
        todo.append((_weight(reads, number), s, other, a, b))
    moved = 0
    for _, s, other, a, b in sorted(todo, reverse=True):
        if number_of(_between(held, said, other, a, b)) == named.get(other):
            continue  # that slot's own views say it is them over those frames
        if number_of(_between(held, said, s, a, b)) != named.get(other):
            continue  # an exchange made before changed this piece
        held[[s, other], a : b + 1] = held[[other, s], a : b + 1]
        moved += int(((held[s, a : b + 1] >= 0) | (held[other, a : b + 1] >= 0)).sum())
    out = np.full(len(slot), -1, slot.dtype)
    for s in range(slots):
        ks = held[s][held[s] >= 0]
        out[ks] = s
    rest = slot >= slots
    out[rest] = slot[rest]
    return out, named, moved
