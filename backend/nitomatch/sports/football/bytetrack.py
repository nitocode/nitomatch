"""ByteTrack, our own: follows the players from one frame to the next without Ultralytics.

The method is Zhang et al.'s ("ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022),
written here after the authors' MIT-licensed code (https://github.com/ifzhang/ByteTrack, see THIRD_PARTY_NOTICES.md):
- each track is a constant-velocity Kalman filter on (centre x, centre y, width / height, height);
- the confident boxes are matched to the tracks first (1 - IoU weighted by the score, Hungarian assignment);
- the weak boxes may only extend a track that is still unmatched;
- a track seen once waits for a second box before it counts;
- a lost one waits `lost_frames` frames before it is dropped.

What track.py reads is kept as Ultralytics' copy had it, so the tracks stay the same with either detector:
- `update(rows)` takes the boxes of one frame (x1, y1, x2, y2, score), and returns one row per followed player
  (x1, y1, x2, y2, track_id, score, class, index of the box in `rows`);
- `tracked_stracks` and `lost_stracks` hold the tracks, whose `mean` and `covariance` `carry` moves with the camera.
"""

from __future__ import annotations

import numpy as np

TRACKED, LOST, REMOVED = 1, 2, 3

# How much a player's place and speed may change between two frames, in parts of his height (the paper's values).
PLACE_NOISE = 1 / 20
SPEED_NOISE = 1 / 160


class Kalman:
    """Constant velocity on z = (cx, cy, a, h), a = width / height: the state is z and its change per frame."""

    def __init__(self):
        self.step = np.eye(8)
        self.step[:4, 4:] = np.eye(4)  # one frame later: z + dz
        self.seen = np.eye(4, 8)  # a box shows z, not its change

    @staticmethod
    def _spread(h, place: float, speed: float | None, aspect: float, aspect_speed: float | None) -> np.ndarray:
        values = [place * h, place * h, aspect + 0 * h, place * h]
        if speed is not None:
            values += [speed * h, speed * h, aspect_speed + 0 * h, speed * h]
        return np.square(np.stack(values, axis=-1))

    def start(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A new track at box z, not moving yet, its speed very uncertain."""
        mean = np.r_[z, np.zeros(4)]
        variance = self._spread(z[3], 2 * PLACE_NOISE, 10 * SPEED_NOISE, 1e-2, 1e-5)
        return mean, np.diag(variance)

    def predict(self, means: np.ndarray, covariances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where the tracks (n, 8) will be one frame later."""
        noise = self._spread(means[:, 3], PLACE_NOISE, SPEED_NOISE, 1e-2, 1e-5)
        grown = np.zeros((len(means), 8, 8))
        grown[:, np.arange(8), np.arange(8)] = noise
        return means @ self.step.T, self.step @ covariances @ self.step.T + grown

    def correct(self, mean: np.ndarray, covariance: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The track after seeing box z."""
        expected = self.seen @ mean
        spread = self.seen @ covariance @ self.seen.T + np.diag(self._spread(mean[3], PLACE_NOISE, None, 1e-1, None))
        gain = np.linalg.solve(spread, self.seen @ covariance).T  # spread is symmetric
        return mean + gain @ (z - expected), covariance - gain @ spread @ gain.T


class Track:
    """One player, or a box that may start one."""

    def __init__(self, xyxy: np.ndarray, score: float, index: int):
        self.box = np.asarray(xyxy, float)  # until the Kalman filter holds the track
        self.score, self.index = float(score), int(index)
        self.mean = self.covariance = None
        self.track_id, self.state, self.is_activated = 0, 0, False
        self.frame_id = self.start_frame = 0

    @property
    def xyxy(self) -> np.ndarray:
        if self.mean is None:
            return self.box.copy()
        cx, cy, a, h = self.mean[:4]
        return np.array([cx - a * h / 2, cy - h / 2, cx + a * h / 2, cy + h / 2])

    @property
    def z(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / max(y2 - y1, 1e-9), y2 - y1])

    @property
    def end_frame(self) -> int:
        return self.frame_id

    def begin(self, kalman: Kalman, frame_id: int, track_id: int):
        self.mean, self.covariance = kalman.start(self.z)
        self.track_id, self.state = track_id, TRACKED
        self.is_activated = frame_id == 1  # elsewhere a track counts once a second box joins it
        self.frame_id = self.start_frame = frame_id

    def take(self, kalman: Kalman, box: Track, frame_id: int):
        """`box` joins this track (followed, or found again)."""
        self.mean, self.covariance = kalman.correct(self.mean, self.covariance, box.z)
        self.state, self.is_activated = TRACKED, True
        self.score, self.index, self.frame_id = box.score, box.index, frame_id


def iou_cost(a: list[Track], b: list[Track]) -> np.ndarray:
    """1 - IoU of every pair of boxes."""
    if not a or not b:
        return np.zeros((len(a), len(b)))
    p, q = np.array([t.xyxy for t in a]), np.array([t.xyxy for t in b])
    w = np.clip(np.minimum(p[:, None, 2], q[None, :, 2]) - np.maximum(p[:, None, 0], q[None, :, 0]), 0, None)
    h = np.clip(np.minimum(p[:, None, 3], q[None, :, 3]) - np.maximum(p[:, None, 1], q[None, :, 1]), 0, None)
    inter = w * h
    area_p = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    area_q = (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    union = area_p[:, None] + area_q[None, :] - inter
    return 1 - np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def with_scores(cost: np.ndarray, boxes: list[Track]) -> np.ndarray:
    """A confident box is a better match: the IoU is weighted by its score."""
    if cost.size == 0:
        return cost
    return 1 - (1 - cost) * np.array([t.score for t in boxes])[None, :]


def assign(cost: np.ndarray, limit: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Pairs (row, column) of lowest total cost, each below `limit`; the rows and columns left alone."""
    rows, cols = cost.shape
    if cost.size == 0:
        return [], list(range(rows)), list(range(cols))
    try:
        import lap  # Jonker-Volgenant, BSD (requirements.txt)

        _, x, _ = lap.lapjv(cost, extend_cost=True, cost_limit=limit)
        pairs = [(i, int(j)) for i, j in enumerate(x) if j >= 0]
    except ImportError:
        from scipy.optimize import linear_sum_assignment

        pairs = [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] <= limit]
    taken_rows, taken_cols = {i for i, _ in pairs}, {j for _, j in pairs}
    return pairs, [i for i in range(rows) if i not in taken_rows], [j for j in range(cols) if j not in taken_cols]


def _union(a: list[Track], b: list[Track]) -> list[Track]:
    seen = {t.track_id for t in a}
    return a + [t for t in b if t.track_id not in seen]


def _without(a: list[Track], b: list[Track]) -> list[Track]:
    gone = {t.track_id for t in b}
    return [t for t in a if t.track_id not in gone]


def _without_doubles(a: list[Track], b: list[Track]) -> tuple[list[Track], list[Track]]:
    """A followed track and a lost one on the same player: the younger one goes."""
    cost = iou_cost(a, b)
    drop_a, drop_b = set(), set()
    for i, j in zip(*np.where(cost < 0.15)):
        if a[i].frame_id - a[i].start_frame > b[j].frame_id - b[j].start_frame:
            drop_b.add(j)
        else:
            drop_a.add(i)
    return [t for i, t in enumerate(a) if i not in drop_a], [t for j, t in enumerate(b) if j not in drop_b]


class ByteTracker:
    """keep_conf: score a box needs to be matched first or to start a track; weak_conf: weaker boxes (above it)
    may only extend a track; new_conf: score needed to start a track; lost_frames: how long a lost track waits;
    match: highest 1 - IoU (with the score) for a confident box to join a track."""

    def __init__(
        self,
        keep_conf: float,
        weak_conf: float,
        lost_frames: int,
        match: float = 0.8,
        new_conf: float | None = None,
        with_score: bool = True,
    ):
        self.keep_conf, self.weak_conf, self.lost_frames, self.match = keep_conf, weak_conf, lost_frames, match
        self.new_conf = keep_conf if new_conf is None else new_conf
        self.with_score = with_score
        self.kalman = Kalman()
        self.tracked_stracks: list[Track] = []
        self.lost_stracks: list[Track] = []
        self.removed_stracks: list[Track] = []
        self.frame_id = 0
        self._last_id = 0

    def _new_id(self) -> int:
        self._last_id += 1
        return self._last_id

    def _predict(self, tracks: list[Track]):
        if not tracks:
            return
        means = np.array([t.mean for t in tracks])
        means[[t.state != TRACKED for t in tracks], 7] = 0  # a lost track's height stops changing
        means, covariances = self.kalman.predict(means, np.array([t.covariance for t in tracks]))
        for t, mean, covariance in zip(tracks, means, covariances):
            t.mean, t.covariance = mean, covariance

    def update(self, rows) -> np.ndarray:
        self.frame_id = frame = self.frame_id + 1
        rows = np.asarray(rows, float).reshape(-1, 5)
        scores = rows[:, 4]
        strong = [Track(rows[i, :4], scores[i], i) for i in np.flatnonzero(scores >= self.keep_conf)]
        weak_rows = np.flatnonzero((scores > self.weak_conf) & (scores < self.keep_conf))
        weak = [Track(rows[i, :4], scores[i], i) for i in weak_rows]

        waiting = [t for t in self.tracked_stracks if not t.is_activated]  # seen once
        pool = _union([t for t in self.tracked_stracks if t.is_activated], self.lost_stracks)
        self._predict(pool)
        followed, found, lost, removed = [], [], [], []

        # 1. confident boxes against every track, lost ones included
        cost = iou_cost(pool, strong)
        pairs, pool_left, strong_left = assign(with_scores(cost, strong) if self.with_score else cost, self.match)
        for i, j in pairs:
            (followed if pool[i].state == TRACKED else found).append(pool[i])
            pool[i].take(self.kalman, strong[j], frame)

        # 2. weak boxes against the followed tracks still unmatched
        left = [pool[i] for i in pool_left if pool[i].state == TRACKED]
        pairs, left_alone, _ = assign(iou_cost(left, weak), 0.5)
        for i, j in pairs:
            (followed if left[i].state == TRACKED else found).append(left[i])
            left[i].take(self.kalman, weak[j], frame)
        for i in left_alone:
            if left[i].state != LOST:
                left[i].state = LOST
                lost.append(left[i])

        # 3. the tracks seen once take the confident boxes left, or are dropped
        strong = [strong[j] for j in strong_left]
        cost = iou_cost(waiting, strong)
        pairs, waiting_left, strong_left = assign(with_scores(cost, strong) if self.with_score else cost, 0.7)
        for i, j in pairs:
            waiting[i].take(self.kalman, strong[j], frame)
            followed.append(waiting[i])
        for i in waiting_left:
            waiting[i].state = REMOVED
            removed.append(waiting[i])

        # 4. a confident box nobody took starts a track
        for j in strong_left:
            if strong[j].score >= self.new_conf:
                strong[j].begin(self.kalman, frame, self._new_id())
                followed.append(strong[j])

        # 5. tracks lost for too long are dropped
        for t in self.lost_stracks:
            if frame - t.end_frame > self.lost_frames:
                t.state = REMOVED
                removed.append(t)

        tracked = _union(_union([t for t in self.tracked_stracks if t.state == TRACKED], followed), found)
        waiting_lost = _without(_without(self.lost_stracks, tracked) + lost, self.removed_stracks)
        self.removed_stracks = (self.removed_stracks + removed)[-1000:]
        self.tracked_stracks, self.lost_stracks = _without_doubles(tracked, waiting_lost)
        return np.array(
            [[*t.xyxy, t.track_id, t.score, 0, t.index] for t in self.tracked_stracks if t.is_activated], float
        ).reshape(-1, 8)
