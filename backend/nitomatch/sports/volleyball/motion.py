"""How the camera moved: every frame of the video placed on one reference picture of its view.

The court is calibrated once, on one picture (lens.py). But a volleyball match is not always filmed by a camera
that stays still: a phone held in the stands trembles, a television camera pans with the play and zooms, and an
edited video jumps from one point to the next. `Follower` tells, for each frame, where its pixels fall on the
reference picture of its view, so that everything after it (players, ball, court lines) is worked out as if the
camera had never moved.

A camera that turns and zooms without changing place keeps seeing along the same rays: between two of its
pictures, pixels map by a homography whatever the depth of what they show. That is exact for a camera on a
tripod, and close enough for a hand held in the stands (the court is tens of metres away, the hand moves by
centimetres).

Frames are not chained one to the next, which would add up the errors over a whole match. A few **keyframes** are
kept instead; each frame is matched to one of them (ORB features, RANSAC), and a new keyframe is cut when the
picture has moved too far from the ones known. A frame that matches no keyframe for a while starts a new **view**:
another camera, or the same one moved elsewhere. A view is the tree of the keyframes found from its first one;
only that first picture has to be calibrated.

Since the frames are placed, what moves in the hall can be told from the camera's own moves: `Follower` also
keeps, for each frame, the small things that are where nothing was on the frame before nor on the frame after
(`d_*` in its result). A ball in the air is one of them even where the detector misses it: blurred by a spike, or
a dozen pixels wide in front of the public. ball.py tries them along with the detector's boxes.

A television picture carries what the channel lays over it: the score, logos. They stay in place whichever camera
is on, and would make two cameras look like one: `overlays` finds them on pictures taken all along the video, and
a frame is placed on a keyframe only if enough of the features that agree lie elsewhere. What it misses (a see-through logo, the score's changing digits) is caught
by looking: a frame is placed on a keyframe only if, once moved onto it, it looks like it.

Pure OpenCV and numpy: runs in the tests on drawn pictures.
"""

from __future__ import annotations

import numpy as np

SIZE = 960  # features are looked for on the frame reduced to this width
FEATURES = 2000
RATIO = 0.75  # Lowe's test: a match is kept when it is this much closer than the second best
RANSAC_PX = 2.5  # at SIZE
ENOUGH = 36  # inliers from which a frame is placed
STRONG = 110  # ...and from which its keyframe is still the right one to match against
FAR = 0.22  # a frame whose centre moved this share of the width off its keyframe gets a keyframe closer to it
ZOOM = 1.3  # ...or one that is this much larger or smaller
TRIED = 8  # recent keyframes tried for a frame its own keyframe no longer places well
STILL_PX = 0.75  # a frame within this of its keyframe, at the video's size, did not move at all
LOST = 6  # frames in a row that no keyframe places: a new view starts on the first of them
RICH = 150  # features a frame needs to become a keyframe (a blurred frame of a fast pan makes a poor one)
THUMB = (64, 36)
DIFF = 14  # of 255: a pixel this much brighter or darker than on the frames before and after has moved...
DIFF_TOP = 99.6  # ...and more than this share (%) of the picture's pixels
BLOB_AREA = (9, 420)  # pixels, at SIZE: what a ball can cover, from a wide shot to a close one blurred by speed
BLOB_SIDE = 48  # longest side at most
BLOB_FILL = 0.4  # of its box: a ball is round, an arm is not
BLOB_LONG = 3.6  # longest side over shortest, at most (a spike draws the ball out)
BLOBS = 8  # kept per frame
BLOBS_NOISE = 400  # more moving things than this: the frames are not placed well enough to tell
LOOK_W = 240  # frames are compared to their keyframe on pictures this wide...
UNLIKE = 25  # ...and are not on it when, moved onto it, they differ by more than this (of 255, median)
OVERLAY_SAMPLES = 24  # pictures taken all along the video to find what is laid over them
OVERLAY_PX = 8  # of 255: a pixel of an overlay is within this of its usual value...
OVERLAY_SEEN = 0.8  # ...on this share of the pictures at least
OVERLAY_MAX = 0.25  # more of the picture than this stays the same: a camera that does not move, nothing masked


def _sane(h: np.ndarray, width: float, height: float) -> bool:
    """A homography a camera can make: the picture stays a convex quadrilateral, the same way round, neither
    crushed nor blown up."""
    corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]], float) @ h.T
    if (corners[:, 2] <= 1e-9).any():
        return False
    p = corners[:, :2] / corners[:, 2:3]
    edges = np.roll(p, -1, axis=0) - p
    turn = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    if not (turn > 0).all():
        return False
    area = 0.5 * abs(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])))
    return 0.04 < area / (width * height) < 25.0


def overlays(pictures: list[np.ndarray]) -> np.ndarray | None:
    """What a broadcast lays over its pictures (score, logos), from pictures (BGR) taken all along the video: the
    pixels that keep their value on nearly all of them while the rest of the picture changes, grown a little. A
    boolean mask at the pictures' size, or None when there is none or the camera hardly moves (then the hall itself
    stays the same, and it is what the camera's moves are read on)."""
    import cv2

    if len(pictures) < 6:
        return None
    gray = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in pictures]).astype(np.int16)
    usual = np.median(gray, axis=0)
    still = (np.abs(gray - usual) <= OVERLAY_PX).mean(axis=0) >= OVERLAY_SEEN
    share = float(still.mean())
    if share > OVERLAY_MAX or share < 1e-4:
        return None
    # a plain floor the same colour wherever the camera looks also "stays": no feature is found there anyway
    usual = usual.astype(np.uint8)
    edges = np.hypot(cv2.Sobel(usual, cv2.CV_32F, 1, 0), cv2.Sobel(usual, cv2.CV_32F, 0, 1)) > 60
    still &= cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    still = cv2.morphologyEx(still.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if not still.any():
        return None
    side = max(3, int(round(0.012 * still.shape[1])) | 1)
    return cv2.dilate(still, np.ones((side, side), np.uint8)).astype(bool)


def moved(h: np.ndarray, width: float, height: float) -> tuple[float, float]:
    """How far a homography takes the picture: its centre's shift as a share of the width, and its zoom (>= 1)."""
    points = np.array([[width / 2, height / 2, 1], [0, 0, 1], [width, height, 1]], float) @ h.T
    p = points[:, :2] / points[:, 2:3]
    shift = float(np.linalg.norm(p[0] - [width / 2, height / 2]) / width)
    zoom = float(np.linalg.norm(p[2] - p[1]) / np.hypot(width, height))
    return shift, max(zoom, 1 / zoom) if zoom > 0 else np.inf


class Follower:
    """Places the frames of a video, given in order. `add` for each frame read, then `result`."""

    def __init__(self, width: int, height: int, overlay: np.ndarray | None = None):
        """`overlay`: what a broadcast lays over the pictures (see `overlays`), at the video's size."""
        import cv2

        self.width, self.height = width, height
        self.scale = SIZE / width
        self.small = (SIZE, int(round(height * self.scale)))
        self.overlay = (
            None
            if overlay is None
            else cv2.resize(overlay.astype(np.uint8), self.small, interpolation=cv2.INTER_NEAREST).astype(bool)
        )
        self.look_size = (LOOK_W, int(round(height * LOOK_W / width)))
        self.look_mask = (
            None
            if overlay is None
            else cv2.resize(overlay.astype(np.uint8), self.look_size, interpolation=cv2.INTER_NEAREST).astype(bool)
        )
        self.look = None  # the last frame's small picture
        self.orb = cv2.ORB_create(FEATURES)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        # to and from the reduced picture the features are found on
        self.down = np.diag([self.scale, self.scale, 1.0])
        self.up = np.diag([1 / self.scale, 1 / self.scale, 1.0])
        self.keys: list[dict] = []  # frame, parent, warp (to the parent, video pixels), points, features
        self.frames: list[int] = []
        self.key: list[int] = []  # of each frame: the keyframe it is placed on, -1 when on none
        self.warp: list[np.ndarray] = []  # ...and the homography to it, video pixels
        self.inliers: list[int] = []
        self.change: list[float] = []  # how much the picture changed since the frame before (0 to 1)
        self.last = -1  # the keyframe of the frame before
        self.pending: list[tuple[int, object, object]] = []  # frames no keyframe placed: row, points, features
        self.thumb = None
        self.gray = None  # the last frame, reduced
        self.recent: list[tuple[int, np.ndarray, np.ndarray]] = []  # the last three frames: row, picture, people
        self.blobs: list[tuple[int, float, float, float, float]] = []  # frame, x, y, size, score

    # ------------------------------------------------------------------------------------------ features
    def _features(self, image: np.ndarray, boxes) -> tuple[list, np.ndarray | None]:
        import cv2

        gray = cv2.cvtColor(cv2.resize(image, self.small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        self.gray = gray
        self.look = cv2.resize(gray, self.look_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        thumb = cv2.resize(gray, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)
        self.change.append(0.0 if self.thumb is None else float(np.abs(thumb - self.thumb).mean() / 255))
        self.thumb = thumb
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4) * self.scale:  # people move: not the camera
            pad = 0.08 * (y2 - y1)
            mask[max(0, int(y1 - pad)) : int(y2 + pad) + 1, max(0, int(x1 - pad)) : int(x2 + pad) + 1] = 0
        points, features = self.orb.detectAndCompute(gray, mask)
        return np.float32([p.pt for p in points]).reshape(-1, 2), features

    def _match(self, points: np.ndarray, features, key: dict, look=None) -> tuple[np.ndarray | None, int]:
        """The homography from a frame to a keyframe (video pixels), and how many matches agree with it. `look`:
        the frame's small picture, to check that it looks like the keyframe once moved onto it."""
        import cv2

        if features is None or key["features"] is None or len(points) < ENOUGH or len(key["points"]) < ENOUGH:
            return None, 0
        pairs = self.matcher.knnMatch(features, key["features"], k=2)
        good = [a for a, *b in pairs if not b or a.distance < RATIO * b[0].distance]
        if len(good) < ENOUGH:
            return None, 0
        here = points[[m.queryIdx for m in good]]
        there = key["points"][[m.trainIdx for m in good]]
        h, kept = cv2.findHomography(here, there, cv2.RANSAC, RANSAC_PX)
        if h is None:
            return None, 0
        h = self.up @ h @ self.down
        if not _sane(h, self.width, self.height):
            return None, 0
        if self.overlay is not None:  # the score and the logos stay where they are whichever camera is on
            agreed = np.round(here[kept.ravel().astype(bool)]).astype(int)
            agreed[:, 0] = np.clip(agreed[:, 0], 0, self.small[0] - 1)
            agreed[:, 1] = np.clip(agreed[:, 1], 0, self.small[1] - 1)
            if int((~self.overlay[agreed[:, 1], agreed[:, 0]]).sum()) < ENOUGH:
                return None, 0
        if look is not None and key.get("look") is not None and not self._alike(h, look, key["look"]):
            return None, 0
        return h / h[2, 2], int(kept.sum())

    def _alike(self, h: np.ndarray, look: np.ndarray, other: np.ndarray) -> bool:
        """Whether a frame's small picture, moved by `h` (video pixels) onto a keyframe's, looks like it: another
        camera that only shares the channel's logo with it does not."""
        import cv2

        size = (look.shape[1], look.shape[0])
        to = np.diag([size[0] / self.width] * 2 + [1.0]) @ h @ np.diag([self.width / size[0]] * 2 + [1.0])
        moved_look = cv2.warpPerspective(look, to, size)
        inside = cv2.warpPerspective(np.ones_like(look), to, size) > 0.99
        if self.look_mask is not None:
            inside &= ~self.look_mask
        if inside.mean() < 0.1:
            return True  # too little in common to tell: the features decide
        return float(np.median(np.abs(moved_look - other)[inside])) <= UNLIKE

    # ------------------------------------------------------------------------------------------ placing
    def _new_key(self, frame: int, parent: int, warp: np.ndarray, points, features, look=None) -> int:
        self.keys.append(
            {"frame": frame, "parent": parent, "warp": warp, "points": points, "features": features, "look": look}
        )
        return len(self.keys) - 1

    def _place(self, row: int, points, features, look=None) -> bool:
        """Places one frame on the keyframe that matches it best; cuts a new keyframe when it has gone far from
        it. False when no keyframe places it."""
        order = [self.last] if self.last >= 0 else []
        best, best_h, best_n = -1, None, 0
        for attempt in range(2):
            for k in order:
                h, n = self._match(points, features, self.keys[k], look)
                if n > best_n:
                    best, best_h, best_n = k, h, n
            if best_n >= STRONG or attempt:
                break
            recent = [k for k in range(len(self.keys) - 1, -1, -1) if k != self.last][:TRIED]
            roots = [k for k, key in enumerate(self.keys) if key["parent"] < 0 and k != self.last and k not in recent]
            order = recent + roots
        if best_n < ENOUGH:
            return False
        shift, zoom = moved(best_h, self.width, self.height)
        corners = np.array([[0, 0, 1], [self.width, 0, 1], [self.width, self.height, 1], [0, self.height, 1]], float)
        there = corners @ best_h.T
        if np.abs(there[:, :2] / there[:, 2:3] - corners[:, :2]).max() < STILL_PX:
            best_h = np.eye(3)  # a camera on a tripod: no tremor added by the matching
        elif (best_n < STRONG or shift > FAR or zoom > ZOOM) and len(points) >= RICH:
            best, best_h = self._new_key(self.frames[row], best, best_h, points, features, look), np.eye(3)
        self.key[row], self.warp[row], self.inliers[row], self.last = best, best_h, best_n, best
        return True

    def _add(self, frame: int, image: np.ndarray, boxes=()) -> None:
        """One frame of the video (BGR), with the boxes of the people on it (x1, y1, x2, y2)."""
        points, features = self._features(image, boxes)
        look = self.look
        row = len(self.frames)
        self.frames.append(frame)
        self.key.append(-1)
        self.warp.append(np.full((3, 3), np.nan))
        self.inliers.append(0)
        if not self.keys:
            if len(points) >= RICH:
                self.last = self._new_key(frame, -1, np.eye(3), points, features, look)
                self.key[row], self.warp[row] = self.last, np.eye(3)
            return
        if self._place(row, points, features, look):
            self.pending = []
            return
        self.pending.append((row, points, features, look))
        rich = [p for p in self.pending if len(p[1]) >= RICH]
        if len(self.pending) >= LOST and rich:
            # another view: it starts on the first frame that can be a keyframe, the ones after it are placed on it
            first = rich[0]
            self.last = self._new_key(self.frames[first[0]], -1, np.eye(3), first[1], first[2], first[3])
            self.key[first[0]], self.warp[first[0]] = self.last, np.eye(3)
            for later in self.pending:
                if later[0] > first[0]:
                    self._place(*later)
            self.pending = []

    def add(self, frame: int, image: np.ndarray, boxes=()) -> None:
        """One frame of the video (BGR), with the boxes of the people on it (x1, y1, x2, y2)."""
        self._add(frame, image, boxes)
        self.recent = (self.recent + [(len(self.frames) - 1, self.gray, np.asarray(boxes, float).reshape(-1, 4))])[-3:]
        if len(self.recent) == 3:
            self._moving()

    def _to_root(self, row: int) -> tuple[int, np.ndarray]:
        """The view of a placed frame and the homography from its pixels to that view's reference picture."""
        k, warp = self.key[row], self.warp[row]
        while self.keys[k]["parent"] >= 0:
            warp = self.keys[k]["warp"] @ warp
            k = self.keys[k]["parent"]
        return k, warp

    def _moving(self) -> None:
        """What is on the middle one of the last three frames and neither on the one before nor on the one
        after, once the camera's own move is taken off: small, compact, away from the people."""
        import cv2

        (a, before, _), (b, here, people), (c, after, _) = self.recent
        if min(self.key[a], self.key[b], self.key[c]) < 0:
            return
        placed = [self._to_root(row) for row in (a, b, c)]
        if len({view for view, _ in placed}) != 1:
            return
        back = np.linalg.inv(placed[1][1])
        seen = []
        for (_, warp), picture in ((placed[0], before), (placed[2], after)):
            h = self.down @ back @ warp @ self.up
            still = np.abs(h / h[2, 2] - np.eye(3)).max() < 1e-9
            seen.append(
                picture if still else cv2.warpPerspective(picture, h, self.small, borderMode=cv2.BORDER_REPLICATE)
            )
        change = cv2.GaussianBlur(np.minimum(cv2.absdiff(here, seen[0]), cv2.absdiff(here, seen[1])), (3, 3), 0)
        # a camera that pans is never placed to the pixel: every edge of the hall then "moves" a little, and
        # only what changes more than nearly all the picture is kept
        level = max(DIFF, float(np.percentile(change[::3, ::3], DIFF_TOP)))
        mask = cv2.morphologyEx(
            (change > level).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        )
        count, _, stats, middles = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1 or count > BLOBS_NOISE:
            return
        x, y, w, h, area = (stats[1:, k].astype(float) for k in range(5))
        middles = middles[1:]
        longest, shortest = np.maximum(w, h), np.minimum(w, h)
        keep = (area >= BLOB_AREA[0]) & (area <= BLOB_AREA[1]) & (longest <= BLOB_SIDE) & (shortest >= 3)
        keep &= (area / (w * h) >= BLOB_FILL) & (longest / shortest <= BLOB_LONG)
        boxes = people * self.scale
        if len(boxes):
            inside = (
                (middles[:, None, 0] >= boxes[None, :, 0])
                & (middles[:, None, 0] <= boxes[None, :, 2])
                & (middles[:, None, 1] >= boxes[None, :, 1])
                & (middles[:, None, 1] <= boxes[None, :, 3])
            )
            keep &= ~inside.any(axis=1)
        chosen = np.flatnonzero(keep)
        if not len(chosen):
            return
        strength = np.array(
            [change[int(y[k]) : int(y[k] + h[k]), int(x[k]) : int(x[k] + w[k])].mean() for k in chosen]
        ) * (area[chosen] / (w[chosen] * h[chosen]))
        for k, score in sorted(zip(chosen, strength), key=lambda item: -item[1])[:BLOBS]:
            size = float(np.sqrt(4 * area[k] / np.pi)) / self.scale
            self.blobs.append(
                (self.frames[b], middles[k, 0] / self.scale, middles[k, 1] / self.scale, size, float(score) / 255)
            )

    def result(self) -> dict:
        """Arrays for detections.npz: of each frame its keyframe (`m_key`, -1: not placed), the homography to it
        (`m_warp`) and its support (`m_inliers`), how much the picture changed (`m_change`); of each keyframe its
        frame, its parent (-1: the first of a view) and the homography to that parent; and the small moving
        things (`d_frame`, `d_xy` and `d_size` in video pixels, `d_score` 0 to 1)."""
        return {
            "m_key": np.asarray(self.key, np.int32),
            "m_warp": np.asarray(self.warp, np.float64).reshape(-1, 3, 3),
            "m_inliers": np.asarray(self.inliers, np.int32),
            "m_change": np.asarray(self.change, np.float32),
            "k_frame": np.asarray([k["frame"] for k in self.keys], np.int32),
            "k_parent": np.asarray([k["parent"] for k in self.keys], np.int32),
            "k_warp": np.asarray([k["warp"] for k in self.keys], np.float64).reshape(-1, 3, 3),
            "d_frame": np.asarray([blob[0] for blob in self.blobs], np.int32),
            "d_xy": np.asarray([blob[1:3] for blob in self.blobs], np.float32).reshape(-1, 2),
            "d_size": np.asarray([blob[3] for blob in self.blobs], np.float32),
            "d_score": np.asarray([blob[4] for blob in self.blobs], np.float32),
        }


def views(found: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From the arrays of `Follower.result`: of each frame the view it belongs to (the index of the view's first
    keyframe, -1 when the frame is placed on none) and the homography from its pixels to that view's reference
    picture; and of each keyframe its view."""
    parent, to_parent = found["k_parent"], found["k_warp"]
    root = np.arange(len(parent))
    to_root = np.tile(np.eye(3), (len(parent), 1, 1))
    for k in range(len(parent)):  # a parent always comes before its children
        if parent[k] >= 0:
            root[k] = root[parent[k]]
            to_root[k] = to_root[parent[k]] @ to_parent[k]
    key = found["m_key"]
    placed = key >= 0
    view = np.where(placed, root[np.maximum(key, 0)], -1)
    warp = np.full((len(key), 3, 3), np.nan)
    warp[placed] = to_root[key[placed]] @ found["m_warp"][placed]
    warp[placed] /= warp[placed][:, 2:3, 2:3]
    return view, warp, root


def apply(warp: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Pixels (N, 2) through one homography (3, 3) or one per point (N, 3, 3). NaN stays NaN."""
    points = np.asarray(points, float).reshape(-1, 2)
    h = np.c_[points, np.ones(len(points))]
    out = h @ warp.T if warp.ndim == 2 else np.einsum("nij,nj->ni", warp, h)
    with np.errstate(divide="ignore", invalid="ignore"):
        return out[:, :2] / out[:, 2:3]
