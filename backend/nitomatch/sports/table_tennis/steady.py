"""A camera that turns a little (a television camera following the players, a phone nudged on its stand), and the
pictures that show something else.

The whole analysis works in one picture: the one the table's corners were clicked on (the reference). A camera that
turns or zooms without moving changes the picture by a homography; it is measured by following points of the
reference's still scenery (the table, the boards, the marks on the floor), the players being thrown out by RANSAC.
What is looked for in a frame (people, ball) is then put in the reference, and everything after that sees a camera
that never moved. The drawing on the video goes the other way (`Shake.to_frame`).

A camera that also changes its place (a crane between two games) shows the still scenery otherwise: near and far
things no longer move together, and following them from the reference loses the table, or puts it some pixels away. When
the scenery as a whole says it is the same view, the table's white border is looked for where it should be, and the
frame becomes one more reference (`View`), tied to the first by the table itself.

A frame that does not show the same view (a replay from another camera, a close-up, a title) has no homography:
nobody and no ball is looked for in it. Television matches and edited club videos are full of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .snap import on_lines

WORK_W = 960  # the pictures are compared at this width
STILL_PX = 2.0  # a camera moving less than this (pixels of a 1080p picture) is fixed
MIN_INLIERS = 30
MIN_SHARE = 0.3  # of the reference's points found again, for the same view
AROUND = 2.2  # the scenery followed: the table's outline, this many times larger
SAME_PLACE, SAME_SHARE = 100, 0.25  # points of the whole picture that go together, for a view seen from elsewhere
LINE_PX = 12.0  # ... where the table is this near (pixels of the analysis) to where they put it
MOST_VIEWS = 16


@dataclass
class Shake:
    """Per sample, the homography from the reference picture to the sample's (identity for a fixed camera)."""

    to_cur: np.ndarray | None = None  # (n, 3, 3), NaN where the view is another one; None: a fixed camera

    @property
    def moving(self) -> bool:
        return self.to_cur is not None

    def ok(self, i: int) -> bool:
        return self.to_cur is None or (0 <= i < len(self.to_cur) and bool(np.isfinite(self.to_cur[i, 0, 0])))

    def to_frame(self, i: int, pts) -> np.ndarray:
        """Points of the reference picture (n, 2) where the sample `i` shows them."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if self.to_cur is None or not len(self.to_cur):
            return pts
        H = self.to_cur[min(max(i, 0), len(self.to_cur) - 1)]
        if not np.isfinite(H[0, 0]):
            return np.full_like(pts, np.nan)
        q = np.c_[pts, np.ones(len(pts))] @ H.T
        return q[:, :2] / q[:, 2:3]

    def cuts(self) -> list[int]:
        """Samples where the view comes back after another one."""
        if self.to_cur is None:
            return []
        good = np.isfinite(self.to_cur[:, 0, 0])
        return [int(i) for i in np.flatnonzero(good[1:] & ~good[:-1]) + 1]


@dataclass(eq=False)
class View:
    """A picture the still scenery is followed from."""

    gray: np.ndarray
    pts: np.ndarray | None
    from_ref: np.ndarray  # homography from the reference to it


class Steady:
    VERSION = 2  # of what it finds, for the caches

    def __init__(self, reference: np.ndarray, corners=None):
        """`corners`: the table's, in the reference. The points followed are taken around it: the public moves by
        itself, a television scoreboard does not move with the view."""
        self.h, self.w = reference.shape[:2]
        self.k = min(1.0, WORK_W / self.w)
        self.corners = None
        if corners is not None:
            c = np.asarray(corners, dtype=np.float64)
            exact = on_lines(reference, c, LINE_PX)
            self.corners = c if exact is None else exact[0]
        first = self._view(self._gray(reference), corners, np.eye(3))
        # the view followed now comes first
        self.views = [first]
        self.blank = first.pts is None or len(first.pts) < MIN_INLIERS
        self.last = np.eye(3)
        self.orb = cv2.ORB_create(1500)
        self.kp, self.des = self.orb.detectAndCompute(first.gray, None)

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return g if self.k == 1.0 else cv2.resize(g, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA)

    def _view(self, gray: np.ndarray, corners, from_ref: np.ndarray) -> View:
        mask = None
        if corners is not None:
            c = np.asarray(corners, dtype=np.float64)
            c = (c - c.mean(axis=0)) * AROUND + c.mean(axis=0)
            mask = np.zeros(gray.shape, np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.round(c * self.k).astype(np.int32)), 255)
        pts = cv2.goodFeaturesToTrack(gray, 400, 0.005, 7, mask=mask)
        if pts is None or len(pts) < 2 * MIN_INLIERS:
            pts = cv2.goodFeaturesToTrack(gray, 400, 0.01, 9)
        return View(gray, pts, from_ref)

    def _follow(self, view: View, cur: np.ndarray, guess: np.ndarray) -> np.ndarray | None:
        """The homography reference -> `cur`, by the points of `view`; `guess`: about what it is."""
        p0 = view.pts
        p1 = cv2.perspectiveTransform(p0, guess @ np.linalg.inv(view.from_ref)).astype(np.float32)
        p1, st, _err = cv2.calcOpticalFlowPyrLK(
            view.gray, cur, p0, p1, winSize=(21, 21), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )  # fmt: skip
        good = st.ravel() == 1
        if good.sum() < MIN_INLIERS:
            return None
        H, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 1.5)
        if H is None or inl.sum() < max(MIN_INLIERS, MIN_SHARE * len(p0)):
            return None
        return H @ view.from_ref

    def _match(self, cur: np.ndarray) -> tuple[np.ndarray, bool] | None:
        """The view found from nothing (after a cut, a fast move), and whether the whole picture says it is the same."""
        kp, des = self.orb.detectAndCompute(cur, None)
        if des is None or self.des is None or len(kp) < MIN_INLIERS:
            return None
        ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self.des, des)
        if len(ms) < MIN_INLIERS:
            return None
        a = np.float32([self.kp[m.queryIdx].pt for m in ms])
        b = np.float32([kp[m.trainIdx].pt for m in ms])
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
        if H is None or inl.sum() < MIN_INLIERS:
            return None
        return H, bool(inl.sum() >= max(SAME_PLACE, SAME_SHARE * len(ms)))

    def _elsewhere(self, frame: np.ndarray, cur: np.ndarray, guess: np.ndarray) -> np.ndarray | None:
        """The same view from a camera that changed its place: `frame` becomes a reference when the table's border is
        seen where `guess` puts it."""
        if self.corners is None or len(self.views) >= MOST_VIEWS:
            return None
        ref = np.float32(self.corners * self.k)
        about = cv2.perspectiveTransform(ref[None], guess)[0] / self.k
        size = cv2.contourArea(np.float32(about)) / max(cv2.contourArea(np.float32(self.corners)), 1.0)
        if not (cv2.isContourConvex(np.float32(about)) and 0.4 < size < 2.5):
            return None
        table = on_lines(frame, about.astype(np.float64), LINE_PX)
        if table is None:
            return None
        H = cv2.getPerspectiveTransform(ref, np.float32(table[0] * self.k))
        view = self._view(cur, table[0], H)
        if view.pts is None or len(view.pts) < MIN_INLIERS:
            return None
        self.views.insert(0, view)
        return H

    def find(self, frame: np.ndarray) -> np.ndarray | None:
        """The homography reference -> `frame` (full-size pixels), None when the frame shows another view."""
        if self.blank:
            return np.eye(3)
        cur = self._gray(frame)
        H = self._follow(self.views[0], cur, self.last)
        if H is None:
            found = self._match(cur)
            if found is None:
                return None
            for view in list(self.views):
                H = self._follow(view, cur, found[0])
                if H is not None:
                    self.views.remove(view)
                    self.views.insert(0, view)
                    break
            else:
                H = self._elsewhere(frame, cur, found[0]) if found[1] else None
            if H is None:
                return None
        self.last = H
        S = np.diag([self.k, self.k, 1.0])
        out = np.linalg.inv(S) @ H @ S
        return out / out[2, 2]

    def warp(self, frame: np.ndarray, to_cur: np.ndarray) -> np.ndarray:
        """The frame redrawn as the reference camera would have seen it."""
        return cv2.warpPerspective(frame, to_cur, (self.w, self.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def shift(H: np.ndarray, w: int, h: int) -> float:
    """How far a homography moves the picture (the middle and four points around it), in pixels."""
    p = np.array([[0.5, 0.5], [0.25, 0.3], [0.75, 0.3], [0.25, 0.7], [0.75, 0.7]]) * [w, h]
    q = np.c_[p, np.ones(5)] @ H.T
    return float(np.linalg.norm(q[:, :2] / q[:, 2:3] - p, axis=1).mean())
