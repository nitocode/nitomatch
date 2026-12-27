"""A camera that turns a little (a television camera following the rally, a phone nudged on its stand).

The whole analysis works in one picture: the one the court's corners were clicked on (the reference). A camera that
turns about its own centre moves the picture by a homography; it is measured on each sample by following points of
the reference's still scenery (lines, stands, fences), the players being thrown out by RANSAC. The samples are then
redrawn in the reference (`Steady.warp`), and everything after that sees a camera that never moved. The HUD goes the
other way (`Shake.to_frame`).

`measure` first looks at a few dozen pictures spread over the video: a camera on a stand is told apart there, and
costs nothing afterwards. A sample that does not show the same view (a replay, a close-up, the public) has no
homography: nobody and no ball is looked for in it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from nitobad.video import Capture

WORK_W = 960  # the pictures are compared at this width
STILL_PX = 2.0  # a camera moving less than this (pixels of a 1080p picture) is fixed
MIN_INLIERS = 30
MIN_SHARE = 0.3  # of the reference's points found again, for the same view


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


class Steady:
    def __init__(self, reference: np.ndarray, corners=None):
        """`corners`: the court's, in the reference. The points followed are then taken around it: the leaves of a
        tree and the public move by themselves."""
        self.h, self.w = reference.shape[:2]
        self.k = min(1.0, WORK_W / self.w)
        self.ref = self._gray(reference)
        mask = None
        if corners is not None:
            c = np.asarray(corners, dtype=np.float64)
            c = (c - c.mean(axis=0)) * 1.25 + c.mean(axis=0)
            mask = np.zeros(self.ref.shape, np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.round(c * self.k).astype(np.int32)), 255)
        self.pts = cv2.goodFeaturesToTrack(self.ref, 400, 0.005, 7, mask=mask)
        if self.pts is None or len(self.pts) < 2 * MIN_INLIERS:
            self.pts = cv2.goodFeaturesToTrack(self.ref, 400, 0.01, 9)
        self.last = np.eye(3)
        self.orb = cv2.ORB_create(1500)
        self.kp, self.des = self.orb.detectAndCompute(self.ref, None)

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return g if self.k == 1.0 else cv2.resize(g, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA)

    def _follow(self, cur: np.ndarray, guess: np.ndarray) -> np.ndarray | None:
        p0 = self.pts
        p1 = cv2.perspectiveTransform(p0, guess).astype(np.float32)
        p1, st, _err = cv2.calcOpticalFlowPyrLK(
            self.ref, cur, p0, p1, winSize=(21, 21), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )  # fmt: skip
        good = st.ravel() == 1
        if good.sum() < MIN_INLIERS:
            return None
        H, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 1.5)
        if H is None or inl.sum() < max(MIN_INLIERS, MIN_SHARE * len(p0)):
            return None
        return H

    def _match(self, cur: np.ndarray) -> np.ndarray | None:
        """The view found from nothing (after a cut, a fast move)."""
        kp, des = self.orb.detectAndCompute(cur, None)
        if des is None or self.des is None or len(kp) < MIN_INLIERS:
            return None
        ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self.des, des)
        if len(ms) < MIN_INLIERS:
            return None
        a = np.float32([self.kp[m.queryIdx].pt for m in ms])
        b = np.float32([kp[m.trainIdx].pt for m in ms])
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
        return H if H is not None and inl.sum() >= MIN_INLIERS else None

    def find(self, frame: np.ndarray) -> np.ndarray | None:
        """The homography reference -> `frame` (full-size pixels), None when the frame shows another view."""
        if self.pts is None or len(self.pts) < MIN_INLIERS:
            return np.eye(3)
        cur = self._gray(frame)
        H = self._follow(cur, self.last)
        if H is None:
            H = self._match(cur)
            H = self._follow(cur, H) if H is not None else None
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


def moves(video: Path, reference: np.ndarray, corners=None, n: int = 24) -> bool:
    """Whether the camera of a video turns, from pictures spread over it."""
    st = Steady(reference, corners)
    cap = Capture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    seen, moved = 0, 0
    for f in np.linspace(0, max(0, total - 2), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, frame = cap.read()
        if not ok:
            continue
        H = st.find(frame)
        seen += 1
        if H is None or shift(H, st.w, st.h) > STILL_PX * st.h / 1080:
            moved += 1
    cap.release()
    return seen > 0 and moved > 0.12 * seen
