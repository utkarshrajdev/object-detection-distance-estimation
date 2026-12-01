"""Track detected objects across frames with sparse Lucas-Kanade optical flow.

Each track owns a set of Shi-Tomasi corners inside its box. Every frame the corners
are propagated with pyramidal LK (forward-backward checked) and the box is shifted /
scaled by the median motion. When fresh detections arrive they are matched to the
propagated boxes by IoU. Running the (expensive) detector only every N frames and
bridging the gap with flow is itself an edge-device optimisation.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import cv2
import numpy as np

LK_PARAMS = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@dataclass
class Track:
    id: int
    box: np.ndarray                  # x1 y1 x2 y2
    key: str
    payload: object = None           # e.g. the NavObject from the last detection
    points: Optional[np.ndarray] = None
    velocity_px: np.ndarray = field(default_factory=lambda: np.zeros(2))
    age: int = 0
    misses: int = 0
    history: List[np.ndarray] = field(default_factory=list)

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])


class FlowTracker:
    def __init__(self, iou_thresh: float = 0.3, max_misses: int = 15, max_points: int = 30, history: int = 30):
        self.iou_thresh, self.max_misses, self.max_points, self.history_len = iou_thresh, max_misses, max_points, history
        self.tracks: List[Track] = []
        self._prev: Optional[np.ndarray] = None
        self._ids = itertools.count(1)

    def _seed_points(self, gray: np.ndarray, box) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = (int(v) for v in box)
        mask = np.zeros_like(gray)
        mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 255
        return cv2.goodFeaturesToTrack(gray, self.max_points, 0.01, 3, mask=mask)

    def _propagate(self, gray: np.ndarray) -> None:
        for t in self.tracks:
            if t.points is None or len(t.points) < 3:
                t.box = t.box + np.tile(t.velocity_px, 2)  # constant-velocity fallback
                continue
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self._prev, gray, t.points, None, **LK_PARAMS)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev, p1, None, **LK_PARAMS)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.abs(t.points - p0r).reshape(-1, 2).max(1) < 1.0)
            if good.sum() < 3:
                t.points = None
                continue
            old, new = t.points[good].reshape(-1, 2), p1[good].reshape(-1, 2)
            shift = np.median(new - old, axis=0)
            # scale from change in spread of the point cloud (objects grow as they approach)
            d_old = np.linalg.norm(old - old.mean(0), axis=1).mean()
            d_new = np.linalg.norm(new - new.mean(0), axis=1).mean()
            scale = float(np.clip(d_new / d_old, 0.9, 1.1)) if d_old > 1e-3 else 1.0
            c = t.center + shift
            hw, hh = (t.box[2] - t.box[0]) * scale / 2, (t.box[3] - t.box[1]) * scale / 2
            t.box = np.array([c[0] - hw, c[1] - hh, c[0] + hw, c[1] + hh])
            t.velocity_px = shift
            t.points = new.reshape(-1, 1, 2).astype(np.float32)

    def update(self, frame_bgr: np.ndarray, detections: Optional[Sequence] = None) -> List[Track]:
        """``detections``: iterable of (xyxy, key, payload) or None on flow-only frames."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._prev is not None:
            self._propagate(gray)

        if detections is not None:
            dets = list(detections)
            pairs = sorted(
                ((iou(t.box, d[0]), ti, di) for ti, t in enumerate(self.tracks) for di, d in enumerate(dets) if t.key == d[1]),
                reverse=True,
            )
            used_t, used_d = set(), set()
            for score, ti, di in pairs:
                if score < self.iou_thresh or ti in used_t or di in used_d:
                    continue
                used_t.add(ti), used_d.add(di)
                t, (box, key, payload) = self.tracks[ti], dets[di]
                t.box, t.payload, t.misses = np.asarray(box, float), payload, 0
                t.points = self._seed_points(gray, box)
            for ti, t in enumerate(self.tracks):
                if ti not in used_t:
                    t.misses += 1
            for di, (box, key, payload) in enumerate(dets):
                if di not in used_d:
                    self.tracks.append(Track(next(self._ids), np.asarray(box, float), key, payload, self._seed_points(gray, box)))
            self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

        h, w = gray.shape
        for t in self.tracks:
            t.age += 1
            t.history = (t.history + [t.center.copy()])[-self.history_len:]
        # drop tracks that drifted out of the frame
        self.tracks = [t for t in self.tracks if t.box[2] > 0 and t.box[0] < w and t.box[3] > 0 and t.box[1] < h]
        self._prev = gray
        return self.tracks
