"""Temporal smoothing for any detector: a box must persist to keep a high score.

A one-frame false alarm drops to score / window, a steady drone keeps its score. Causal
(past frames only), so it also works live. Never adds boxes, only rescores them.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class CameraMotion:
    """Affine from the previous frame to this one (the camera is handheld or on a UGV)."""

    def __init__(self, width: int = 480):
        self.width = width
        self.previous = None

    def update(self, frame: np.ndarray) -> np.ndarray:
        identity = np.float32([[1, 0, 0], [0, 1, 0]])
        r = min(1.0, self.width / frame.shape[1])
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=r, fy=r), cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, gray
        if previous is None or previous.shape != gray.shape:
            return identity
        points = cv2.goodFeaturesToTrack(previous, 300, 0.01, 7)
        if points is None or len(points) < 12:
            return identity
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
        ok = ok.ravel().astype(bool)
        if ok.sum() < 12:
            return identity
        affine, inliers = cv2.estimateAffinePartial2D(points[ok], moved[ok])
        # few inliers: a scene cut or moving smoke, not camera motion
        if affine is None or inliers.mean() < 0.4:
            return identity
        affine = affine.astype(np.float32)
        affine[:, 2] /= r
        return affine


class TrackSmoother:
    def __init__(self, window: int = 5, min_score: float = 0.01, max_boxes: int = 30):
        self.window, self.min_score, self.max_boxes = window, min_score, max_boxes
        self.reset()

    def reset(self) -> None:
        """Call before every video."""
        self.motion = CameraMotion()
        self.tracks: list[tuple[np.ndarray, deque]] = []

    def update(self, pred: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """(K, 5) boxes of this frame -> the same boxes with smoothed scores."""
        affine = self.motion.update(frame)
        pred = pred[pred[:, 4] >= self.min_score]
        pred = pred[np.argsort(-pred[:, 4], kind="stable")][: self.max_boxes].copy()
        warped = [_warp(box, affine) for box, _ in self.tracks]
        free = set(range(len(self.tracks)))
        updated = []
        for i, row in enumerate(pred):
            best = min(free, key=lambda t: _distance(row[:4], warped[t]), default=None)
            if best is not None and _distance(row[:4], warped[best]) <= 1:
                free.remove(best)
                history = self.tracks[best][1]
            else:
                history = deque(maxlen=self.window)
            history.append(row[4])
            updated.append((row[:4].copy(), history))
            pred[i, 4] = sum(history) / self.window
        for t in free:  # not seen in this frame: remember it for a while
            history = self.tracks[t][1]
            history.append(0.0)
            if any(history):
                updated.append((warped[t], history))
        self.tracks = updated
        return pred


def _warp(box: np.ndarray, affine: np.ndarray) -> np.ndarray:
    centre = affine @ [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 1]
    scale = np.sqrt(abs(np.linalg.det(affine[:, :2])))
    half = (box[2:] - box[:2]) / 2 * scale
    return np.concatenate([centre - half, centre + half])


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    """<= 1 means the same object. Centres, not IoU: an 8 px box loses all IoU to jitter."""
    side_a, side_b = np.sqrt(np.prod(a[2:] - a[:2])), np.sqrt(np.prod(b[2:] - b[:2]))
    ratio = max(side_a, side_b) / max(min(side_a, side_b), 1e-6)
    if ratio > 2.5:
        return np.inf
    gap = np.hypot(*((a[:2] + a[2:]) / 2 - (b[:2] + b[2:]) / 2))
    return gap / max(side_a, side_b, 16.0)
