"""Several detectors as one: boxes that more of them agree on score higher."""

from __future__ import annotations

import numpy as np

from zfpv.eval.detector import Detector
from zfpv.eval.metrics import iou_matrix


def fuse(predictions: list[np.ndarray], iou_threshold: float = 0.5) -> np.ndarray:
    """Weighted box fusion. The score is the mean over ALL models, absent ones count as 0."""
    n = len(predictions)
    dets = np.vstack([np.column_stack([p, np.full(len(p), m)]) for m, p in enumerate(predictions)])
    dets = dets[np.argsort(-dets[:, 4], kind="stable")]
    out = []
    while len(dets):
        near = iou_matrix(dets[:1, :4], dets[:, :4])[0] >= iou_threshold
        near[0] = True
        group = dets[near]
        # sorted by score, so the first one of each model is its best
        best = group[np.unique(group[:, 5], return_index=True)[1]]
        box = np.average(best[:, :4], axis=0, weights=best[:, 4] + 1e-9)
        out.append([*box, best[:, 4].sum() / n])
        dets = dets[~near]
    out = np.array(out, float).reshape(-1, 5)
    return out[np.argsort(-out[:, 4], kind="stable")]


class EnsembleDetector:
    def __init__(self, members: list[Detector]):
        self.name = " + ".join(m.name for m in members)
        self._members = members

    def predict(self, frames):
        each = [m.predict(frames) for m in self._members]
        return [fuse([np.asarray(p, float).reshape(-1, 5) for p in frame]) for frame in zip(*each)]
