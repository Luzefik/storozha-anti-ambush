"""SAHI for any detector: predict on overlapping tiles plus the whole frame, then merge."""

from __future__ import annotations

import numpy as np

from zfpv.data.tiling import predict_tiled
from zfpv.eval.detector import Detector


class TiledDetector:
    def __init__(self, detector: Detector, tile: int, overlap: float):
        self.name = f"{detector.name}+sahi"
        self._detector, self._tile, self._overlap = detector, tile, overlap

    def predict(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        return [
            predict_tiled(self._predict_one_by_one, f, self._tile, self._overlap) for f in frames
        ]

    def _predict_one_by_one(self, images: list[np.ndarray]) -> list[np.ndarray]:
        # not as one batch: nine 1280 px images at once need several GB of a shared GPU
        return [self._detector.predict([np.ascontiguousarray(im)])[0] for im in images]
