"""Ultralytics adapter: BGR frame -> (K, 5) [x1, y1, x2, y2, score] in frame pixels."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class YoloDetector:
    def __init__(self, weights: Path, imgsz: int, device: str, conf: float = 0.001):
        # own settings file: other projects on this machine share the default one
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
        from ultralytics import YOLO

        self.name = f"{Path(weights).parent.parent.name}@{imgsz}"
        self._model = YOLO(str(weights))
        self._kwargs = {"imgsz": imgsz, "device": device, "conf": conf, "verbose": False}

    def predict(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for result in self._model.predict(frames, **self._kwargs):
            boxes = result.boxes
            out.append(np.column_stack([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()]))
        return out
