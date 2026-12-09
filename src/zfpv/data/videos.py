"""One catalogue of every annotated video: Z-FPV-v1 plus our own vid1..vid10.

Frames are read straight from the mp4, sequentially (seeking can land on a neighbour).
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from zfpv.data.split import load_manifest

NO_BOXES = np.zeros((0, 4))


@dataclass
class Video:
    name: str
    path: Path
    n_frames: int
    boxes: dict[int, np.ndarray]  # frame -> (K, 4) xyxy px
    split: str  # train / val / test (Z-FPV-v1) or new
    is_night: bool = False
    ignore: list[list[int]] = field(default_factory=list)

    def is_ignored(self, frame: int) -> bool:
        return any(first <= frame <= last for first, last in self.ignore)

    def frames(self, stride: int = 1) -> list[int]:
        return [i for i in range(0, self.n_frames, stride) if not self.is_ignored(i)]

    def gt(self, frame: int) -> np.ndarray:
        return self.boxes.get(frame, NO_BOXES)

    def read(self, frames: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (index, BGR frame). Raises if the video does not match its annotations."""
        wanted = set(frames)
        cap = cv2.VideoCapture(str(self.path))
        n = 0
        try:
            while cap.grab():
                if n in wanted:
                    ok, image = cap.retrieve()
                    if not ok:
                        raise OSError(f"{self.path}: cannot decode frame {n}")
                    yield n, image
                n += 1
        finally:
            cap.release()
        if n != self.n_frames:
            raise ValueError(f"{self.path}: {n} frames, annotations list {self.n_frames}")


def parse_coco(coco: dict) -> tuple[int, dict[int, np.ndarray]]:
    """-> (number of frames, {frame: (K, 4) xyxy clipped to the image})."""
    images = {img["id"]: img for img in coco["images"]}
    boxes: dict[int, list] = {}
    for ann in coco["annotations"]:
        img = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(img["width"], x + w), min(img["height"], y + h)
        if x2 > x1 and y2 > y1:
            frame = int(Path(img["file_name"]).stem.split("_")[-1])
            boxes.setdefault(frame, []).append([x1, y1, x2, y2])
    return len(images), {k: np.array(v) for k, v in boxes.items()}


def load_catalog(cfg: dict) -> dict[str, Video]:
    catalog = {}
    raw = Path(cfg["paths"]["raw_dir"])
    if raw.is_dir():
        for row in load_manifest(Path(cfg["paths"]["split_manifest"])).itertuples():
            with zipfile.ZipFile(raw / "labels" / f"spie-{row.video}.zip") as zf:
                n, boxes = parse_coco(json.loads(zf.read("annotations/instances_default.json")))
            path = raw / "videos" / f"{row.video}.mp4"
            catalog[row.video] = Video(row.video, path, n, boxes, row.split, bool(row.is_night))
    nv = cfg["new_videos"]
    annotations = Path(nv["annotations_dir"]).glob("vid*.json")
    for ann in sorted(annotations, key=lambda p: int(p.stem.removeprefix("vid"))):
        n, boxes = parse_coco(json.loads(ann.read_text(encoding="utf-8")))
        path = Path(nv["videos_dir"]) / f"{ann.stem}.mp4"
        ignore = nv["ignore"].get(ann.stem, [])
        catalog[ann.stem] = Video(ann.stem, path, n, boxes, "new", ignore=ignore)
    return catalog


def select(catalog: dict[str, Video], which: str) -> list[str]:
    """'new', 'val', 'test', 'train' or comma-separated video names."""
    names = [v.name for v in catalog.values() if v.split == which]
    names = names or [n for n in which.split(",") if n in catalog]
    if not names:
        raise ValueError(f"no videos match {which!r}")
    return names
