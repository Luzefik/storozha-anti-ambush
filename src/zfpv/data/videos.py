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
from zfpv.utils import save_json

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
    occluded: frozenset[int] = frozenset()  # frames where every drone is marked occluded
    crop: tuple[int, int] | None = None  # visible columns [x0, x1), None = full width

    def fps(self) -> float:
        cap = cv2.VideoCapture(str(self.path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps

    def is_ignored(self, frame: int) -> bool:
        return any(first <= frame <= last for first, last in self.ignore)

    def frames(self, stride: int = 1) -> list[int]:
        return [i for i in range(0, self.n_frames, stride) if not self.is_ignored(i)]

    def gt(self, frame: int) -> np.ndarray:
        """Boxes in the pixels of the (possibly cropped) image that read() yields."""
        boxes = self.boxes.get(frame, NO_BOXES)
        if self.crop and len(boxes):
            x0, x1 = self.crop
            boxes = np.clip(boxes - [x0, 0, x0, 0], 0, [x1 - x0, np.inf, x1 - x0, np.inf])
        return boxes

    def find_black_bars(self, samples: int = 15, dark: int = 25, min_share: float = 0.05) -> None:
        """Set crop to hide black side bars (portrait clips saved as landscape).

        They waste most of the model input: without them the drone is up to 3x larger.
        Never cuts into an annotated box.
        """
        cap = cv2.VideoCapture(str(self.path))
        peak = None
        for i in np.linspace(0, self.n_frames - 1, samples).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))  # approximate seek is fine here
            ok, image = cap.read()
            if ok:
                # 99th percentile, not max: compression noise sparkles inside the bars
                columns = np.percentile(image.max(axis=2), 99, axis=0)
                peak = columns if peak is None else np.maximum(peak, columns)
        cap.release()
        if peak is None or not (peak > dark).any():
            return
        visible = np.flatnonzero(peak > dark)
        x0, x1 = int(visible[0]), int(visible[-1]) + 1
        for boxes in self.boxes.values():
            x0 = min(x0, int(boxes[:, 0].min()))
            x1 = max(x1, int(np.ceil(boxes[:, 2].max())))
        if len(peak) - (x1 - x0) >= min_share * len(peak):
            self.crop = (x0, x1)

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
                    yield n, image[:, slice(*self.crop)] if self.crop else image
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


def occluded_frames(coco: dict) -> frozenset[int]:
    frame_of = {im["id"]: int(Path(im["file_name"]).stem.split("_")[-1]) for im in coco["images"]}
    flags: dict[int, list[bool]] = {}
    for ann in coco["annotations"]:
        flag = bool(ann.get("attributes", {}).get("occluded", False))
        flags.setdefault(frame_of[ann["image_id"]], []).append(flag)
    return frozenset(f for f, values in flags.items() if all(values))


def load_catalog(cfg: dict) -> dict[str, Video]:
    catalog = {}
    raw = Path(cfg["paths"]["raw_dir"])
    if raw.is_dir():
        for row in load_manifest(Path(cfg["paths"]["split_manifest"])).itertuples():
            with zipfile.ZipFile(raw / "labels" / f"spie-{row.video}.zip") as zf:
                coco = json.loads(zf.read("annotations/instances_default.json"))
            n, boxes = parse_coco(coco)
            path = raw / "videos" / f"{row.video}.mp4"
            catalog[row.video] = Video(
                row.video,
                path,
                n,
                boxes,
                row.split,
                bool(row.is_night),
                occluded=occluded_frames(coco),
            )
    nv = cfg["new_videos"]
    annotations = Path(nv["annotations_dir"]).glob("vid*.json")
    for ann in sorted(annotations, key=lambda p: int(p.stem.removeprefix("vid"))):
        coco = json.loads(ann.read_text(encoding="utf-8"))
        n, boxes = parse_coco(coco)
        path = Path(nv["videos_dir"]) / f"{ann.stem}.mp4"
        ignore = nv["ignore"].get(ann.stem, [])
        catalog[ann.stem] = Video(
            ann.stem, path, n, boxes, "new", ignore=ignore, occluded=occluded_frames(coco)
        )
    if cfg["crop_black_bars"]:
        _load_crops(catalog, Path(cfg["paths"]["frames_dir"]).parent / "crops.json")
    return catalog


def _load_crops(catalog: dict[str, Video], cache: Path) -> None:
    """Finding the bars takes about a minute for all videos, so remember the answer."""
    known = json.loads(cache.read_text()) if cache.exists() else {}
    for v in catalog.values():
        key = f"{v.name}:{v.path.stat().st_size}"  # a replaced file is measured again
        if key not in known:
            v.find_black_bars()
            known[key] = v.crop
        v.crop = tuple(known[key]) if known[key] else None
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_json(cache, known)


def select(catalog: dict[str, Video], which: str) -> list[str]:
    """'new', 'val', 'test', 'train' or comma-separated video names."""
    names = [v.name for v in catalog.values() if v.split == which]
    names = names or [n for n in which.split(",") if n in catalog]
    if not names:
        raise ValueError(f"no videos match {which!r}")
    return names
