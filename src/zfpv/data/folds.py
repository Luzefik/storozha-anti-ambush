"""Cross-validation by video, and the YOLO training set for one fold."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

from zfpv.data.videos import Video
from zfpv.utils import save_json


def make_folds(videos: list[Video], k: int, groups: list[list[str]]) -> list[list[str]]:
    """Split videos into k folds. Night videos are spread first, then the longest.

    groups: videos that show the same footage and must never be separated (leakage).
    """
    owner = {name: group[0] for group in groups for name in group}
    units: dict[str, list[Video]] = {}
    for v in videos:
        units.setdefault(owner.get(v.name, v.name), []).append(v)

    def priority(unit: list[Video]):
        return (
            not any(v.is_night for v in unit),
            unit[0].split == "new",  # spread each source on its own
            -sum(v.n_frames for v in unit),
        )

    folds: list[list[str]] = [[] for _ in range(k)]
    for i, unit in enumerate(sorted(units.values(), key=priority)):
        folds[i % k] += [v.name for v in unit]
    return folds


def yolo_label(boxes, width: int, height: int) -> str:
    return "\n".join(
        f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
        f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        for x1, y1, x2, y2 in boxes
    )


def training_frames(video: Video, stride_pos: int, stride_neg: int) -> list[int]:
    """Neighbouring frames are near-duplicates: keep a few, fewer still without a drone."""
    pos = [i for i in video.frames() if i in video.boxes][::stride_pos]
    neg = [i for i in video.frames() if i not in video.boxes][::stride_neg]
    return sorted(pos + neg)


def write_frames(video: Video, frames: list[int], root: Path) -> list[Path]:
    """root/images/<video>/*.jpg + root/labels/<video>/*.txt, skipping what exists."""
    images, labels = root / "images" / video.name, root / "labels" / video.name
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    # Existing files prove nothing: a power cut leaves empty ones, and an empty label means
    # "no drone". Only frames listed here are known to have reached the disk.
    marker = root / f"{video.name}.json"
    finished = set(json.loads(marker.read_text())) if marker.exists() else set()
    if todo := [i for i in frames if i not in finished]:
        for i, image in video.read(todo):
            image = np.ascontiguousarray(image)
            cv2.imwrite(str(images / f"{i:06d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            h, w = image.shape[:2]
            (labels / f"{i:06d}.txt").write_text(yolo_label(video.gt(i), w, h))
        os.sync()
        save_json(marker, sorted(finished | set(todo)))
    return [(images / f"{i:06d}.jpg").resolve() for i in frames]


def build_dataset(cfg: dict, name: str, train: list[Video], opts=None, weights=None) -> Path:
    """Write train.txt / val.txt / data.yaml for one training run, return data.yaml.

    opts: see zfpv.data.extra.extend.
    """
    from zfpv.data.extra import extend

    out = Path(cfg["paths"]["fold_dir"]) / name
    out.mkdir(parents=True, exist_ok=True)
    # cropped and uncropped frames must not mix
    root = Path(cfg["paths"]["sampled_dir"]) / ("crop" if cfg["crop_black_bars"] else "full")
    # val is never used (fixed number of epochs), but Ultralytics wants one
    for split, videos, options in (("train", train, opts or {}), ("val", train[:1], {})):
        paths = extend(cfg, videos, options, root, out, weights)
        (out / f"{split}.txt").write_text("\n".join(map(str, paths)) + "\n")
    spec = {
        "path": str(out.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "names": dict(enumerate(cfg["dataset"]["class_names"])),
    }
    (out / "data.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return out / "data.yaml"
