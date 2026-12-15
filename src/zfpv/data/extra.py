"""Changes to one fold's training set. Everything here sees training videos only.

Frames are written below data/ (gitignored): Z-FPV-v1 pictures must not be published.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import cv2
import numpy as np

from zfpv.data.folds import training_frames, write_frames, yolo_label
from zfpv.data.tiling import boxes_in_tile
from zfpv.data.videos import Video
from zfpv.eval.metrics import iou_matrix
from zfpv.utils import save_json

INPUT = 1280  # drone sizes below are meant at this model input


def even(items: list, n: int) -> list:
    """Exactly n items in order: evenly thinned out, or repeated when there are too few."""
    return [items[i * len(items) // n] for i in range(n)] if items else []


def false_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """Best score of a box that does not touch a drone."""
    if len(pred) and len(gt):
        pred = pred[iou_matrix(pred[:, :4], gt).max(axis=1) < 0.1]
    return float(pred[:, 4].max()) if len(pred) else 0.0


def pick_hard(scores: dict[int, float], n: int, min_score: float) -> list[int]:
    best = sorted((i for i in scores if scores[i] >= min_score), key=lambda i: -scores[i])
    return sorted(best[:n])


def hard_frames(cfg: dict, videos: list[Video], spec: dict, weights: Path, out: Path) -> dict:
    """{video: frames} where the fold's own earlier model raises a false alarm.

    weights must come from the same fold, otherwise held-out videos leak in.
    spec: {from, per_video, min_score, control}. control: as many random frames instead, to
    tell "hard frames help" from "more frames help".
    """
    from zfpv.train.fit import load_detector

    detector = load_detector(weights, cfg, cfg["train"]["device"])
    rng = random.Random(cfg["seed"])
    chosen, log = {}, {}
    for v in videos:
        used = set(training_frames(v, cfg["cv"]["stride_pos"], cfg["cv"]["stride_neg"]))
        todo = [i for i in v.frames(3) if i not in used]
        scores = {}
        for i, image in v.read(todo):
            scores[i] = false_score(detector.predict([np.ascontiguousarray(image)])[0], v.gt(i))
        picked = pick_hard(scores, spec["per_video"], spec["min_score"])
        log[v.name] = {"scanned": len(todo), "scores": {i: round(scores[i], 4) for i in picked}}
        if spec.get("control"):
            picked = sorted(rng.sample(todo, len(picked)))
        chosen[v.name] = picked
    save_json(out / "hard.json", log)
    return chosen


def read_frame(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """A frame written by write_frames -> (image, xyxy boxes)."""
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    label = Path(str(path.parent).replace("/images/", "/labels/")) / f"{path.stem}.txt"
    rows = np.array(label.read_text().split(), float).reshape(-1, 5)[:, 1:] * [w, h, w, h]
    return image, np.hstack([rows[:, :2] - rows[:, 2:] / 2, rows[:, :2] + rows[:, 2:] / 2])


def blend(image: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    """Paste in place with soft elliptic edges, shifted halfway to the local brightness."""
    h, w = patch.shape[:2]
    target = image[y : y + h, x : x + w].astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - (w - 1) / 2) / (w / 2), (yy - (h - 1) / 2) / (h / 2))
    alpha = np.clip((1.1 - r) / 0.3, 0, 1)[..., None]
    edge = r > 0.8
    shift = 0.5 * (target[edge].mean(axis=0) - patch[edge].mean(axis=0)) if edge.any() else 0
    mixed = alpha * (patch + shift) + (1 - alpha) * target
    image[y : y + h, x : x + w] = np.clip(mixed, 0, 255).astype(np.uint8)


def place(image, patch, boxes, rng: random.Random):
    """Paste patch where it covers no drone -> its xyxy box, or None if there is no room."""
    h, w = image.shape[:2]
    ph, pw = patch.shape[:2]
    for _ in range(20):
        if ph >= h or pw >= w:
            return None
        x, y = rng.randrange(w - pw), rng.randrange(h - ph)
        box = np.array([[x, y, x + pw, y + ph]], float)
        if not len(boxes) or iou_matrix(box, boxes).max() == 0:
            blend(image, patch, x, y)
            return box
    return None


def cut(image, box, scale: float) -> np.ndarray | None:
    x1, y1, x2, y2 = np.round(box).astype(int)
    patch = image[y1:y2, x1:x2]
    size = (round((x2 - x1) * scale), round((y2 - y1) * scale))
    if min(size) < 4 or patch.size == 0:
        return None
    return cv2.resize(patch, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def pasted(drones: list[Path], grounds: list[Path], rng: random.Random):
    """A small drone on another frame, plus a decoy.

    The decoy is a piece of background pasted the same way and not labelled. Without it the
    model could learn to find the paste instead of the drone.
    """
    source, boxes = read_frame(rng.choice(drones))
    image, kept = read_frame(rng.choice(grounds))
    box = boxes[rng.randrange(len(boxes))]
    side = float(np.sqrt(np.prod(box[2:] - box[:2])))
    size = np.exp(rng.uniform(np.log(10), np.log(64))) * max(image.shape[:2]) / INPUT
    scale = min(1.0, size / side)  # never enlarge: that only shows blur
    patch = cut(source, box, scale)
    if patch is None:
        return None
    new = place(image, patch, kept, rng)
    if new is None:
        return None
    kept = np.vstack([kept, new])
    w, h = box[2:] - box[:2]
    for _ in range(20):
        x, y = rng.uniform(0, source.shape[1] - w), rng.uniform(0, source.shape[0] - h)
        other = np.array([[x, y, x + w, y + h]])
        if iou_matrix(other, boxes).max() == 0:
            decoy = cut(source, other[0], scale)
            if decoy is not None:
                place(image, decoy, kept, rng)
            break
    return image, kept


def tile(path: Path, rng: random.Random):
    """A square part of a frame around one drone, so that it enters the model enlarged."""
    image, boxes = read_frame(path)
    h, w = image.shape[:2]
    side = min(h, w, round(max(h, w) * rng.uniform(0.3, 0.6)))
    x1, y1, x2, y2 = boxes[rng.randrange(len(boxes))]
    if max(x2 - x1, y2 - y1) > 0.5 * side:
        return None  # already large
    x = rng.uniform(max(0, x2 - side), min(w - side, x1))
    y = rng.uniform(max(0, y2 - side), min(h - side, y1))
    x, y = int(np.clip(x, 0, w - side)), int(np.clip(y, 0, h - side))
    return image[y : y + side, x : x + side].copy(), boxes_in_tile(boxes, x, y, side, 0.4)


def generate(make, n: int, out: Path, kind: str) -> list[Path]:
    """Call make() until it has produced n pictures, write them below out."""
    images, labels = out / "images" / kind, out / "labels" / kind
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    paths = []
    for _ in range(5 * n):
        if len(paths) == n:
            break
        if (made := make()) is None:
            continue
        image, boxes = made
        h, w = image.shape[:2]
        path = images / f"{len(paths):06d}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (labels / f"{path.stem}.txt").write_text(yolo_label(boxes, w, h))
        paths.append(path.resolve())
    os.sync()
    return paths


def extend(cfg: dict, videos: list[Video], opts: dict, root: Path, out: Path, weights=None):
    """Training frames of one fold with the given options -> list of paths.

    opts: balance N  every video gives N frames
          hard {..}  frames where an earlier model raised false alarms
          tiles N    N enlarged parts of frames around drones
          paste N    N frames with a small pasted drone
    """
    hard = hard_frames(cfg, videos, opts["hard"], weights, out) if opts.get("hard") else {}
    per_video, positive = {}, {}
    for v in videos:
        frames = training_frames(v, cfg["cv"]["stride_pos"], cfg["cv"]["stride_neg"])
        paths = write_frames(v, frames, root)
        positive[v.name] = [p for i, p in zip(frames, paths) if len(v.gt(i))]
        if opts.get("balance"):
            paths = even(paths, opts["balance"])
        per_video[v.name] = paths + write_frames(v, hard.get(v.name, []), root)
    paths = [p for group in per_video.values() for p in group]
    # a video first, then its frame: a long video must not supply most of the pictures
    rng = random.Random(cfg["seed"])
    names = [n for n in positive if positive[n]]

    def drone_frame() -> Path:
        return rng.choice(positive[rng.choice(names)])

    extra = []
    if n := opts.get("tiles"):
        extra += generate(lambda: tile(drone_frame(), rng), n, out, "tiles")
    if n := opts.get("paste"):
        grounds = list(per_video)
        extra += generate(
            lambda: pasted([drone_frame()], per_video[rng.choice(grounds)], rng), n, out, "paste"
        )
    return paths + extra
