"""Compare models at an equal number of false alarms per minute.

Confidence 0.25 means something different for every architecture, so recall at a fixed
confidence is not comparable between a YOLO and a transformer.

records: {video: {"seconds": float, "frames": [frame record, ...]}}
"""

from __future__ import annotations

import numpy as np

from zfpv.eval.metrics import iou_matrix


def frame_record(pred, gt, iou_threshold: float, scale: float) -> dict:
    """What later comparisons need from one frame.

    hit: best score of a box on a drone, false: best score of a box on no drone,
    size: side of the largest drone in model-input pixels (None = empty frame).
    """
    record = {"hit": 0.0, "false": 0.0, "size": None}
    on_drone = np.zeros(len(pred), bool)
    if len(gt):
        wh = gt[:, 2:] - gt[:, :2]
        record["size"] = float(np.sqrt(wh.prod(axis=1)).max() * scale)
        if len(pred):
            on_drone = iou_matrix(pred[:, :4], gt).max(axis=1) >= iou_threshold
    if on_drone.any():
        record["hit"] = float(pred[on_drone, 4].max())
    if (~on_drone).any():
        record["false"] = float(pred[~on_drone, 4].max())
    return record


def false_alarms_per_minute(records: dict, threshold: float) -> float:
    """Consecutive frames with a false box are one alarm, as an operator would count it."""
    events, seconds = 0, 0.0
    for video in records.values():
        previous = False
        for r in video["frames"]:
            now = r["false"] >= threshold
            events += now and not previous
            previous = now
        seconds += video["seconds"]
    return 60 * events / seconds


def threshold_at(records: dict, per_minute: float) -> float:
    """Lowest threshold such that it and every higher one stay within the budget."""
    scores = sorted({r["false"] for v in records.values() for r in v["frames"]}, reverse=True)
    threshold = np.nextafter(scores[0], 2.0)
    for score in scores:
        # a drone nobody detected has hit 0, so the threshold must stay above 0
        if score <= 0 or false_alarms_per_minute(records, score) > per_minute:
            break
        threshold = score
    return float(threshold)


def recall_at(records: dict, threshold: float) -> dict[str, float]:
    """Per video: share of frames with a drone where it is found."""
    out = {}
    for name, video in records.items():
        hits = [r["hit"] >= threshold for r in video["frames"] if r["size"] is not None]
        if hits:
            out[name] = float(np.mean(hits))
    return out


def track_recall(records: dict, threshold: float, n: int = 3, m: int = 5) -> dict[str, float]:
    """Per video: share of drone appearances found in n of m consecutive scored frames.

    An appearance is an unbroken run of frames with a drone; shorter than n: needs all.
    """
    out = {}
    for name, video in records.items():
        runs, run = [], []
        for r in [*video["frames"], {"size": None}]:
            if r["size"] is not None:
                run.append(r["hit"] >= threshold)
            elif run:
                runs.append(run)
                run = []
        if runs:
            out[name] = float(np.mean([_confirmed(r, n, m) for r in runs]))
    return out


def _confirmed(run: list[bool], n: int, m: int) -> bool:
    need = min(n, len(run))
    return any(sum(run[i : i + m]) >= need for i in range(len(run)))


def recall_by(records: dict, threshold: float, group) -> dict[str, dict]:
    """Recall over pooled frames for every value of group(video name, frame record)."""
    hits: dict[str, list[bool]] = {}
    for name, video in records.items():
        for r in video["frames"]:
            if r["size"] is not None:
                hits.setdefault(group(name, r), []).append(r["hit"] >= threshold)
    return {k: {"recall": float(np.mean(h)), "frames": len(h)} for k, h in hits.items()}


def bootstrap_ci(values: list[float], seed: int = 42, n: int = 10000) -> tuple[float, float]:
    """95% interval of the mean, resampling videos (the independent unit, not frames)."""
    values = np.asarray(values)
    picks = np.random.default_rng(seed).integers(0, len(values), (n, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)
