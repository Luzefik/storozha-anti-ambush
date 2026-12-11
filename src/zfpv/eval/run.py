"""Run a detector over videos and score it with the shared evaluator."""

from __future__ import annotations

import time

import numpy as np

from zfpv.data.videos import Video
from zfpv.eval.alarms import alarm_rates
from zfpv.eval.detector import Detector
from zfpv.eval.metrics import evaluate, match_frame
from zfpv.eval.operating import frame_record

IOUS = [round(0.5 + 0.05 * i, 2) for i in range(10)]  # COCO mAP@0.5:0.95
METRICS = ("AP@0.5", "AP@0.5:0.95", "AP@0.25", "precision", "recall", "f1", "false_alarms")


def score_videos(
    detector: Detector, videos: list[Video], cfg: dict, tracker=None, keep: dict | None = None
) -> tuple[dict[str, dict], dict]:
    """-> ({video: metrics}, {video: {seconds, frames}}); records feed scripts/compare.py.

    keep: filled with {video: {frame: boxes}}, so that results can be reworked without a GPU.
    """
    infer = cfg["infer"]
    preds, gts, records = {}, {}, {}
    seconds, n_run = 0.0, 0
    # a tracker needs neighbouring frames, scoring still uses every `stride`-th one
    step = infer["track_stride"] if tracker else infer["stride"]
    if infer["stride"] % step:
        raise ValueError("infer.stride must be a multiple of infer.track_stride")
    for v in videos:
        preds[v.name], gts[v.name], frames = [], [], []
        if tracker:
            tracker.reset()
        for i, image in v.read(v.frames(step)):
            image = np.ascontiguousarray(image)
            start = time.perf_counter()
            pred = detector.predict([image])[0]
            if tracker:
                pred = tracker.update(pred, image)
            seconds += time.perf_counter() - start
            n_run += 1
            if i % infer["stride"]:
                continue
            gt = v.gt(i)
            preds[v.name].append(pred)
            gts[v.name].append(gt)
            record = frame_record(pred, gt, 0.25, infer["imgsz"] / max(image.shape[:2]))
            if keep is not None:
                top = pred[np.argsort(-pred[:, 4])][:20]
                keep.setdefault(v.name, {})[i] = np.round(top, 4).tolist()
            frames.append(record | {"frame": i, "occluded": i in v.occluded})
        duration = len(frames) * infer["stride"] / v.fps()
        records[v.name] = {"seconds": duration, "frames": frames}
    max_det = cfg["eval"]["max_detections"]
    scores = evaluate(preds, gts, [0.25, *IOUS], max_detections=max_det)["per_video"]
    out = {}
    for name, s in scores.items():
        row = {k: s[k] for k in ("n_frames", "n_gt", "AP@0.5", "AP@0.25")}
        row["AP@0.5:0.95"] = float(np.mean([s[f"AP@{t:g}"] for t in IOUS]))
        rates = alarm_rates(preds[name], gts[name], infer["conf_alarm"])
        row |= precision_f1(preds[name], gts[name], infer["conf_alarm"])
        row["ms_per_frame"] = 1000 * seconds / max(1, n_run)
        out[name] = {k: _none_if_nan(x) for k, x in (row | rates).items()}
    return out, records


def macro(per_video: dict[str, dict], names: list[str]) -> dict[str, float | None]:
    """Mean over videos: a long video must not outweigh a short one."""
    out = {}
    for metric in METRICS:
        values = [per_video[n][metric] for n in names if per_video[n][metric] is not None]
        out[metric] = float(np.mean(values)) if values else None
    return out


def precision_f1(preds, gts, conf: float) -> dict[str, float]:
    """Box-level precision and F1 at a fixed confidence (IoU 0.25)."""
    tp = fp = n_gt = 0
    for pred, gt in zip(preds, gts, strict=True):
        is_tp = match_frame(pred[pred[:, 4] >= conf], gt, 0.25)[1]
        tp, fp, n_gt = tp + is_tp.sum(), fp + (~is_tp).sum(), n_gt + len(gt)
    nan = float("nan")
    precision = float(tp / (tp + fp)) if tp + fp else nan
    return {"precision": precision, "f1": float(2 * tp / (tp + fp + n_gt)) if n_gt else nan}


def _none_if_nan(x):
    """NaN is not valid JSON."""
    return None if isinstance(x, float) and np.isnan(x) else x
