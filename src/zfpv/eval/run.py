"""Run a detector over videos and score it with the shared evaluator."""

from __future__ import annotations

import numpy as np

from zfpv.data.videos import Video
from zfpv.eval.alarms import alarm_rates
from zfpv.eval.detector import Detector
from zfpv.eval.metrics import evaluate

METRICS = ("AP@0.5", "AP@0.25", "recall", "false_alarms")


def score_videos(detector: Detector, videos: list[Video], cfg: dict) -> dict[str, dict]:
    """-> {video: {n_frames, n_gt, AP@0.5, AP@0.25, recall, false_alarms}}."""
    infer = cfg["infer"]
    preds, gts = {}, {}
    for v in videos:
        preds[v.name], gts[v.name] = [], []
        for i, image in v.read(v.frames(infer["stride"])):
            preds[v.name] += detector.predict([image])
            gts[v.name].append(v.gt(i))
    max_det = cfg["eval"]["max_detections"]
    scores = evaluate(preds, gts, [0.5, 0.25], max_detections=max_det)["per_video"]
    out = {}
    for name, s in scores.items():
        row = {k: s[k] for k in ("n_frames", "n_gt", "AP@0.5", "AP@0.25")}
        rates = alarm_rates(preds[name], gts[name], infer["conf_alarm"])
        out[name] = {k: _none_if_nan(x) for k, x in (row | rates).items()}
    return out


def macro(per_video: dict[str, dict], names: list[str]) -> dict[str, float | None]:
    """Mean over videos: a long video must not outweigh a short one."""
    out = {}
    for metric in METRICS:
        values = [per_video[n][metric] for n in names if per_video[n][metric] is not None]
        out[metric] = float(np.mean(values)) if values else None
    return out


def _none_if_nan(x):
    """NaN is not valid JSON."""
    return None if isinstance(x, float) and np.isnan(x) else x
