"""What an operator feels: was the drone found, and how often does the alarm cry wolf?"""

from __future__ import annotations

import numpy as np

from zfpv.eval.metrics import match_frame


def alarm_rates(preds, gts, conf: float, iou_threshold: float = 0.25) -> dict[str, float]:
    """Frame-level rates at a fixed confidence.

    recall: share of frames with a drone where one is hit (loose IoU, some boxes are loose).
    false_alarms: share of frames without a drone that still raise an alarm.
    """
    hits, false_alarms = [], []
    for pred, gt in zip(preds, gts, strict=True):
        pred = pred[pred[:, 4] >= conf]
        if len(gt):
            hits.append(bool(match_frame(pred, gt, iou_threshold)[1].any()))
        else:
            false_alarms.append(len(pred) > 0)
    return {
        "recall": float(np.mean(hits)) if hits else float("nan"),
        "false_alarms": float(np.mean(false_alarms)) if false_alarms else float("nan"),
    }
