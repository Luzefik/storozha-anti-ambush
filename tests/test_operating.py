import numpy as np
import pytest

from zfpv.data.videos import Video, occluded_frames
from zfpv.eval import operating as op

GT = np.array([[10.0, 10, 30, 30]])
ON = np.array([[10.0, 10, 30, 30, 0.6]])
OFF = np.array([[80.0, 80, 90, 90, 0.9]])
EMPTY = np.zeros((0, 4))


def clip(frames, seconds=60.0):
    return {"v": {"seconds": seconds, "frames": frames}}


def f(hit=0.0, false=0.0, size=None):
    return {"hit": hit, "false": false, "size": size, "occluded": False}


def test_frame_record_separates_hit_from_false_alarm():
    r = op.frame_record(np.vstack([ON, OFF]), GT, 0.25, 2.0)
    assert r == {"hit": 0.6, "false": 0.9, "size": 40.0}
    assert op.frame_record(OFF, EMPTY, 0.25, 1.0) == {"hit": 0.0, "false": 0.9, "size": None}
    assert op.frame_record(np.zeros((0, 5)), GT, 0.25, 1.0)["hit"] == 0.0


def test_one_long_false_alarm_counts_once():
    rec = clip([f(false=x) for x in (0.9, 0.9, 0.9, 0.1, 0.9)])
    assert op.false_alarms_per_minute(rec, 0.5) == 2


def test_threshold_respects_the_budget():
    rec = clip([f(false=x) for i in range(50) for x in (i / 100 + 0.1, 0.0)])
    t = op.threshold_at(rec, 2)
    assert op.false_alarms_per_minute(rec, t) == 2


def test_missed_drone_never_counts_as_found():
    rec = clip([f(size=9.0), f()])
    assert op.recall_at(rec, op.threshold_at(rec, 2)) == {"v": 0.0}


def test_track_recall_needs_three_of_five():
    found = [f(hit=h, size=9.0) for h in (0.9, 0, 0.9, 0, 0.9)]
    lost = [f(hit=h, size=9.0) for h in (0.9, 0, 0, 0, 0.9)]
    assert op.track_recall(clip([*found, f(), *lost]), 0.5) == {"v": 0.5}


def test_recall_by_group():
    rec = clip([f(hit=0.9, size=9.0), f(size=99.0), f()])
    out = op.recall_by(rec, 0.5, lambda _, r: "small" if r["size"] < 50 else "big")
    assert out["small"] == {"recall": 1.0, "frames": 1}
    assert out["big"]["recall"] == 0.0


def test_bootstrap_of_constant_has_no_width():
    assert op.bootstrap_ci([0.5] * 8) == pytest.approx((0.5, 0.5))


def test_crop_shifts_boxes():
    v = Video("v", None, 1, {0: np.array([[50.0, 5, 70, 25]])}, "train", crop=(40, 100))
    assert v.gt(0).tolist() == [[10, 5, 30, 25]]


def test_occluded_frames():
    coco = {
        "images": [{"id": i, "file_name": f"frame_{i:06d}.png"} for i in range(2)],
        "annotations": [
            {"image_id": 0, "attributes": {"occluded": True}},
            {"image_id": 1, "attributes": {"occluded": True}},
            {"image_id": 1, "attributes": {"occluded": False}},
        ],
    }
    assert occluded_frames(coco) == {0}
