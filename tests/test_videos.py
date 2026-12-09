import numpy as np
import pytest

from zfpv.config import load_config
from zfpv.data.folds import make_folds, training_frames, yolo_label
from zfpv.data.videos import Video, parse_coco
from zfpv.eval.alarms import alarm_rates
from zfpv.eval.run import macro
from zfpv.train import gpu

BOX = np.array([[10.0, 10, 20, 20]])
EMPTY = np.zeros((0, 4))


def video(name, n=100, boxes=None, split="train", night=False, ignore=()):
    return Video(name, None, n, boxes or {}, split, night, list(ignore))


def test_parse_coco_uses_frame_number_and_clips():
    n, boxes = parse_coco(
        {
            "images": [{"id": 5, "file_name": "frame_000007.png", "width": 100, "height": 50}],
            "annotations": [{"image_id": 5, "bbox": [-10, 40, 30, 30]}],
        }
    )
    assert n == 1
    assert boxes[7].tolist() == [[0, 40, 20, 50]]


def test_ignored_frames_reach_neither_training_nor_scoring():
    v = video("v", n=6, boxes={i: BOX for i in range(6)}, ignore=[[2, 4]])
    assert v.frames() == [0, 1, 5]
    assert training_frames(v, 1, 1) == [0, 1, 5]


def test_training_frames_sample_positives_and_negatives_separately():
    v = video("v", n=20, boxes={i: BOX for i in range(10)})
    assert training_frames(v, 5, 10) == [0, 5, 10]


def test_folds_cover_every_video_once_and_keep_groups_together():
    videos = [video(f"a{i}", n=10 + i) for i in range(9)] + [video("n", night=True)]
    folds = make_folds(videos, 3, [["a0", "a8"]])
    flat = [x for f in folds for x in f]
    assert sorted(flat) == sorted(v.name for v in videos)
    assert any({"a0", "a8"} <= set(f) for f in folds)


def test_yolo_label():
    line = yolo_label(np.array([[0, 0, 50, 25]]), 100, 50)
    assert line == "0 0.250000 0.250000 0.500000 0.500000"


def test_alarm_rates():
    hit, weak = np.array([[10.0, 10, 20, 20, 0.9]]), np.array([[10.0, 10, 20, 20, 0.1]])
    rates = alarm_rates([hit, weak, hit, np.zeros((0, 5))], [BOX, BOX, EMPTY, EMPTY], 0.25)
    assert rates == {"recall": 0.5, "false_alarms": 0.5}


def test_macro_skips_undefined_values():
    row = {"AP@0.5": 1.0, "AP@0.25": 1.0, "recall": 1.0}
    out = macro({"a": row | {"false_alarms": None}, "b": row | {"false_alarms": 0.5}}, ["a", "b"])
    assert out["false_alarms"] == 0.5


def test_training_refuses_a_busy_gpu(monkeypatch):
    monkeypatch.setattr(gpu, "free_gb", lambda device: 2.0)
    with pytest.raises(SystemExit):
        gpu.require_free("0", 14)


def test_config_loads():
    assert load_config()["cv"]["k"] == 4
