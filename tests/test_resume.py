import json

import numpy as np
import pytest

from zfpv.data.folds import write_frames
from zfpv.data.videos import Video
from zfpv.train.fit import check_same_run
from zfpv.utils import save_atomic, save_json


def test_failed_write_keeps_the_old_file(tmp_path):
    file = tmp_path / "a.json"
    save_json(file, {"x": 1})

    def power_cut(tmp):
        tmp.write_text('{"x"')
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        save_atomic(file, power_cut)
    assert json.loads(file.read_text()) == {"x": 1}


class FakeVideo(Video):
    def read(self, frames):
        for i in frames:
            yield i, np.zeros((100, 100, 3), np.uint8)


def test_frames_half_written_before_a_power_cut_are_written_again(tmp_path):
    video = FakeVideo("v", None, 2, {0: np.array([[10.0, 10, 20, 20]])}, "train")
    label = tmp_path / "labels" / "v" / "000000.txt"
    label.parent.mkdir(parents=True)
    label.write_text("")  # looks like "no drone"
    write_frames(video, [0], tmp_path)
    assert label.read_text().startswith("0 0.15")
    label.write_text("kept")  # finished frames are not touched again
    write_frames(video, [0, 1], tmp_path)
    assert label.read_text() == "kept"


def test_changed_settings_do_not_continue_an_old_run(tmp_path):
    cfg = {"train": {"project": tmp_path, "epochs": 30, "device": "0"}, "seed": 42}
    cfg |= {"torch_train": {}, "cv": {}, "infer": {}, "crop_black_bars": True}
    check_same_run(cfg, "a", {"arch": "yolo"}, [])
    cfg["train"]["device"] = "cpu"  # does not change the result
    check_same_run(cfg, "a", {"arch": "yolo"}, [])
    cfg["train"]["epochs"] = 10
    with pytest.raises(SystemExit):
        check_same_run(cfg, "a", {"arch": "yolo"}, [])
