import random

import cv2
import numpy as np

from zfpv.data.extra import blend, even, false_score, generate, pasted, pick_hard, read_frame, tile
from zfpv.eval.ensemble import fuse


def frame(tmp_path, name, box=None):
    for kind in ("images", "labels"):
        (tmp_path / kind / "v").mkdir(parents=True, exist_ok=True)
    image = np.full((360, 640, 3), 90, np.uint8)
    label = ""
    if box:
        x1, y1, x2, y2 = box
        image[y1:y2, x1:x2] = 250
        cx, cy, w, h = (x1 + x2) / 1280, (y1 + y2) / 720, (x2 - x1) / 640, (y2 - y1) / 360
        label = f"0 {cx} {cy} {w} {h}"
    path = tmp_path / "images" / "v" / f"{name}.jpg"
    cv2.imwrite(str(path), image)
    (tmp_path / "labels" / "v" / f"{name}.txt").write_text(label)
    return path


def test_even_gives_exactly_n():
    assert even(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert even([1, 2], 4) == [1, 1, 2, 2]
    assert even([], 4) == []


def test_false_score_ignores_boxes_on_a_drone():
    pred = np.array([[0, 0, 10, 10, 0.9], [50, 50, 60, 60, 0.4]])
    assert false_score(pred, np.array([[0.0, 0, 10, 10]])) == 0.4
    assert false_score(pred, np.zeros((0, 4))) == 0.9
    assert false_score(np.zeros((0, 5)), np.zeros((0, 4))) == 0.0


def test_pick_hard_takes_the_worst_frames():
    assert pick_hard({1: 0.2, 5: 0.9, 9: 0.01, 12: 0.5}, 2, 0.05) == [5, 12]


def test_pasted_drone_is_where_its_label_says(tmp_path):
    drone = frame(tmp_path, "d", (100, 100, 160, 150))
    ground = frame(tmp_path, "g")
    made = [pasted([drone], [ground], random.Random(s)) for s in range(20)]
    made = [m for m in made if m]
    assert len(made) > 10
    for image, boxes in made:
        x1, y1, x2, y2 = boxes[-1].astype(int)
        inside = image[(y1 + y2) // 2, (x1 + x2) // 2].mean()
        assert len(boxes) == 1 and inside > 130  # ground is 90


def test_tile_keeps_the_drone(tmp_path):
    path = frame(tmp_path, "d", (600, 300, 630, 330))
    for seed in range(20):
        image, boxes = tile(path, random.Random(seed))
        assert len(boxes) == 1
        x1, y1, x2, y2 = boxes[0].astype(int)
        assert image[(y1 + y2) // 2, (x1 + x2) // 2].mean() > 200


def test_generated_files_read_back(tmp_path):
    path = frame(tmp_path, "d", (300, 100, 330, 130))
    rng = random.Random(0)
    files = generate(lambda: tile(path, rng), 3, tmp_path / "out", "tiles")
    assert len(files) == 3
    assert len(read_frame(files[0])[1]) == 1


def test_blend_leaves_corners_alone():
    image = np.full((40, 40, 3), 90, np.uint8)
    blend(image, np.full((20, 20, 3), 250, np.float32), 10, 10)
    assert image[10, 10].tolist() == [90, 90, 90] and image[20, 20].mean() > 130


def test_fuse_rewards_agreement():
    a = np.array([[0, 0, 10, 10, 0.8], [50, 50, 60, 60, 0.8]])
    b = np.array([[1, 0, 11, 10, 0.6]])
    out = fuse([a, b])
    assert np.allclose(out[:, 4], [0.7, 0.4])
    assert fuse([np.zeros((0, 5)), np.zeros((0, 5))]).shape == (0, 5)
