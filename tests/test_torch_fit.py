import random

import numpy as np
import pytest

pytest.importorskip("torch")  # CI installs no training dependencies

from zfpv.train.torch_fit import letterbox, random_view  # noqa: E402


def blob(w=200, h=100, box=(120, 40, 140, 60)):
    image = np.zeros((h, w, 3), np.uint8)
    x1, y1, x2, y2 = box
    image[y1:y2, x1:x2] = 255
    return image, np.array([box], float)


def test_letterbox_maps_boxes_back():
    image, boxes = blob()
    out, r, x, y = letterbox(image, 320)
    assert out.shape == (320, 320, 3)
    x1, y1, x2, y2 = (boxes[0] * r + [x, y, x, y]).astype(int)
    assert out[(y1 + y2) // 2, (x1 + x2) // 2].tolist() == [255, 255, 255]
    assert np.allclose((np.array([x1, y1, x2, y2]) - [x, y, x, y]) / r, boxes[0], atol=1)


@pytest.mark.parametrize("seed", range(40))
def test_random_view_keeps_box_on_the_object(seed):
    image, boxes = random_view(*blob(), random.Random(seed))
    for x1, y1, x2, y2 in boxes:
        assert image[int((y1 + y2) / 2), int((x1 + x2) / 2)].min() > 200


def test_random_view_without_boxes():
    _, boxes = random_view(blob()[0], np.zeros((0, 4)), random.Random(0))
    assert boxes.shape == (0, 4)
