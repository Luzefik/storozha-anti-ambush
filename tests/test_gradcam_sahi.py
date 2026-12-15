import numpy as np
import pytest

from zfpv.eval.gradcam import focus, overlay
from zfpv.eval.sahi import TiledDetector


class BrightSpot:
    """Finds white pixels, but only in images small enough not to lose them to resizing."""

    name = "spot"

    def predict(self, frames):
        out = []
        for f in frames:
            ys, xs = np.nonzero(f[..., 0] > 200)
            found = len(xs) and max(f.shape) <= 640
            box = [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.9]] if found else []
            out.append(np.array(box, float).reshape(-1, 5))
        return out


def test_sahi_finds_a_small_object_once_and_in_frame_pixels():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[460:470, 560:572] = 255  # seen by several overlapping tiles
    assert len(BrightSpot().predict([frame])[0]) == 0
    det = TiledDetector(BrightSpot(), 640, 0.2)
    assert det.name == "spot+sahi"
    assert det.predict([frame])[0].tolist() == [[560, 460, 572, 470, 0.9]]


def test_sahi_on_an_empty_frame():
    det = TiledDetector(BrightSpot(), 640, 0.2)
    assert det.predict([np.zeros((720, 1280, 3), np.uint8)])[0].shape == (0, 5)


BOX = np.array([[40.0, 40, 60, 60]])


def test_focus_tells_drone_from_background():
    cam = np.zeros((100, 100))
    cam[50, 50] = 1
    good = focus(cam, BOX)
    assert good["peak_on_drone"] and good["energy_on_drone"] == 1
    assert good["area_share"] == pytest.approx(0.16)
    bad = focus(np.roll(cam, 45, axis=0), BOX)
    assert not bad["peak_on_drone"] and bad["energy_on_drone"] == 0


def test_focus_of_an_empty_map_is_not_a_hit():
    assert not focus(np.zeros((100, 100)), np.array([[0.0, 0, 20, 20]]))["peak_on_drone"]


def test_overlay_is_two_frames_wide():
    frame = np.zeros((100, 100, 3), np.uint8)
    pred = np.array([[1.0, 1, 20, 20, 0.5]])
    assert overlay(frame, np.zeros((100, 100)), BOX, pred).shape == (100, 200, 3)
