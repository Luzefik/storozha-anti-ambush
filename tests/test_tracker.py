import cv2
import numpy as np
import pytest

from zfpv.eval.tracker import TrackSmoother


def det(x, score, y=100.0, side=10.0):
    return np.array([[x, y, x + side, y + side, score]])


GRAY = np.full((240, 320, 3), 127, np.uint8)
NONE = np.zeros((0, 5))


def test_steady_box_recovers_its_score_and_a_flash_does_not():
    t = TrackSmoother(window=5)
    scores = [t.update(det(100, 0.8), GRAY)[0, 4] for _ in range(6)]
    assert scores[0] == pytest.approx(0.16)
    assert scores[-1] == pytest.approx(0.8)


def test_missed_frames_lower_the_score():
    t = TrackSmoother(window=4)
    for pred in (det(100, 0.8), NONE, det(100, 0.8)):
        out = t.update(pred, GRAY)
    assert out[0, 4] == pytest.approx(0.4)


def test_far_box_is_a_new_track():
    t = TrackSmoother(window=2)
    t.update(det(20, 0.8), GRAY)
    assert t.update(det(250, 0.8), GRAY)[0, 4] == pytest.approx(0.4)


def test_reset_forgets_the_previous_video():
    t = TrackSmoother(window=2)
    t.update(det(100, 0.8), GRAY)
    t.reset()
    assert t.update(det(100, 0.8), GRAY)[0, 4] == pytest.approx(0.4)


def test_boxes_are_never_moved_or_added():
    t = TrackSmoother()
    t.update(det(100, 0.9), GRAY)
    assert t.update(NONE, GRAY).shape == (0, 5)
    assert t.update(det(101, 0.9), GRAY)[0, :4].tolist() == det(101, 0.9)[0, :4].tolist()


def test_follows_the_drone_when_the_camera_pans():
    noise = np.random.default_rng(0).integers(0, 255, (240, 420, 3), np.uint8)
    # blobs of about 10 px, like real texture: optical flow cannot follow pixel noise
    scene = cv2.GaussianBlur(noise, (0, 0), 5)
    scene = cv2.normalize(scene, None, 0, 255, cv2.NORM_MINMAX)
    t = TrackSmoother(window=2)
    t.update(det(200, 0.8), scene[:, :320])
    # panned by 20 px, beyond the 16 px a box may jump on its own
    assert t.update(det(180, 0.8), scene[:, 20:340])[0, 4] == pytest.approx(0.8)
