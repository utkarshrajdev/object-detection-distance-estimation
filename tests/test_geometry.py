import numpy as np
import pytest

from robonav.camera import CameraIntrinsics, CameraMount
from robonav.distance import depth_from_ground_contact
from robonav.geometry.bev import BEVConfig, ground_to_image_homography, image_to_ground, warp_to_bev
from robonav.geometry.stereo import depth_from_disparity, depth_sigma

K = CameraIntrinsics(800.0, 800.0, 640.0, 360.0, 1280, 720)


@pytest.mark.parametrize("pitch", [0.0, 5.0, 12.0])
def test_ground_homography_roundtrip(pitch):
    mount = CameraMount(1.3, pitch)
    ground = np.array([[0.0, 5.0], [-2.0, 8.0], [3.0, 15.0], [1.0, 30.0]])
    H = ground_to_image_homography(K, mount)
    pix = (H @ np.c_[ground, np.ones(len(ground))].T).T
    pix = pix[:, :2] / pix[:, 2:]
    np.testing.assert_allclose(image_to_ground(pix, K, mount), ground, atol=1e-9)


@pytest.mark.parametrize("pitch", [0.0, 8.0])
def test_bev_agrees_with_ground_cue(pitch):
    mount = CameraMount(1.0, pitch)
    v = 500.0
    Z_cue = depth_from_ground_contact(v, K, mount)
    X, Z = image_to_ground(np.array([[K.cx, v]]), K, mount)[0]
    assert X == pytest.approx(0.0, abs=1e-9)
    assert Z == pytest.approx(Z_cue)


def test_warp_shape():
    img = np.zeros((720, 1280, 3), np.uint8)
    cfg = BEVConfig((-5, 5), (2, 22), 10)
    assert warp_to_bev(img, K, CameraMount(1.2, 3.0), cfg).shape == (200, 100, 3)


def test_stereo_depth():
    assert depth_from_disparity(40.0, 800.0, 0.12) == pytest.approx(2.4)
    assert np.isinf(depth_from_disparity(0.0, 800.0, 0.12))
    # error grows quadratically with range
    assert depth_sigma(10.0, 800, 0.12) / depth_sigma(5.0, 800, 0.12) == pytest.approx(4.0)
