import math

import pytest

from robonav.camera import CameraIntrinsics, load_camera
from tests.conftest import ROOT


def test_from_fov_roundtrip():
    K = CameraIntrinsics.from_fov(1280, 720, 70.0)
    assert K.fx == pytest.approx(640 / math.tan(math.radians(35)))
    assert K.hfov_deg == pytest.approx(70.0)


def test_scaling_keeps_fov():
    K = CameraIntrinsics(900, 900, 640, 360, 1280, 720)
    S = K.scaled_to(640, 360)
    assert (S.fx, S.cx, S.cy) == (450, 320, 180)
    assert S.hfov_deg == pytest.approx(K.hfov_deg)


def test_load_default_config():
    K, mount, noise = load_camera(ROOT / "configs/camera.yaml")
    assert K.width == 1280 and K.fx > 0 and mount.height_m > 0 and noise.box_px > 0


def test_pitch_from_horizon():
    from robonav.camera import CameraMount, pitch_from_horizon
    from robonav.distance import depth_from_ground_contact

    K = CameraIntrinsics(800, 800, 640, 360, 1280, 720)
    assert pitch_from_horizon(360, K) == pytest.approx(0.0)
    p = pitch_from_horizon(300, K)          # horizon above centre -> tilted down
    assert p > 0
    # the horizon row is exactly where the ground cue stops returning a distance
    assert depth_from_ground_contact(300 + 1e-6, K, CameraMount(1.0, p)) is None
