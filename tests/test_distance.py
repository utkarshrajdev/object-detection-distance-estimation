"""Distance estimation checked against boxes rendered from a known 3D scene."""

import math

import pytest

from robonav.camera import CameraIntrinsics, CameraMount, MeasurementNoise
from robonav.classes import ClassRegistry
from robonav.distance import GeometricDistanceEstimator, depth_from_ground_contact, depth_from_size
from tests.conftest import ROOT

K = CameraIntrinsics(800.0, 800.0, 640.0, 360.0, 1280, 720)
REG = ClassRegistry.from_yaml(ROOT / "configs/objects.yaml")


def project_box(X, Z, height, width, mount: CameraMount, ground_y=None):
    """Box of an upright object standing on the floor at (X, Z), level camera."""
    assert mount.pitch_deg == 0
    y_bottom = mount.height_m if ground_y is None else ground_y      # camera y points down
    y_top = y_bottom - height
    u1 = K.cx + K.fx * (X - width / 2) / Z
    u2 = K.cx + K.fx * (X + width / 2) / Z
    v1 = K.cy + K.fy * y_top / Z
    v2 = K.cy + K.fy * y_bottom / Z
    return (u1, v1, u2, v2)


def test_similar_triangles():
    assert depth_from_size(800, 0.7, 112) == pytest.approx(5.0)


def test_ground_contact_level_and_pitched():
    mount = CameraMount(1.0, 0.0)
    assert depth_from_ground_contact(K.cy + 800 * 1.0 / 4.0, K, mount) == pytest.approx(4.0)
    assert depth_from_ground_contact(K.cy - 10, K, mount) is None   # above horizon
    pitched = CameraMount(1.0, 10.0)
    # optical axis hits the floor at h / tan(pitch)
    assert depth_from_ground_contact(K.cy, K, pitched) == pytest.approx(1.0 / math.tan(math.radians(10)))


@pytest.mark.parametrize("Z", [2.0, 5.0, 10.0, 20.0])
@pytest.mark.parametrize("X", [-1.0, 0.0, 1.2])  # keeps boxes inside the frame
def test_cone_exact(Z, X):
    mount = CameraMount(0.5, 0.0)
    est = GeometricDistanceEstimator(K, mount, MeasurementNoise())
    cone = REG.resolve("traffic cone")
    box = project_box(X, Z, cone.height_m, cone.width_m, mount)
    d = est.estimate(box, cone, (1280, 720))
    assert set(d.cues) == {"height", "width", "ground"}
    assert d.depth_m == pytest.approx(Z, rel=1e-6)
    assert d.lateral_m == pytest.approx(X, rel=1e-6, abs=1e-6)
    assert d.distance_m == pytest.approx(math.hypot(X, Z), rel=1e-6)


def test_stop_sign_uses_size_only():
    mount = CameraMount(1.2, 0.0)
    est = GeometricDistanceEstimator(K, mount)
    sign = REG.resolve("stop sign")
    # sign plate 2.0..2.75 m above ground (camera y of its bottom edge = 1.2 - 2.0)
    box = project_box(1.0, 12.0, sign.height_m, sign.width_m, mount, ground_y=1.2 - 2.0)
    d = est.estimate(box, sign, (1280, 720))
    assert "ground" not in d.cues
    assert d.depth_m == pytest.approx(12.0, rel=1e-6)


def test_noisy_box_fusion_beats_worst_cue():
    mount = CameraMount(0.5, 0.0)
    est = GeometricDistanceEstimator(K, mount)
    cone = REG.resolve("cone")
    x1, y1, x2, y2 = project_box(0.0, 6.0, cone.height_m, cone.width_m, mount)
    noisy = (x1 - 3, y1 + 4, x2 + 1, y2 + 2)  # imperfect detector box
    d = est.estimate(noisy, cone, (1280, 720))
    errs = [abs(c.depth_m - 6.0) for c in d.cues.values()]
    assert abs(d.depth_m - 6.0) <= max(errs)
    assert d.sigma_m < min(c.sigma_m for c in d.cues.values())


def test_truncated_box_handling():
    est = GeometricDistanceEstimator(K, CameraMount(0.5, 0.0))
    cone = REG.resolve("cone")
    # cut by the left border only: width cue dropped, height + ground still valid
    d = est.estimate((0, 300, 40, 420), cone, (1280, 720))
    assert set(d.cues) == {"height", "ground"} and not d.truncated
    # cut by left and bottom borders: no reliable cue -> size-based upper bound, flagged
    d2 = est.estimate((0, 300, 40, 719), cone, (1280, 720))
    assert d2.truncated and set(d2.cues) == {"height*"}


def test_intrinsics_rescaled_for_smaller_frames():
    mount = CameraMount(0.5, 0.0)
    est = GeometricDistanceEstimator(K, mount)
    cone = REG.resolve("cone")
    box = project_box(0.0, 8.0, cone.height_m, cone.width_m, mount)
    half = tuple(v / 2 for v in box)
    assert est.estimate(half, cone, (640, 360)).depth_m == pytest.approx(8.0, rel=1e-6)


def test_registry_aliases():
    assert REG.resolve("Stop_Sign").key == "stop_sign"
    assert REG.resolve("movable_object.trafficcone").key == "cone"
    assert REG.resolve("car") is None
    assert REG.keys == ["cone", "barrier", "stop_sign"]
