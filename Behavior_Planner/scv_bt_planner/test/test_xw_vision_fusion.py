"""xw_vision_fusion 핵심 함수(ROS 없음) 시험: python3 -m pytest test/test_xw_vision_fusion.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from xw_vision_fusion import (cloud_xyz, ground_ray, locate_in_box, nearest_cluster, parse_class_map,  # noqa: E402
                              flip_correction, project, size_max_depth)

K = np.array([[450.0, 0, 448.0], [0, 450.0, 252.0], [0, 0, 1.0]])   # 896x504, D455 컬러 근사
CAM_H = 0.585                                                       # 카메라 높이(base_link z)


def scene(person_z=6.0, wall_z=12.0):
    """광학 프레임(x 오른쪽, y 아래, z 앞): 사람 기둥(폭 0.4, 지면 위 0~1.5 m) + 뒤 벽 + 지면."""
    pts = []
    for dx in np.linspace(-0.2, 0.2, 5):
        for dy in np.linspace(CAM_H - 1.5, CAM_H - 0.05, 12):
            pts.append([dx, dy, person_z])
    for dx in np.linspace(-3, 3, 40):
        for dy in np.linspace(-2, CAM_H, 20):
            pts.append([dx, dy, wall_z])
    for dz in np.linspace(1, 15, 60):
        for dx in np.linspace(-2, 2, 9):
            pts.append([dx, CAM_H, dz])
    return np.array(pts)


def person_box(z, h=1.7):
    u0, u1 = 448 + 450 * (-0.25) / z, 448 + 450 * 0.25 / z
    v0, v1 = 252 + 450 * (CAM_H - h) / z, 252 + 450 * CAM_H / z
    return (u0, v0, u1, v1)


def test_nearest_cluster():
    assert nearest_cluster(np.array([1.0, 5.0, 5.1, 5.2, 9.0]), 3, 0.6) == (1, 4)
    assert nearest_cluster(np.array([1.0, 2.0]), 3, 0.6) is None


def test_locate_person_not_wall_or_ground():
    pts = scene()
    u, v, f = project(pts, K)
    p = locate_in_box(person_box(6.0), u, v, f, pts)
    assert p is not None and abs(p[2] - 6.0) < 0.1 and abs(p[0]) < 0.25


def test_empty_box_region_returns_none():
    pts = scene()
    u, v, f = project(pts, K)
    assert locate_in_box((0, 0, 3, 3), u, v, f, pts) is None


def test_ground_ray_flat():
    # out(base_link: x 앞, y 왼쪽, z 위) ← 광학(x 오른쪽, y 아래, z 앞)
    R = np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]])
    t = np.array([0.405, 0.0, CAM_H])
    g = ground_ray(person_box(6.0), K, R, t, 0.0)
    assert g is not None and abs(g[0] - (0.405 + 6.0)) < 0.05 and abs(g[2]) < 1e-9
    assert ground_ray((400, 0, 500, 100), K, R, t, 0.0) is None   # 수평선 위 → 교점 없음


def test_class_map():
    assert parse_class_map("person:Pedestrian, bicycle:Cyclist") == {"person": "Pedestrian", "bicycle": "Cyclist"}


def test_cloud_xyz_mixed_field_types():
    """실차 VLP-32C 형식: x,y,z,intensity float32 + ring uint16 + time float32 (point_step 22)."""
    from types import SimpleNamespace as NS
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("ring", "<u2"), ("time", "<f4")])
    arr = np.zeros(4, dtype=dt)
    arr["x"], arr["y"], arr["z"], arr["ring"] = [1, 2, np.nan, 4], [5, 6, 7, 8], [9, 10, 11, 12], [1, 2, 3, 4]
    F = lambda n, o, t: NS(name=n, offset=o, datatype=t)   # noqa: E731
    fields = [F("x", 0, 7), F("y", 4, 7), F("z", 8, 7), F("intensity", 12, 7), F("ring", 16, 4), F("time", 18, 7)]
    msg = NS(fields=fields, width=4, height=1, point_step=dt.itemsize, row_step=4 * dt.itemsize,
             is_bigendian=False, data=arr.tobytes())
    xyz = cloud_xyz(msg)
    assert xyz.shape == (3, 3) and np.allclose(xyz[:, 0], [1, 2, 4]) and np.allclose(xyz[:, 2], [9, 10, 12])


def test_size_gate_drops_background_through_thin_box():
    """박스 안에 사람 점이 없고 뒤 지면·벽만 보이면(외부 파라미터 yaw 오차·가는 박스) 게이트 없이는 벽 거리, 게이트면 None."""
    pts = scene(person_z=6.0, wall_z=30.0)
    pts = pts[~((pts[:, 2] > 5.5) & (pts[:, 2] < 6.5) & (pts[:, 1] < CAM_H - 0.01))]   # 사람 점 제거
    u, v, f = project(pts, K)
    box = person_box(6.0)
    p0 = locate_in_box(box, u, v, f, pts)
    assert p0 is not None and p0[2] > 12   # 사람 뒤 지면·벽
    dmax = size_max_depth(box, K[1, 1], 504)
    assert dmax is not None and 6.0 < dmax < 12.0
    assert locate_in_box(box, u, v, f, pts, max_depth=dmax) is None


def test_size_gate_keeps_person_and_off_at_edge():
    pts = scene()
    u, v, f = project(pts, K)
    box = person_box(6.0)
    p = locate_in_box(box, u, v, f, pts, max_depth=size_max_depth(box, K[1, 1], 504))
    assert p is not None and abs(p[2] - 6.0) < 0.1
    assert size_max_depth((100, 300, 140, 504), K[1, 1], 504) is None   # 아래 가장자리에 잘린 박스
    assert size_max_depth((100, 0, 140, 200), K[1, 1], 504) is None     # 위 가장자리


def test_flip_correction_upside_down_realsense():
    """거꾸로 장착(전방 축 180° roll) + 영상 180° 회전: 회전은 상쇄, 컬러 센서 오프셋(camera_link y=-0.0593)이 반대편으로,
    주점은 (W-1-cx, H-1-cy). 공칭 광학 원점은 보정 광학 프레임에서 x(오른쪽)로 +0.1186 m 에 있다."""
    T_lc = np.eye(4)
    T_lc[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]   # camera_link ← 광학
    T_lc[:3, 3] = [0.0, -0.0593, 0.0]
    C, K2 = flip_correction(T_lc, K, 896, 504, True)
    assert np.allclose(C[:3, :3], np.eye(3))
    assert np.allclose(C[:3, 3], [0.1186, 0, 0])   # 점이 오른쪽으로(공칭 위치는 실제보다 오른쪽)
    assert np.isclose(K2[0, 2], 895 - K[0, 2]) and np.isclose(K2[1, 2], 503 - K[1, 2])
    C0, K0 = flip_correction(T_lc, K, 896, 504, False)
    assert np.allclose(C0, np.eye(4)) and np.allclose(K0, K)
    Cp, _ = flip_correction(T_lc, K, 896, 504, False, pitch_deg=-2.0)
    p = Cp[:3, :3] @ np.array([0, 0, 10.0])
    assert p[1] > 0.3   # 음수 pitch = 점이 영상 아래로(+y)
