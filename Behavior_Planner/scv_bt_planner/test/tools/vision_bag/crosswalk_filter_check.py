#!/usr/bin/env python3
"""xw_crosswalk_vision 의 순수 함수 확인(ROS·모델 없이): 연속 프레임 확정 규칙, 가까운 끝, 지면 투영.
  python3 test/tools/vision_bag/crosswalk_filter_check.py   → CROSSWALK_FILTER_CHECK OK"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))
from xw_crosswalk_vision import NearEdgeFilter, ground_height, near_edge_x, rays_to_plane  # noqa: E402

f = NearEdgeFilter(min_s=0.3, min_frames=3, tol_m=1.0, gap_s=0.5)
# 1) 3 프레임·0.3 s 이상 같은 자리 → 확정
st = [f.update(0.2 * k, (10.0 + 0.05 * k, 5.0))[0] for k in range(4)]
assert st == ["seen", "seen", "confirmed", "confirmed"], st
# 2) 빈 프레임 한 번(gap 안)은 확정 유지, gap 넘으면 버림
assert f.update(0.8, None)[0] == "confirmed"
assert f.update(1.5, None)[0] == "none"
# 3) 단발 오검출: 매번 1 m 넘게 튀면 확정 안 됨
f.reset()
st = [f.update(0.2 * k, (10.0 + 3.0 * (k % 2), 5.0))[0] for k in range(8)]
assert "confirmed" not in st, st
# 4) 3 프레임이어도 0.3 s 가 안 되면 미확정
f.reset()
st = [f.update(0.05 * k, (1.0, 1.0))[0] for k in range(3)]
assert st[-1] == "seen", st
# 5) 시간 역행은 구간을 버린다
f.reset()
for k in range(4):
    f.update(10 + 0.2 * k, (1.0, 1.0))
assert f.update(5.0, (1.0, 1.0))[0] == "seen"
# 6) 가까운 끝: 통로에 걸친 사각형은 최소 x, 옆에 있으면 None
sq = np.array([[4.0, -3.0], [8.0, -3.0], [8.0, 3.0], [4.0, 3.0]])
assert abs(near_edge_x(sq, 1.0) - 4.0) < 1e-9
assert near_edge_x(sq + np.array([0.0, 6.0]), 1.0) is None
# 7) 지면 투영: 높이 1 m, 아래로 45° 보는 카메라의 주점 광선은 1 m 앞 지면에 닿는다
K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
c = np.sqrt(0.5)
R_bc = np.array([[0, -c, c], [-1, 0, 0], [0, -c, -c]])   # 광학(x 오른쪽, y 아래, z 전방) → base(x 전방, y 왼쪽, z 위)
p = rays_to_plane(np.array([[320.0, 240.0]]), K, R_bc, np.array([0.0, 0.0, 1.0]), 0.0, 25.0)
assert p.shape == (1, 2) and abs(p[0, 0] - 1.0) < 1e-6 and abs(p[0, 1]) < 1e-6, p
assert len(rays_to_plane(np.array([[320.0, -2000.0]]), K, R_bc, np.array([0.0, 0.0, 1.0]), 0.0, 25.0)) == 0   # 위로 향함
# 8) 지면 높이: 마스크 안 점이 충분하면 그 하위 값, 없으면 통로, 그것도 없으면 공칭
rng = np.random.default_rng(0)
pb = np.column_stack([rng.uniform(3, 10, 200), rng.uniform(-3, 3, 200), rng.normal(0.02, 0.01, 200)])
inm = np.zeros(200, bool)
inm[:50] = True
pb[:10, 2] = 1.2    # 횡단보도 너머 물체 점
z, src = ground_height(pb, inm, -9.0)
assert src == "mask" and abs(z - 0.02) < 0.03, (z, src)
z, src = ground_height(pb, np.zeros(200, bool), -9.0)
assert src == "corridor" and abs(z - 0.02) < 0.05, (z, src)
assert ground_height(np.zeros((0, 3)), np.zeros(0, bool), -9.0) == (-9.0, "nominal")
print("CROSSWALK_FILTER_CHECK OK")
