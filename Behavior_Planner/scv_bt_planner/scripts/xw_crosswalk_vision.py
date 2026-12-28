#!/usr/bin/env python3
"""영상 횡단보도 인식 노드 — 컬러 영상 분할(YOLO-seg) → 지면 투영 → 연속 프레임 확정 → map 의 '가까운 끝' (12-15, GEN-1839).

BT(scv_bt_planner)의 crosswalk.vision_xw.topic 이 받는 형식으로 낸다. BT 는 지금 이 값을 기록·대조에만 쓴다(shadow) —
횡단보도 위치의 기준은 여전히 semantic layer 폴리곤이다.

출력 out_topic (std_msgs/String, JSON), 처리한 영상마다 한 번:
  {"stamp": 영상 stamp [s], "frame": map_frame,
   "state": "none" 횡단보도 안 보임 | "seen" 경로 위에 보이지만 미확정 | "confirmed" 확정,
   "near": [x, y]     경로 통로 안 가까운 끝(map, 확정 구간의 중앙값),   "near_x": base_link 전방 거리 [m],
   "hull": [[x, y]..] 이번 영상의 지면 투영 볼록 다각형(map),            "ground": "mask"|"held"|"corridor"|"nominal",
   "frames": 확정 구간 프레임 수, "since_s": 확정 구간 길이 [s]}
  near·near_x·hull·ground 는 state 가 none 이 아닐 때만 있다.
  눈먼 동안(camera_info·보정·TF 없음)에는 아무것도 내지 않는다 — BT 는 timeout 으로 '비전 없음'을 안다.
marker_topic (visualization_msgs/Marker): 확정 다각형(LINE_STRIP, 시각화용).

처리(test/tools/vision_bag/crosswalk_ground.py 로 12-02 bag 에서 검증한 방법):
  1. 분할: ultralytics YOLO-seg 가중치(클래스 0 = crosswalk). min_px 미만 조각은 버린다.
  2. 지면 높이: 마스크 안에 투영되는 라이다 점(base_link, 15 m 안)의 z 하위 25 % + 0.1 m 중앙값.
     모자라면 직전 라이다 지면 z(ground_hold_s 안), 전방 통로 라이다 z 하위 20 %, 그것도 없으면 ground_z.
  3. 마스크 외곽 화소 광선 ∩ z = 지면 → base_link 볼록 다각형. 가까운 끝 = 통로(|y| < corridor_m) 안 최소 x.
  4. 확정(12-04 결정): 가까운 끝의 map 위치가 near_tol_m(1 m) 안에 머문 채 confirm_frames(3) 프레임 이상·
     confirm_s(0.3 s) 이상 이어지면 confirmed. gap_s 넘게 안 보이면 구간을 버린다. 단발 오검출(어두운 아스팔트)을 거른다.
카메라 장착 보정(camera_flipped_180·extrinsic_pitch_deg·extrinsic_yaw_deg)은 xw_vision_fusion 과 같은 뜻이다
(config/xw_vision_fusion_scv.yaml 의 값을 그대로 쓴다).
한계: 학생 모델은 약 7 m 부터 본다. 지면을 평면으로 본다(경사·연석 무시). map←base_link 는 영상 stamp 의 TF 를 쓰고,
  없으면 최신 TF 를 쓴다(그만큼 가까운 끝이 밀린다). 실차에서 확인한 적 없다(12-02 bag 재생만).

사용(ultralytics 가 있는 파이썬 + ROS):
  xw_crosswalk_vision.py --ros-args -p weights:=/path/xw_crosswalk_seg_v1.pt --params-file config/xw_vision_fusion_scv.yaml
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xw_vision_fusion import cloud_xyz, flip_correction, project, quat_to_R  # noqa: E402


def clean_mask(mask, min_px):
    """min_px 미만 연결 성분을 버린 마스크."""
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = np.zeros_like(mask, bool)
    for i in range(1, n):
        if st[i, 4] >= min_px:
            keep |= lab == i
    return keep


def rays_to_plane(uv, K, R_bc, t_bc, gz, max_r):
    """화소(N,2) 광선과 base_link z = gz 평면의 교점 (M,2). 위로 향하거나 max_r 밖이면 버린다."""
    d = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1) @ R_bc.T
    ok = d[:, 2] < -1e-3
    s = np.where(ok, (gz - t_bc[2]) / np.where(ok, d[:, 2], -1), -1)
    p = t_bc + s[:, None] * d
    ok &= (s > 0) & (np.hypot(p[:, 0], p[:, 1]) < max_r)
    return p[ok, :2]


def hull_x_at(hull, y):
    """볼록 다각형과 가로선 y 의 교점 x 들(없으면 빈 목록)."""
    out = []
    for p, q in zip(hull, np.roll(hull, -1, 0)):
        if (p[1] - y) * (q[1] - y) <= 0 and p[1] != q[1]:
            out.append(p[0] + (y - p[1]) * (q[0] - p[0]) / (q[1] - p[1]))
    return out


def near_edge_x(hull, corridor):
    """경로 통로(|y| < corridor) 안에서 다각형의 가장 가까운 x. 통로에 걸치지 않으면 None(옆 횡단보도)."""
    xs = [x for y in np.linspace(-corridor, corridor, 9) for x in hull_x_at(hull, y)]
    return float(min(xs)) if xs else None


def ground_height(pb, in_mask, ground_z):
    """지면 z(base_link)와 근거. pb = 라이다 점(base_link), in_mask = 마스크에 투영되는 점."""
    zin = pb[in_mask & (np.hypot(pb[:, 0], pb[:, 1]) < 15.0), 2]
    if len(zin) >= 5:
        zin = zin[zin <= np.percentile(zin, 25) + 0.1]   # 횡단보도 너머 물체(차·벽) 점을 뺀다
    if len(zin) >= 5:
        return float(np.median(zin)), "mask"
    corr = (pb[:, 0] > 2) & (pb[:, 0] < 15) & (np.abs(pb[:, 1]) < 4)
    if int(corr.sum()) >= 20:
        return float(np.percentile(pb[corr, 2], 20)), "corridor"
    return ground_z, "nominal"


def mask_to_hull(mask, K, R_bc, t_bc, gz, max_r):
    """마스크 외곽선 → base_link 지면 볼록 다각형 (M,2). 못 만들면 None."""
    import cv2
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    uv = np.concatenate([c[:, 0, :] for c in cs]).astype(float)
    P = rays_to_plane(uv, K, R_bc, t_bc, gz, max_r)
    if len(P) < 3:
        return None
    hull = cv2.convexHull(P.astype(np.float32))[:, 0, :].astype(float)
    return hull if len(hull) >= 3 else None


class NearEdgeFilter:
    """가까운 끝(map 점)의 연속 프레임 확정. update(t, 점 또는 None) → ("none"|"seen"|"confirmed", 중앙값 점, 프레임 수, 길이 s).

    같은 구간 = 새 점이 구간 중앙값에서 tol_m 안. 벗어나면 그 점으로 구간을 새로 시작한다(단발 오검출은 구간을 못 만든다).
    gap_s 넘게 점이 없으면 구간을 버린다. 그 안의 빈 프레임은 직전 상태를 유지한다(분할이 한두 프레임 놓쳐도 확정 유지)."""

    def __init__(self, min_s=0.3, min_frames=3, tol_m=1.0, gap_s=0.5, keep=15):
        self.min_s, self.min_frames, self.tol, self.gap, self.keep = min_s, min_frames, tol_m, gap_s, keep
        self.pts = []      # (t, x, y) 이번 구간
        self.t0 = None     # 구간 시작 시각
        self.n = 0         # 구간 프레임 수

    def reset(self):
        self.pts, self.t0, self.n = [], None, 0

    def _median(self):
        a = np.array([(x, y) for _, x, y in self.pts])
        return float(np.median(a[:, 0])), float(np.median(a[:, 1]))

    def update(self, t, pt):
        if self.pts and (t < self.pts[-1][0] or t - self.pts[-1][0] > self.gap):
            self.reset()   # 시간 역행(bag 되감기) 또는 너무 오래 안 보임
        if pt is not None:
            if self.pts:
                mx, my = self._median()
                if math.hypot(pt[0] - mx, pt[1] - my) > self.tol:
                    self.reset()
            if not self.pts:
                self.t0 = t
            self.pts.append((t, float(pt[0]), float(pt[1])))
            self.pts = self.pts[-self.keep:]
            self.n += 1
        if not self.pts:
            return "none", None, 0, 0.0
        span = self.pts[-1][0] - self.t0
        ok = self.n >= self.min_frames and span >= self.min_s - 1e-9
        return ("confirmed" if ok else "seen"), self._median(), self.n, span


def to_map(P, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    P = np.atleast_2d(P)
    return np.stack([x + c * P[:, 0] - s * P[:, 1], y + s * P[:, 0] + c * P[:, 1]], 1)


def decode_image(msg, compressed):
    """sensor_msgs Image/CompressedImage → BGR uint8 (H,W,3). 지원하지 않는 인코딩이면 None."""
    import cv2
    if compressed:
        return cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
    enc = msg.encoding.lower()
    if enc not in ("rgb8", "bgr8", "rgba8", "bgra8"):
        return None
    ch = 4 if enc.endswith("a8") else 3
    a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch)[:, :, :3]
    return np.ascontiguousarray(a[:, :, ::-1] if enc.startswith("rgb") else a)


def main():
    import rclpy
    from geometry_msgs.msg import Point
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener
    from visualization_msgs.msg import Marker

    class CrosswalkVision(Node):
        def __init__(self):
            super().__init__("xw_crosswalk_vision")
            p = self.declare_parameter
            img_topic = p("image_topic", "/camera/camera/color/image_raw").value
            info_topic = p("camera_info_topic", "/camera/camera/color/camera_info").value
            cloud_topic = p("cloud_topic", "/velodyne_points").value
            out_topic = p("out_topic", "/xw/vision/crosswalk").value
            marker_topic = p("marker_topic", "/xw/vision/crosswalk_marker").value
            weights = p("weights", "").value
            self.conf = float(p("confidence", 0.4).value)
            self.base_frame = p("base_frame", "base_link").value
            self.map_frame = p("map_frame", "map").value
            self.max_rate = float(p("max_rate_hz", 5.0).value)     # 이보다 잦은 영상은 건너뛴다
            self.min_px_frac = float(p("min_mask_frac", 0.0013).value)   # 영상 대비 최소 조각 크기(896x504 에서 약 600 px)
            self.max_range = float(p("max_range_m", 25.0).value)
            self.corridor = float(p("corridor_m", 1.0).value)
            self.ground_z = float(p("ground_z", 0.0).value)        # 라이다로 한 번도 못 정했을 때 base_link 지면 z
            self.ground_hold = float(p("ground_hold_s", 5.0).value)   # 점군이 없을 때 직전 라이다 지면 z 를 이만큼 쓴다
            self.gz_last = None   # (영상 stamp, z)
            # 점군은 지면 높이를 재는 데만 쓴다 — base_link 기준 지면 z 는 천천히 변하므로 영상 stamp 에서 1 s 안이면 쓴다
            # (사람 위치를 재는 xw_vision_fusion 의 0.3 s 와 다르다). 12-15 bag 재생: 이 노드에는 점군이 영상보다 0.1~0.6 s 늦게 온다.
            self.cloud_max_age = float(p("cloud_max_age_s", 1.0).value)
            self.cloud_buf_s = float(p("cloud_buffer_s", 1.5).value)
            # cloud_wait_s > 0 이면 영상을 그 stamp 까지의 점군이 도착할 때까지(최대 이 시간) 기다렸다 처리한다. 기본은 안 기다린다.
            self.cloud_wait = float(p("cloud_wait_s", 0.0).value)
            self.pending = []   # (stamp s, msg) 처리 대기 영상
            self.lag = {"cloud": [], "img": []}   # 수신 시각 − stamp [s]
            self.ms = {"decode": 0.0, "seg": 0.0, "ground": 0.0}   # 단계별 누적 처리 시간 [ms]
            self.filt = NearEdgeFilter(float(p("confirm_s", 0.3).value), int(p("confirm_frames", 3).value),
                                       float(p("near_tol_m", 1.0).value), float(p("gap_s", 0.5).value))
            self.flipped = bool(p("camera_flipped_180", False).value)
            self.link_frame = p("camera_link_frame", "camera_link").value
            self.pitch = float(p("extrinsic_pitch_deg", 0.0).value)
            self.yaw = float(p("extrinsic_yaw_deg", 0.0).value)
            if not weights or not os.path.isfile(weights):
                raise RuntimeError(f"weights 파라미터가 가리키는 분할 가중치가 없다: '{weights}'")
            from ultralytics import YOLO
            self.model = YOLO(weights)
            self.K_raw = self.K = self.C = None
            self.cam_frame, self.img_wh = None, None
            self.clouds = []
            self.last_t = -1e18
            self.n = {"img": 0, "blind": 0, "none": 0, "seen": 0, "confirmed": 0, "side": 0, "tf_latest": 0, "nocloud": 0, "cloud": 0}
            self.tf_buf = Buffer()
            self.tf_l = TransformListener(self.tf_buf, self)
            self.compressed = img_topic.endswith("/compressed")
            # 점군·camera_info 는 분할 추론과 다른 스레드에서 받는다 — 한 스레드면 추론 동안 점군이 밀리거나 빠진다
            side = ReentrantCallbackGroup()
            self.create_subscription(CameraInfo, info_topic, self.info_cb, qos_profile_sensor_data, callback_group=side)
            self.create_subscription(PointCloud2, cloud_topic, self.cloud_cb, qos_profile_sensor_data, callback_group=side)
            self.create_subscription(CompressedImage if self.compressed else Image, img_topic, self.img_cb,
                                     qos_profile_sensor_data)
            self.pub = self.create_publisher(String, out_topic, 10)
            self.mpub = self.create_publisher(Marker, marker_topic, 10)
            self.get_logger().info(f"xw_crosswalk_vision: {img_topic} + {cloud_topic} -> {out_topic} ({self.map_frame}), "
                                   f"weights={weights}")

        def info_cb(self, m):
            K = np.array(m.k, dtype=float).reshape(3, 3)
            if (self.K_raw is None or not np.array_equal(K, self.K_raw) or self.cam_frame != m.header.frame_id
                    or self.img_wh != (m.width, m.height)):
                self.K, self.C = K, None
            self.K_raw, self.cam_frame, self.img_wh = K, m.header.frame_id, (m.width, m.height)

        def cloud_cb(self, m):
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.n["cloud"] += 1
            self.lag["cloud"].append(self.get_clock().now().nanoseconds * 1e-9 - t)
            cs = sorted(self.clouds + [(t, m)], key=lambda c: c[0])
            if cs[-1][0] - t > 5.0:      # 시간 역행(bag 되감기)
                cs = [(t, m)]
            self.clouds = [c for c in cs if c[0] >= cs[-1][0] - self.cloud_buf_s]

        def tf(self, target, source, stamp=None):
            t = self.tf_buf.lookup_transform(target, source, stamp if stamp is not None else Time())
            q, tr = t.transform.rotation, t.transform.translation
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = quat_to_R((q.x, q.y, q.z, q.w)), (tr.x, tr.y, tr.z)
            return T

        def warn(self, text):
            self.get_logger().warn(text, throttle_duration_sec=5.0)

        def ready(self):
            """지면 투영을 돌릴 수 있는가. 아니면 '눈먼' 상태 — 아무것도 내지 않는다."""
            if self.K_raw is None or not self.cam_frame:
                self.warn("camera_info 없음 — 눈먼 상태")
                return False
            Kr = self.K_raw
            if not np.all(np.isfinite(Kr)) or Kr[0, 0] <= 0 or Kr[1, 1] <= 0 or min(self.img_wh) <= 0:
                self.warn(f"camera_info 비정상(fx={Kr[0, 0]}, fy={Kr[1, 1]}, 크기 {self.img_wh}) — 눈먼 상태")
                return False
            if self.C is None:
                T_lc = np.eye(4)
                if self.flipped:
                    try:
                        T_lc = self.tf(self.link_frame, self.cam_frame)
                    except Exception as e:  # noqa: BLE001
                        self.warn(f"TF {self.link_frame}<-{self.cam_frame} 없음: {e}")
                        return False
                w, h = self.img_wh
                self.C, self.K = flip_correction(T_lc, self.K_raw, w, h, self.flipped, self.pitch, self.yaw)
            return True

        def img_cb(self, msg):
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.lag["img"].append(self.get_clock().now().nanoseconds * 1e-9 - t)
            if t < self.last_t - 1.0:      # 시간 역행(bag 되감기)
                self.last_t = -1e18
                self.pending.clear()
                self.filt.reset()
            if self.max_rate > 0 and t - self.last_t < 1.0 / self.max_rate - 1e-3:
                return
            self.last_t = t
            self.pending.append((t, msg))
            self.pending = self.pending[-30:]
            self.drain()

        def drain(self):
            """대기 영상 중 처리할 것을 고른다: 그 stamp 이후의 점군이 이미 왔거나(점군이 따라옴), cloud_wait_s 넘게 기다린 것."""
            if not self.pending:
                return
            clouds = self.clouds
            newest_cloud = clouds[-1][0] if clouds else -1e18
            newest_img = self.pending[-1][0]
            ready = [k for k, (t, _) in enumerate(self.pending)
                     if newest_cloud >= t - 0.05 or newest_img - t >= self.cloud_wait]
            if not ready:
                return
            t, msg = self.pending[ready[-1]]     # 준비된 것 중 최신만, 그 앞은 버린다
            del self.pending[:ready[-1] + 1]
            self.process(msg, t)

        def process(self, msg, t):
            self.n["img"] += 1
            if not self.ready():
                self.n["blind"] += 1
                return
            try:
                T_bc = self.tf(self.base_frame, self.cam_frame) @ np.linalg.inv(self.C)
                try:
                    T_mb = self.tf(self.map_frame, self.base_frame, Time.from_msg(msg.header.stamp))
                except Exception:  # noqa: BLE001  영상 stamp 의 TF 가 아직 없거나 버퍼 밖 → 최신
                    T_mb = self.tf(self.map_frame, self.base_frame)
                    self.n["tf_latest"] += 1
            except Exception as e:  # noqa: BLE001
                self.warn(f"TF 없음({self.map_frame}<-{self.base_frame}<-{self.cam_frame}): {e} — 눈먼 상태")
                self.n["blind"] += 1
                return
            tm = [time.perf_counter()]
            bgr = decode_image(msg, self.compressed)
            tm.append(time.perf_counter())
            if bgr is None:
                self.warn(f"영상 인코딩을 못 읽음: {getattr(msg, 'encoding', getattr(msg, 'format', '?'))} — 눈먼 상태")
                self.n["blind"] += 1
                return
            h, w = bgr.shape[:2]
            if (w, h) != tuple(self.img_wh):
                self.warn(f"영상 크기 {w}x{h} 가 camera_info {self.img_wh} 와 다름 — 눈먼 상태")
                self.n["blind"] += 1
                return
            r = self.model.predict(bgr, conf=self.conf, verbose=False, retina_masks=True)[0]
            mask = np.zeros((h, w), bool) if r.masks is None else r.masks.data.cpu().numpy().any(axis=0)[:h, :w] > 0
            mask = clean_mask(mask, max(1, int(self.min_px_frac * w * h)))
            tm.append(time.perf_counter())
            out = {"stamp": round(t, 3), "frame": self.map_frame}
            near_map, hull_map = None, None
            if mask.any():
                gz, gsrc = self.ground(mask, t, T_bc, w, h)
                hull = mask_to_hull(mask, self.K, T_bc[:3, :3], T_bc[:3, 3], gz, self.max_range)
                if hull is not None:
                    nx = near_edge_x(hull, self.corridor)
                    if nx is None:
                        self.n["side"] += 1   # 통로 밖(옆 횡단보도) — 경로 위 횡단보도가 아니다
                    else:
                        x, y = T_mb[0, 3], T_mb[1, 3]
                        yaw = math.atan2(T_mb[1, 0], T_mb[0, 0])
                        near_map = to_map(np.array([nx, 0.0]), x, y, yaw)[0]
                        hull_map = to_map(hull, x, y, yaw)
                        out.update(near_x=round(nx, 2), ground=gsrc, ground_z=round(gz, 3))
            tm.append(time.perf_counter())
            for k, a, b in zip(("decode", "seg", "ground"), tm, tm[1:]):
                self.ms[k] += 1000.0 * (b - a)
            state, med, n, span = self.filt.update(t, near_map)
            out["state"] = state
            if state != "none":
                out.update(near=[round(med[0], 2), round(med[1], 2)], frames=n, since_s=round(span, 2))
                if hull_map is not None:
                    out["hull"] = [[round(float(a), 2), round(float(b), 2)] for a, b in hull_map]
            self.n[state] += 1
            self.pub.publish(String(data=json.dumps(out)))
            self.marker(msg.header.stamp, hull_map if state == "confirmed" else None, Marker, Point)
            if self.n["img"] % 200 == 0:
                self.get_logger().info(self.stats())

        def stats(self):
            k = max(1, self.n["img"] - self.n["blind"])
            lag = " ".join(f"{a} p50 {np.percentile(b, 50):.2f} p95 {np.percentile(b, 95):.2f}" for a, b in self.lag.items() if b)
            self.lag = {"cloud": [], "img": []}
            return (f"stats {self.n} ms/frame " + " ".join(f"{a} {b / k:.0f}" for a, b in self.ms.items())
                    + f" | 수신−stamp [s] {lag}")

        def ground(self, mask, t, T_bc, w, h):
            gz, src = self.ground_lidar(mask, t, T_bc, w, h)
            if src == "mask":
                self.gz_last = (t, gz)
                return gz, src
            # 마스크 안 라이다 점으로 못 정했다 — 직전 라이다 지면 z 가 있으면 그것을 쓴다(지면 높이는 천천히 변한다).
            # 프레임마다 근거가 바뀌면 가까운 끝이 흔들려 확정 구간이 끊긴다(12-15 bag 재생).
            if self.gz_last is not None and 0.0 <= t - self.gz_last[0] <= self.ground_hold:
                return self.gz_last[1], "held"
            return gz, src

        def ground_lidar(self, mask, t, T_bc, w, h):
            clouds = self.clouds
            best = min(clouds, key=lambda c: abs(c[0] - t), default=None)
            if best is None or abs(best[0] - t) > self.cloud_max_age:
                self.n["nocloud"] += 1
                self.warn(f"영상 stamp 에 맞는 점군 없음(보관 점군 − 영상 stamp [s]: {[round(c[0] - t, 2) for c in clouds]})")
                return self.ground_z, "nominal"
            try:
                pts = cloud_xyz(best[1])
                T_cl = self.tf(self.cam_frame, best[1].header.frame_id)
            except Exception as e:  # noqa: BLE001
                self.warn(f"점군을 못 씀: {e} — 지면은 공칭값")
                return self.ground_z, "nominal"
            pc0 = pts @ T_cl[:3, :3].T + T_cl[:3, 3]             # 공칭 광학 프레임
            pc = pc0 @ self.C[:3, :3].T + self.C[:3, 3]          # 보정 광학 프레임(영상과 맞는 쪽)
            T_b = T_bc @ self.C                                  # base ← 공칭 광학
            pb = pc0 @ T_b[:3, :3].T + T_b[:3, 3]
            u, v, front = project(pc, self.K)
            inimg = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            inm = np.zeros(len(pts), bool)
            inm[inimg] = mask[v[inimg].astype(int), u[inimg].astype(int)]
            return ground_height(pb, inm, self.ground_z)

        def marker(self, stamp, hull_map, Marker, Point):
            m = Marker()
            m.header.frame_id, m.header.stamp = self.map_frame, stamp
            m.ns, m.id, m.type = "xw_vision_crosswalk", 0, Marker.LINE_STRIP
            if hull_map is None:
                m.action = Marker.DELETE
            else:
                m.action = Marker.ADD
                m.scale.x = 0.1
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.2, 1.0
                m.pose.orientation.w = 1.0
                for a, b in list(hull_map) + [hull_map[0]]:
                    m.points.append(Point(x=float(a), y=float(b), z=0.0))
            self.mpub.publish(m)

    rclpy.init()
    node = CrosswalkVision()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        print(node.stats(), flush=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
