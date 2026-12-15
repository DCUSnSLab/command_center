#!/usr/bin/env python3
"""횡단보도 비전 판정 입력 — 카메라 YOLO 사람 박스 + 라이다 거리 → 3D 보행자 위치 (11-28).

BT(scv_bt_planner) 의 crosswalk.vision.topic 이 받는 형식으로 낸다. jay_tracker /pcdet/detections 와 같다:
  visualization_msgs/MarkerArray, 프레임 = out_frame(기본 base_link), 대상마다
    TEXT_VIEW_FACING ns='ids' text="<ClassName> <id>" (BT 는 TEXT 의 x,y 만 쓴다) + CUBE ns='tracked_obj'(시각화)
  검출 메시지마다 한 번 낸다(대상이 없어도 빈 배열) — BT 는 이 주기로 비전 생존을 본다(끊기면 라이다 백업).

입력:
  detection_topic  perception_interface/DetectionArray (ultralytics_ros2 seg_run.py, 기본 /yolo/detections)
                   bounding_box = 픽셀 사각형 4점(x1,y1)-(x2,y2), class_name = COCO 이름, track_id(-1 = 없음)
  camera_info_topic 컬러 카메라 내부 파라미터(검출 영상과 같은 해상도, 기본 /camera/camera/color/camera_info)
  cloud_topic      원시 라이다 점군(기본 /velodyne_points)
  TF               camera_info.frame_id(광학 프레임, z 전방) ← 점군 프레임, out_frame ← 광학 프레임

위치 추정(박스마다):
  1. 점군을 광학 프레임으로 옮겨 z > 0 인 점을 영상에 투영한다(왜곡 무시 — RealSense plumb_bob 계수는 작다).
  2. 박스 안쪽 창(가로 가운데 inner_w, 세로 top~bottom 비율 — 머리 위 배경·발밑 지면을 뺀다)에 든 점의 깊이를 정렬하고,
     가장 가까운 '덩어리'(cluster_depth_m 폭 안에 min_points 이상)를 사람으로 본다 — 앞을 가린 물체보다 뒤 배경이 많아도
     사람 쪽을 고른다. 그 점들의 중앙값이 위치.
  3. 점이 모자라면(멀거나 가림) ground_fallback: 박스 아래 가운데 화소 광선을 out_frame 의 z = ground_z 평면과 교차.
     fallback_max_range_m 밖이면 버린다. 이 경우 id 앞에 'g' 를 붙인다(기록용).
카메라 장착 보정(11-30): extrinsic_pitch_deg·_yaw_deg 는 TF 위에 더하는 잔차 회전이다.
  bag 마다 test/tools/vision_bag/depth_calib.py(RealSense 깊이 ↔ 라이다)로 구하고, 결과는 bag 폴더의 CALIB_NOTES.md 에 있다.
  camera_flipped_180:=true 는 카메라를 거꾸로 달고 영상만 180° 돌려 기록했는데 TF·camera_info 는 정립 기준일 때 쓴다
  (flip_correction: 컬러 센서 오프셋 반전, cx,cy → W-1-cx, H-1-cy). 06-30~07-31 bag 은 정립이라 쓰지 않는다.
  정답은 URDF·camera_info 를 고치는 것이다.
한계: 그 밖의 카메라-라이다 외부 파라미터는 TF(URDF 공칭값) 그대로다. 동기화는 검출 영상 stamp 에 가장 가까운 점군
  (최근 cloud_buffer_s 1.0 s 보관, |Δstamp| ≤ cloud_max_age_s 0.3 s) — 12-03 bag 재생: 차량 영상은 stamp 보다 ~190 ms, 점군은 ~70 ms
  늦게 도착하고 YOLO 지연도 있어 '가장 최근 점군'은 영상보다 늦은 순간이었다(라이다 위치 378→838/1041 박스).

사용: xw_vision_fusion.py --ros-args -p detection_topic:=/yolo/detections
"""
import math

import numpy as np

CLASS_MAP_DEFAULT = "person:Pedestrian,bicycle:Cyclist"


def parse_class_map(s):
    out = {}
    for item in s.split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            if k.strip():
                out[k.strip().lower()] = v.strip()
    return out


def cloud_xyz(msg):
    """PointCloud2 → (N,3) float64, 유한한 점만. x/y/z 는 float32 여야 한다. 다른 필드 타입이 섞여도 된다
    (실차 VLP-32C 는 ring uint16·time float32 — sensor_msgs_py.read_points_numpy 는 필드 타입이 섞이면 assert 로 죽는다)."""
    off = {}
    for f in msg.fields:
        if f.name in ("x", "y", "z"):
            if f.datatype != 7:   # FLOAT32
                raise ValueError(f"field {f.name} datatype {f.datatype} (float32 아님)")
            off[f.name] = f.offset
    if len(off) != 3:
        raise ValueError("x/y/z 필드 없음")
    n_row = msg.width * msg.point_step
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.row_step)[:, :n_row]
    raw = raw.reshape(-1, msg.point_step)
    dt = np.dtype(">f4" if msg.is_bigendian else "<f4")
    xyz = np.stack([np.ascontiguousarray(raw[:, off[k]:off[k] + 4]).view(dt).ravel() for k in "xyz"], axis=1)
    xyz = xyz.astype(float)
    return xyz[np.isfinite(xyz).all(axis=1)]


def project(pts_cam, K):
    """광학 프레임 점(N,3) → 화소 (u, v), 앞(z>0) 마스크."""
    z = pts_cam[:, 2]
    front = z > 0.1
    zz = np.where(front, z, 1.0)
    u = K[0, 0] * pts_cam[:, 0] / zz + K[0, 2]
    v = K[1, 1] * pts_cam[:, 1] / zz + K[1, 2]
    return u, v, front


def nearest_cluster(depths, min_points, width):
    """정렬된 깊이에서 width 창 안에 min_points 이상이 드는 첫(가장 가까운) 창의 [시작, 끝) 인덱스. 없으면 None."""
    n = len(depths)
    if n < min_points:
        return None
    j = 0
    for i in range(n):
        if j < i:
            j = i
        while j < n and depths[j] - depths[i] <= width:
            j += 1
        if j - i >= min_points:
            return i, j
    return None


def locate_in_box(box, u, v, front, pts_cam, inner_w=0.5, top=0.15, bottom=0.8, min_points=3, cluster_depth_m=0.6,
                  max_depth=None):
    """박스(x1,y1,x2,y2 화소) 안 라이다 점으로 사람 위치(광학 프레임 3D) — 점이 모자라면 None.

    max_depth: 이보다 먼 점은 버린다(size_max_depth 로 구한 박스 크기 상한). 가는 사람 박스 틈으로 보이는
    뒤 배경(건물·나무)을 사람으로 잡는 것을 막는다 — 07-14 bag 에서 외부 파라미터 yaw 1~1.5° 오차와 겹쳐 15/76 박스가 그랬다."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w <= 1 or h <= 1:
        return None
    ux0, ux1 = x1 + 0.5 * (1 - inner_w) * w, x2 - 0.5 * (1 - inner_w) * w
    vy0, vy1 = y1 + top * h, y1 + bottom * h
    m = front & (u >= ux0) & (u <= ux1) & (v >= vy0) & (v <= vy1)
    if max_depth is not None:
        m &= pts_cam[:, 2] <= max_depth
    if int(m.sum()) < min_points:
        return None
    sel = pts_cam[m]
    order = np.argsort(sel[:, 2])
    sel = sel[order]
    c = nearest_cluster(sel[:, 2], min_points, cluster_depth_m)
    if c is None:
        return None
    return np.median(sel[c[0]:c[1]], axis=0)


def size_max_depth(box, fy, img_h, max_height_m=2.1, margin=1.3, edge_px=2):
    """박스 높이로 본 깊이 상한(키 max_height_m 인 사람이 이 높이로 보일 깊이 × margin). 상한만 쓰므로 가림·작은 키는
    더 가깝게 나올 뿐 잘리지 않는다(보수적). 박스가 영상 위·아래 가장자리에 닿으면 높이가 잘린 것이라 None(게이트 끔)."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    if h <= 1 or y1 <= edge_px or (img_h and y2 >= img_h - edge_px):
        return None
    return margin * fy * max_height_m / h


def _rot(axis, deg):
    a = math.radians(deg)
    c, s_ = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])   # y


def flip_correction(T_link_cam, K, width, height, flipped=True, pitch_deg=0.0, yaw_deg=0.0):
    """공칭 광학 프레임 점을 '실제 영상에 맞는 광학 프레임' 점으로 옮기는 4x4 C 와 보정된 K 를 돌려준다.

    T_link_cam: TF camera_link ← 공칭 광학 프레임(4x4). flipped 면 카메라 몸체가 camera_link x 축(전방)으로 180° 돌아
    있고 영상은 광학 z 축으로 180° 돌려 기록된 것으로 본다 — 회전은 상쇄되고 컬러 센서 위치(camera_link 기준 y,z)가
    반대편으로 가며, 주점은 (W-1-cx, H-1-cy). pitch_deg(광학 x 축, 음수 = 점이 영상 아래로)·yaw_deg(광학 y 축,
    양수 = 점이 오른쪽으로)는 그 뒤 남는 장착 기울기. 점 p 는 C @ [p,1], out ← 보정 광학은 T_out_cam @ inv(C)."""
    C = np.eye(4)
    K2 = np.array(K, dtype=float).copy()
    if flipped:
        Rx = np.diag([1.0, -1.0, -1.0, 1.0])    # camera_link x 축 180°
        Rz = np.diag([-1.0, -1.0, 1.0, 1.0])    # 광학 z 축 180°(영상 회전)
        C = np.linalg.inv(Rz) @ np.linalg.inv(T_link_cam) @ np.linalg.inv(Rx) @ T_link_cam
        K2[0, 2] = width - 1 - K2[0, 2]
        K2[1, 2] = height - 1 - K2[1, 2]
    F = np.eye(4)
    F[:3, :3] = _rot("y", yaw_deg) @ _rot("x", pitch_deg)
    return F @ C, K2


def ground_ray(box, K, R_out_cam, t_out_cam, ground_z):
    """박스 아래 가운데 화소 광선과 out 프레임 z = ground_z 평면의 교점(out 프레임). 위로 향하면 None."""
    x1, y1, x2, y2 = box
    uc, vb = 0.5 * (x1 + x2), y2
    d_cam = np.array([(uc - K[0, 2]) / K[0, 0], (vb - K[1, 2]) / K[1, 1], 1.0])
    d = R_out_cam @ d_cam
    if d[2] >= -1e-6:
        return None
    s = (ground_z - t_out_cam[2]) / d[2]
    if s <= 0:
        return None
    return t_out_cam + s * d


def quat_to_R(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def main():
    import rclpy
    from rclpy.duration import Duration
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, PointCloud2
    from tf2_ros import Buffer, TransformListener
    from visualization_msgs.msg import Marker, MarkerArray
    from perception_interface.msg import DetectionArray

    class VisionFusion(Node):
        def __init__(self):
            super().__init__("xw_vision_fusion")
            p = self.declare_parameter
            det_topic = p("detection_topic", "/yolo/detections").value
            info_topic = p("camera_info_topic", "/camera/camera/color/camera_info").value
            cloud_topic = p("cloud_topic", "/velodyne_points").value
            out_topic = p("out_topic", "/xw/vision/detections").value
            self.out_frame = p("out_frame", "base_link").value
            self.cls_map = parse_class_map(p("class_map", CLASS_MAP_DEFAULT).value)
            self.min_conf = float(p("min_confidence", 0.4).value)
            self.inner_w = float(p("inner_width", 0.5).value)
            self.top = float(p("box_top", 0.15).value)
            self.bottom = float(p("box_bottom", 0.8).value)
            self.min_points = int(p("min_points", 3).value)
            self.cluster = float(p("cluster_depth_m", 0.6).value)
            self.max_range = float(p("max_range_m", 25.0).value)
            self.cloud_max_age = float(p("cloud_max_age_s", 0.3).value)
            self.ground_fallback = bool(p("ground_fallback", True).value)
            self.ground_z = float(p("ground_z", 0.0).value)
            self.fallback_max = float(p("fallback_max_range_m", 12.0).value)
            # 박스 크기 게이트: 키 person_max_height_m 사람이 박스 높이로 보일 깊이 × margin 보다 먼 점은 버린다(0 이면 끔)
            self.size_h = float(p("person_max_height_m", 2.1).value)
            self.size_margin = float(p("size_gate_margin", 1.3).value)
            # 카메라 장착 보정(flip_correction 설명). 정답은 URDF/camera_info 수정이고 이것은 후보정이다.
            self.flipped = bool(p("camera_flipped_180", False).value)
            self.link_frame = p("camera_link_frame", "camera_link").value
            self.pitch = float(p("extrinsic_pitch_deg", 0.0).value)
            self.yaw = float(p("extrinsic_yaw_deg", 0.0).value)
            self.C = None
            self.K_raw = None
            self.K = None
            self.cam_frame = None
            self.img_wh = None
            self.clouds = []   # (header stamp s, msg) 최근 cloud_buffer_s 만큼 — 검출 영상 stamp 에 가장 가까운 점군을 고른다
            self.cloud_buf_s = float(p("cloud_buffer_s", 1.0).value)
            self.tf_buf = Buffer()
            self.tf_l = TransformListener(self.tf_buf, self)
            self.create_subscription(CameraInfo, info_topic, self.info_cb, qos_profile_sensor_data)
            self.create_subscription(PointCloud2, cloud_topic, self.cloud_cb, qos_profile_sensor_data)
            self.create_subscription(DetectionArray, det_topic, self.det_cb, 5)
            self.pub = self.create_publisher(MarkerArray, out_topic, 10)
            # nocloud = 맞는 점군 없음, blind = 사람을 봤지만 위치 추정을 못 돌려 발행하지 않은 메시지 수
            self.n = {"msgs": 0, "peds": 0, "lidar": 0, "ground": 0, "lost": 0, "nocloud": 0, "blind": 0}
            self.get_logger().info(f"xw_vision_fusion: {det_topic} + {cloud_topic} -> {out_topic} ({self.out_frame}) "
                                   f"classes={self.cls_map}")

        def info_cb(self, m):
            K = np.array(m.k, dtype=float).reshape(3, 3)
            changed = (self.K_raw is None or not np.array_equal(K, self.K_raw) or self.cam_frame != m.header.frame_id
                       or self.img_wh != (m.width, m.height))
            self.K_raw = K
            self.cam_frame = m.header.frame_id
            self.img_wh = (m.width, m.height)
            if changed:
                # 보정(C·K)은 TF 가 생기면 correction() 에서 한 번 계산해 둔다 — camera_info 가 바뀌면(첫 메시지 K=0,
                # 해상도·프레임 변경) 다시 계산하게 비운다(12-10 2차 검토: 첫 K 를 영영 캐시해 눈먼 채 '준비됨')
                self.K, self.C = self.K_raw, None

        def cloud_cb(self, m):
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.clouds.append((t, m))
            while self.clouds and self.clouds[0][0] < t - self.cloud_buf_s:
                self.clouds.pop(0)

        def tf(self, target, source):
            t = self.tf_buf.lookup_transform(target, source, Time())
            q = t.transform.rotation
            tr = t.transform.translation
            return quat_to_R((q.x, q.y, q.z, q.w)), np.array([tr.x, tr.y, tr.z])

        def ready(self):
            """위치 추정을 돌릴 수 있는가(camera_info·장착 보정·out_frame TF). 아니면 이 노드는 '눈먼' 상태다."""
            if self.K is None or not self.cam_frame:
                self.get_logger().warn("camera_info 없음 — 검출을 위치로 못 바꿈", throttle_duration_sec=5.0)
                return False
            Kr = self.K_raw
            if (not np.all(np.isfinite(Kr)) or Kr[0, 0] <= 0 or Kr[1, 1] <= 0 or not self.img_wh
                    or self.img_wh[0] <= 0 or self.img_wh[1] <= 0):
                self.get_logger().warn(f"camera_info 비정상(fx={Kr[0, 0]}, fy={Kr[1, 1]}, 크기 {self.img_wh}) — 눈먼 상태",
                                       throttle_duration_sec=5.0)
                return False
            if not self.correction():
                return False
            try:
                self.tf(self.out_frame, self.cam_frame)
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f"TF {self.out_frame}<-{self.cam_frame} 없음: {e}", throttle_duration_sec=5.0)
                return False
            return True

        def det_cb(self, msg):
            # 눈먼 동안은 사람 유무와 상관없이 아무것도 내지 않는다(12-10). 빈 배열도 BT 에는 '비전 신선, 시야 안 사람 없음'
            # 이라 시야 안 라이다 점유 백업까지 꺼진다(fail-open). 안 내면 BT 비전 timeout(0.5 s) 뒤 라이다 백업이 맡는다.
            # 사람을 본 프레임만 막으면 YOLO 가 놓친 프레임의 빈 배열이 비전을 계속 신선하게 만든다(12-10 검토).
            if not self.ready():
                self.n["blind"] += 1
                return
            out = MarkerArray()
            stamp = msg.header.stamp
            items = []
            for i, d in enumerate(msg.detections):
                cls = self.cls_map.get(d.class_name.lower())
                if cls is None or d.confidence < self.min_conf or len(d.bounding_box.points) < 4:
                    continue
                xs = [q.x for q in d.bounding_box.points]
                ys = [q.y for q in d.bounding_box.points]
                tid = str(d.track_id) if d.track_id >= 0 else f"v{i}"
                items.append((cls, tid, (min(xs), min(ys), max(xs), max(ys))))
            if items and not self.locate_all(items, out, stamp):
                self.n["blind"] += 1   # ready 직후 TF 가 사라진 경우 등 — 위와 같은 이유로 내지 않는다
                return
            self.pub.publish(out)   # 사람이 없으면(또는 위치를 낸 뒤) 빈 배열이라도 낸다(생존 신호)
            self.n["msgs"] += 1
            if self.n["msgs"] % 200 == 0:
                self.get_logger().info(f"stats {self.n}")

        def correction(self):
            if self.C is not None:
                return True
            T_lc = np.eye(4)
            if self.flipped:
                try:
                    T_lc[:3, :3], T_lc[:3, 3] = self.tf(self.link_frame, self.cam_frame)
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f"TF {self.link_frame}<-{self.cam_frame} 없음: {e}", throttle_duration_sec=5.0)
                    return False
            w, h = self.img_wh
            self.C, self.K = flip_correction(T_lc, self.K_raw, w, h, self.flipped, self.pitch, self.yaw)
            self.get_logger().info(f"카메라 보정 flipped={self.flipped} pitch={self.pitch} yaw={self.yaw} "
                                   f"cx,cy {self.K_raw[0, 2]:.1f},{self.K_raw[1, 2]:.1f} -> {self.K[0, 2]:.1f},"
                                   f"{self.K[1, 2]:.1f} 센서 이동 {np.round(np.linalg.inv(self.C)[:3, 3], 3)}")
            return True

        def locate_all(self, items, out, stamp):
            """박스마다 위치를 out 에 더한다. 위치 추정을 돌리지 못했으면(보정·TF 없음) False."""
            if not self.correction():
                return False
            try:
                R_oc0, t_oc0 = self.tf(self.out_frame, self.cam_frame)
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f"TF {self.out_frame}<-{self.cam_frame} 없음: {e}", throttle_duration_sec=5.0)
                return False
            T_oc = np.eye(4)
            T_oc[:3, :3], T_oc[:3, 3] = R_oc0, t_oc0
            T_oc = T_oc @ np.linalg.inv(self.C)   # out ← 보정 광학
            R_oc, t_oc = T_oc[:3, :3], T_oc[:3, 3]
            pts_cam = None
            ts = stamp.sec + stamp.nanosec * 1e-9
            cloud = min(self.clouds, key=lambda c: abs(c[0] - ts), default=None)   # YOLO 지연과 무관하게 같은 시각 점군
            if cloud is not None and abs(cloud[0] - ts) <= self.cloud_max_age:
                cloud = cloud[1]
                try:
                    R_cl, t_cl = self.tf(self.cam_frame, cloud.header.frame_id)
                    xyz = cloud_xyz(cloud)
                    pts_cam = (xyz @ R_cl.T + t_cl) @ self.C[:3, :3].T + self.C[:3, 3]
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f"점군 변환 실패: {e}", throttle_duration_sec=5.0)
            if pts_cam is not None:
                u, v, front = project(pts_cam, self.K)
            else:
                self.n["nocloud"] += 1
            for cls, tid, box in items:
                p_out = None
                if pts_cam is not None:
                    dmax = None
                    if self.size_h > 0:
                        dmax = size_max_depth(box, self.K[1, 1], self.img_wh[1] if self.img_wh else 0,
                                              self.size_h, self.size_margin)
                    pc = locate_in_box(box, u, v, front, pts_cam, self.inner_w, self.top, self.bottom,
                                       self.min_points, self.cluster, dmax)
                    if pc is not None and np.linalg.norm(pc) <= self.max_range:
                        p_out = R_oc @ pc + t_oc
                        self.n["lidar"] += 1
                if p_out is None and self.ground_fallback:
                    g = ground_ray(box, self.K, R_oc, t_oc, self.ground_z)
                    if g is not None and math.hypot(g[0] - t_oc[0], g[1] - t_oc[1]) <= self.fallback_max:
                        p_out = g
                        tid = "g" + tid
                        self.n["ground"] += 1
                if p_out is None:
                    self.n["lost"] += 1
                    continue
                self.n["peds"] += 1
                self.add_markers(out, stamp, cls, tid, p_out, len(out.markers))
            return True

        def add_markers(self, out, stamp, cls, tid, p, k):
            life = Duration(seconds=0.6).to_msg()
            b = Marker()
            b.header.frame_id, b.header.stamp = self.out_frame, stamp
            b.ns, b.id, b.type, b.action = "tracked_obj", k, Marker.CUBE, Marker.ADD
            b.pose.position.x, b.pose.position.y, b.pose.position.z = float(p[0]), float(p[1]), float(p[2])
            b.pose.orientation.w = 1.0
            b.scale.x, b.scale.y, b.scale.z = 0.6, 0.6, 1.7
            b.color.r, b.color.g, b.color.b, b.color.a = 0.0, 1.0, 1.0, 0.8
            b.lifetime = life
            t = Marker()
            t.header.frame_id, t.header.stamp = self.out_frame, stamp
            t.ns, t.id, t.type, t.action = "ids", k + 1000, Marker.TEXT_VIEW_FACING, Marker.ADD
            t.pose.position.x, t.pose.position.y, t.pose.position.z = float(p[0]), float(p[1]), float(p[2]) + 1.4
            t.pose.orientation.w = 1.0
            t.scale.z, t.text = 0.5, f"{cls} {tid}"
            t.color.r = t.color.g = t.color.b = t.color.a = 1.0
            t.lifetime = life
            out.markers += [b, t]

    rclpy.init()
    n = VisionFusion()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
