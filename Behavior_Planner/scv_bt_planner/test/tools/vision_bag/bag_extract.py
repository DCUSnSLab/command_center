#!/usr/bin/env python3
"""비전 판정 bag 검증 1단계(시스템 파이썬 + ROS humble): 컬러 영상 + 가장 가까운 라이다 점군 쌍을 뽑아 .npz 로 저장.

  source /opt/ros/humble/setup.bash
  python3 bag_extract.py <bag_dir> <out_dir> [--every-s 1.0] [--max 400]
out_dir/frame_XXXXX.npz: img(H,W,3 RGB uint8), pts(N,3 float32 라이다 프레임), t_img, t_pts
압축 토픽(sensor_msgs/CompressedImage: 컬러 .../compressed, 깊이 .../compressedDepth)·mcap(파일 하나 또는 폴더)도 읽는다
— 11월 이후 차량 logger 형식. --depth 를 주면 깊이도 저장.
out_dir/calib.npz: K(3,3), T_cam_lidar(4,4: 광학 ← 라이다), T_base_cam(4,4: base_link ← 광학),
                   T_link_cam(4,4: camera_link ← 광학), img_wh, 프레임 이름 — 모두 bag 의 공칭값(보정 전)
외부 파라미터는 bag /tf_static(URDF 공칭값). 2단계는 yolo_fuse.py(ultralytics 가 있는 env).
"""
import argparse
import os

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))
from xw_vision_fusion import cloud_xyz  # noqa: E402


def T_of(tr):
    q, p = tr.transform.rotation, tr.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [p.x, p.y, p.z]
    return T


def chain(edges, target, source):
    """정적 TF 트리에서 target ← source 변환 (edges: child -> (parent, T_parent_child))."""
    def to_root(f):
        T, path = np.eye(4), [f]
        while f in edges:
            parent, Tpc = edges[f]
            T = Tpc @ T
            f = parent
            path.append(f)
        return T, f
    Ts, rs = to_root(source)
    Tt, rt = to_root(target)
    assert rs == rt, f"TF 루트 다름: {rs} vs {rt}"
    return np.linalg.inv(Tt) @ Ts


def decode_compressed(m):
    """CompressedImage → 컬러 RGB uint8 또는 깊이 uint16. compressedDepth 는 12바이트 헤더(format·quantA·quantB) 뒤 PNG."""
    import cv2
    buf = np.frombuffer(bytes(m.data), np.uint8)
    if "compressedDepth" in m.format:
        img = cv2.imdecode(buf[12:], cv2.IMREAD_UNCHANGED)
        if img is None or img.dtype != np.uint16:
            raise ValueError(f"compressedDepth 형식 {m.format} 미지원")
        return img
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)   # BGR
    return np.ascontiguousarray(img[:, :, ::-1])


def decode_image(m):
    if hasattr(m, "format"):
        return decode_compressed(m)
    a = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.step)[:, : m.width * 3].reshape(m.height, m.width, 3)
    if m.encoding.lower() == "bgr8":
        a = a[:, :, ::-1]
    elif m.encoding.lower() != "rgb8":
        raise ValueError(f"encoding {m.encoding}")
    return np.ascontiguousarray(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("out")
    ap.add_argument("--every-s", type=float, default=1.0)
    ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--image", default="/camera/camera/color/image_raw")
    ap.add_argument("--info", default="/camera/camera/color/camera_info")
    ap.add_argument("--cloud", default="/velodyne_points")
    ap.add_argument("--base", default="base_link")
    ap.add_argument("--link", default="camera_link")
    ap.add_argument("--depth", default="", help="깊이 영상 토픽(예 /camera/camera/depth/image_rect_raw) — 주면 같이 저장")
    ap.add_argument("--depth-info", default="/camera/camera/depth/camera_info")
    ap.add_argument("--storage", default="", help="sqlite3|mcap (기본: 확장자로 판단). 분할 mcap 은 파일 하나만 줘도 됨")
    ap.add_argument("--skip-s", type=float, default=0.0, help="앞부분 건너뛰기(초) — 정차 구간 제외용")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = rosbag2_py.SequentialReader()
    storage = a.storage or ("mcap" if a.bag.endswith(".mcap") or any(
        f.endswith(".mcap") for f in (os.listdir(a.bag) if os.path.isdir(a.bag) else [])) else "sqlite3")
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id=storage), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    topics = [a.image, a.info, a.cloud, "/tf_static"] + ([a.depth, a.depth_info] if a.depth else [])
    r.set_filter(rosbag2_py.StorageFilter(topics=topics))
    last_depth, Kd, depth_frame = None, None, None
    edges, K, cam_frame, last_cloud, last_t, n = {}, None, None, None, -1e18, 0
    pending, t0 = None, None
    while r.has_next() and n < a.max:
        topic, data, ts = r.read_next()
        t = ts * 1e-9
        t0 = t if t0 is None else t0
        m = deserialize_message(data, get_message(types[topic]))
        if topic == "/tf_static":
            for tr in m.transforms:
                edges[tr.child_frame_id] = (tr.header.frame_id, T_of(tr))
        elif topic == a.info and K is None:
            K, cam_frame, img_wh = np.array(m.k).reshape(3, 3), m.header.frame_id, (m.width, m.height)
        elif a.depth and topic == a.depth_info and Kd is None:
            Kd, depth_frame = np.array(m.k).reshape(3, 3), m.header.frame_id
        elif a.depth and topic == a.depth:
            last_depth = (t, decode_compressed(m) if hasattr(m, "format") else
                          np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, : m.width].copy())
        elif topic == a.cloud:
            last_cloud = (t, cloud_xyz(m).astype(np.float32), m.header.frame_id)
            if pending is not None and abs(t - pending[0]) < 0.06:   # 영상 직후 점군이 더 가까우면 그것
                pending = (pending[0], pending[1], last_cloud, pending[3])
        elif topic == a.image and t0 is not None and t - t0 < a.skip_s:
            continue
        elif topic == a.image and t - last_t >= a.every_s and last_cloud is not None:
            if pending is not None:
                save(a.out, n, pending)
                n += 1
            pending = (t, decode_image(m), last_cloud, last_depth)
            last_t = t
    if pending is not None and n < a.max:
        save(a.out, n, pending)
        n += 1
    lidar_frame = last_cloud[2]
    T_cam_lidar = chain(edges, cam_frame, lidar_frame)
    T_base_cam = chain(edges, a.base, cam_frame)
    T_link_cam = chain(edges, a.link, cam_frame)   # 거꾸로 장착 보정(flip_correction)용
    extra = {}
    if a.depth and Kd is not None:
        extra = dict(Kd=Kd, T_depth_lidar=chain(edges, depth_frame, lidar_frame),
                     T_link_depth=chain(edges, a.link, depth_frame), depth_frame=depth_frame)
    np.savez(os.path.join(a.out, "calib.npz"), K=K, T_cam_lidar=T_cam_lidar, T_base_cam=T_base_cam,
             T_link_cam=T_link_cam, img_wh=np.array(img_wh), cam_frame=cam_frame, lidar_frame=lidar_frame,
             T_link_lidar=chain(edges, a.link, lidar_frame), **extra)
    print(f"frames {n}, K fx={K[0, 0]:.1f}, cam={cam_frame} lidar={lidar_frame}")
    print("T_cam_lidar t =", np.round(T_cam_lidar[:3, 3], 3), " T_base_cam t =", np.round(T_base_cam[:3, 3], 3))


def save(out, n, item):
    t_img, img, (t_pts, pts, _), dep = item
    extra = {} if dep is None else dict(depth=dep[1], t_depth=dep[0])
    np.savez_compressed(os.path.join(out, f"frame_{n:05d}.npz"), img=img, pts=pts, t_img=t_img, t_pts=t_pts, **extra)


if __name__ == "__main__":
    main()
