#!/usr/bin/env python3
"""라이다 가시성 탐침 — /velodyne_points 에서 각 대상(ped_* 모델, actor) 주변 점 개수를 센다.

대상 위치: /gazebo/model_states(키네마틱 ped_*; actor 가 목록에 있으면 그것도). 목록에 actor 가 없으면 --actor x,y 로 준
고정 위치(근처 1.0 m 원)를 쓴다. 점은 라이다 프레임 → 세계(차량 정답 자세 ∘ 0.21,0,0.905; 평지 가정).
대상 xy 반경 r(기본 0.6) 안, 지면 위 0.2~2.0 m 의 점만 센다. N 프레임 동안 평균을 내고 JSON 한 줄로 끝낸다.
사용: lidar_probe.py [--frames 20] [--actor 6,2.5] [--topic /velodyne_points] --ros-args -p use_sim_time:=true
"""
import argparse
import json
import math
import sys

import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Probe(Node):
    def __init__(self, a):
        super().__init__("xw_lidar_probe")
        self.a = a
        self.targets = {}
        self.robot = None
        self.counts = {}
        self.frames = 0
        self.create_subscription(ModelStates, "/gazebo/model_states", self.ms, 10)
        self.create_subscription(Odometry, "/groundtruth/odom", self.gt, 10)
        self.create_subscription(PointCloud2, a.topic, self.pc, 5)

    def ms(self, m):
        t = {}
        for n, p in zip(m.name, m.pose):
            if n.startswith("ped_") or n.startswith("actor"):
                t[n] = (p.position.x, p.position.y, p.position.z)
        if self.a.actor and not any(k.startswith("actor") for k in t):
            x, y = map(float, self.a.actor.split(","))
            t["actor(fixed)"] = (x, y, 0.85)
        self.targets = t

    def gt(self, m):
        p = m.pose.pose
        self.robot = (p.position.x, p.position.y, p.position.z, yaw_of(p.orientation))

    def pc(self, m):
        if self.robot is None or not self.targets:
            return
        pts = point_cloud2.read_points_numpy(m, field_names=("x", "y", "z"), skip_nans=True)
        if pts.size == 0:
            return
        rx, ry, rz, yaw = self.robot
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly, lz = rx + 0.21 * c, ry + 0.21 * s, rz + 0.905
        wx = lx + pts[:, 0] * c - pts[:, 1] * s
        wy = ly + pts[:, 0] * s + pts[:, 1] * c
        wz = lz + pts[:, 2]
        for n, (tx, ty, tz) in self.targets.items():
            if tz < -1.0:
                continue
            actor = n.startswith("actor")
            r = 1.0 if actor else self.a.r
            zlo, zhi = (0.05, 3.0) if actor else (0.2, 2.0)   # actor 원점 높이는 메시마다 달라 넓게 본다
            sel = (np.hypot(wx - tx, wy - ty) < r) & (wz > zlo) & (wz < zhi)
            self.counts.setdefault(n, []).append(int(sel.sum()))
        self.frames += 1
        rr = np.hypot(pts[:, 0], pts[:, 1])
        self.rmax = max(getattr(self, "rmax", 0.0), float(rr.max()))
        if self.frames >= self.a.frames:
            # 거리대별 점 수(마지막 프레임) — gpu_ray 원거리 절단 확인용(ppub llvmpipe 에서 ~8.8 m 절단 실측 11-27)
            bins = {f"{lo}-{hi}": int(((rr >= lo) & (rr < hi)).sum()) for lo, hi in ((0, 6), (6, 9), (9, 12), (12, 20), (20, 30))}
            out = {n: dict(mean=round(float(np.mean(v)), 1), max=int(max(v)), pos=[round(q, 2) for q in self.targets.get(n, (0, 0, 0))])
                   for n, v in self.counts.items()}
            print("LIDAR_PROBE", json.dumps(dict(frames=self.frames, frame_id=m.header.frame_id,
                                                 n_points_last=int(pts.shape[0]), range_max=round(self.rmax, 2), range_bins=bins, robot=[round(q, 2) for q in self.robot],
                                                 targets=out)), flush=True)
            raise SystemExit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--actor", default="")
    ap.add_argument("--topic", default="/velodyne_points")
    ap.add_argument("--r", type=float, default=0.6)
    a = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    n = Probe(a)
    try:
        rclpy.spin(n)
    except (SystemExit, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
