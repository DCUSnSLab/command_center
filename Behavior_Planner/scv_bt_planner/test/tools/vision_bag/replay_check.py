#!/usr/bin/env python3
"""bag 재생 시험 점검: 융합 노드 출력(/xw/vision/detections)을 기록하고, 끝나면 yolo_det_pub.py 로그와 맞춰 요약한다.

  기록(시스템 파이썬 + ROS):  python3 replay_check.py record out.jsonl      (Ctrl-C 로 끝냄, use_sim_time)
  요약:                       python3 replay_check.py summary out.jsonl dets.jsonl [--fy 450.14]
기록 줄: {stamp, lat(=수신 시 /clock - stamp), peds[[text, x, y, z]]}
요약: 검출 메시지 대비 융합 메시지 비율, 지연, 박스 대비 위치를 낸 비율(lidar 'Pedestrian v*' / ground 'g*'),
      사람 1명 프레임의 base_link 거리 vs 박스 높이 거리(키 1.7 m) 상대 오차 — bag 오프라인 도구(yolo_fuse.py)와 같은 지표.
"""
import json
import sys

import numpy as np


def record(path):
    import rclpy
    import rclpy.executors
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from visualization_msgs.msg import Marker, MarkerArray

    class Rec(Node):
        def __init__(self):
            super().__init__("replay_check", parameter_overrides=[Parameter("use_sim_time", value=True)])
            self.fo = open(path, "w")
            self.create_subscription(MarkerArray, "/xw/vision/detections", self.cb, 10)

        def cb(self, m):
            now = self.get_clock().now().nanoseconds * 1e-9
            cubes = {k.id: k for k in m.markers if k.type == Marker.CUBE}
            peds, st = [], None
            for t in m.markers:
                if t.type == Marker.TEXT_VIEW_FACING and (t.id - 1000) in cubes:
                    c = cubes[t.id - 1000]
                    peds.append([t.text, c.pose.position.x, c.pose.position.y, c.pose.position.z])
                    st = c.header.stamp.sec + c.header.stamp.nanosec * 1e-9
            self.fo.write(json.dumps({"stamp": st, "now": now, "peds": peds}) + "\n")
            self.fo.flush()

    rclpy.init()
    n = Rec()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


def summary(vpath, dpath, fy=450.14):
    V = [json.loads(x) for x in open(vpath)]
    D = [json.loads(x) for x in open(dpath)]
    nb = sum(len(d["boxes"]) for d in D)
    nv = sum(len(v["peds"]) for v in V)
    lid = sum(1 for v in V for p in v["peds"] if not p[0].split()[-1].startswith("g"))
    print(f"검출 메시지 {len(D)} → 융합 메시지 {len(V)} ({len(V) / max(1, len(D)):.0%}), 사람 박스 {nb} → 위치 {nv} "
          f"(lidar {lid}, ground {nv - lid}, lost {nb - nv})")
    byst = {round(d["stamp"], 3): d for d in D}
    lat = [v["now"] - v["stamp"] for v in V if v["stamp"]]
    if lat:
        print(f"지연(/clock - 영상 stamp, 사람 있는 메시지): 중앙 {np.median(lat) * 1e3:.0f} ms, 95% {np.percentile(lat, 95) * 1e3:.0f} ms")
    rel = []
    for v in V:
        if len(v["peds"]) != 1 or v["stamp"] is None:
            continue
        d = byst.get(round(v["stamp"], 3))
        if d is None or len(d["boxes"]) != 1:
            continue
        x1, y1, x2, y2, _ = d["boxes"][0]
        ds = fy * 1.7 / max(1.0, y2 - y1)
        dist = float(np.hypot(v["peds"][0][1], v["peds"][0][2]))
        rel.append((dist - ds) / ds)
    rel = np.array(rel)
    if len(rel):
        print(f"1인 프레임 {len(rel)}: |rel|<15% {np.mean(abs(rel) < .15):.0%}, <30% {np.mean(abs(rel) < .3):.0%}, "
              f">50% {int((abs(rel) > .5).sum())}, 중앙 {np.median(rel):+.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        fy = float(sys.argv[sys.argv.index("--fy") + 1]) if "--fy" in sys.argv else 450.14
        summary(sys.argv[2], sys.argv[3], fy)
