#!/usr/bin/env python3
"""모의 운전자 — 로컬 스모크 전용. BT 횡단보도 상태기(계약 §4)를 정답 위치로 흉내 내 /cmd_vel 을 직접 낸다.

목적은 판정기·감독기·fake_pcdet 파이프라인 검증이지 BT 시험이 아니다(Pod 런은 실제 bt_planner_node 를 쓴다).
점유 = model_states 의 ped 원이 폴리곤+0.5 와 겹침, 검출 = /pcdet/detections 의 Pedestrian 이 폴리곤+2.0 안(use_detections).
/bt/crosswalk_state(JSON, 계약 필드)와 30 s 대기 시 /blocked_assist_request 를 낸다.
"""
import json
import math
import os
import sys

import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xw_common import Route, load_scenario, point_poly_dist, yaw_of  # noqa: E402


class Mock(Node):
    def __init__(self):
        super().__init__("xw_mock_drive")
        d = load_scenario(self.declare_parameter("scenario_file", "").value)
        self.use_det = bool(self.declare_parameter("use_detections", True).value)
        self.blind = bool(self.declare_parameter("blind", False).value)   # 음성 대조: 보행자 무시
        self.poly = [tuple(p) for p in d["crosswalk"]["polygon"]]
        self.route = Route(d["route"])
        self.s_stop, self.goal = d["stop_line_s"], d["goal"]
        self.s_goal = self.route.cum[-1]
        self.st = "NONE"
        self.t_stop = None
        self.clear_since = None
        self.assist_sent = False
        self.gt = None
        self.peds = {}
        self.dets = []
        self.det_t = -1e9
        self.create_subscription(Odometry, "/groundtruth/odom", self.gt_cb, 20)
        self.create_subscription(ModelStates, "/gazebo/model_states", self.ms_cb, 10)
        self.create_subscription(MarkerArray, "/pcdet/detections", self.det_cb, 10)
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/bt/crosswalk_state", 10)
        self.assist = self.create_publisher(String, "/blocked_assist_request", 10)
        self.create_timer(0.05, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def gt_cb(self, m):
        p = m.pose.pose
        self.gt = (p.position.x, p.position.y, yaw_of(p.orientation))
        self.v_now = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)

    def ms_cb(self, m):
        self.peds = {n: (p.position.x, p.position.y, p.position.z) for n, p in zip(m.name, m.pose) if n.startswith("ped_")}

    def det_cb(self, m):
        if self.gt is None:
            return
        x, y, yaw = self.gt
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = x + 0.21 * c, y + 0.21 * s
        out = []
        for mk in m.markers:
            if mk.type == mk.TEXT_VIEW_FACING and mk.text.lower().startswith("pedestrian"):
                px, py = mk.pose.position.x, mk.pose.position.y
                out.append((mk.text.split()[-1], lx + px * c - py * s, ly + px * s + py * c))
        self.dets = out
        self.det_t = self.now()

    def tick(self):
        if self.gt is None:
            return
        t = self.now()
        x, y, yaw = self.gt
        s, lat = self.route.project(x, y)
        dist = self.s_stop - s
        occ = [n for n, (px, py, pz) in self.peds.items() if pz > -1 and point_poly_dist(px, py, self.poly) <= 0.5 + 0.25]
        det = [i for i, px, py in self.dets if point_poly_dist(px, py, self.poly) <= 2.0] \
            if self.use_det and t - self.det_t < 0.5 else []
        if self.blind:
            occ, det = [], []
        prev = self.st
        if self.st == "NONE" and dist <= 6.0:
            self.st = "APPROACH"
        elif self.st == "APPROACH" and dist <= 0.3:
            self.st, self.t_stop = "STOPPED", t
        if self.st == "STOPPED" and self.v_now > 0.05:
            self.t_stop = t          # 물리 정지부터 min_stop 을 센다(B 에 권고하는 방식)
        elif self.st == "STOPPED":
            if occ or det:
                self.clear_since = None
            elif self.clear_since is None:
                self.clear_since = t
            if t - self.t_stop >= 2.0 and self.clear_since is not None and t - self.clear_since >= 1.5:
                self.st = "CROSSING"
            elif t - self.t_stop >= 30.0 and not self.assist_sent:
                self.assist.publish(String(data="crosswalk wait timeout (mock)"))
                self.assist_sent = True
        elif self.st == "CROSSING" and s > 18.5 + 1.0:
            self.st = "NONE_DONE"
        if prev != self.st:
            self.get_logger().info(f"STATE {prev}->{self.st} t={t:.1f} s={s:.2f} occ={occ} det={det}")
        v = {"NONE": 0.8, "APPROACH": 0.5, "STOPPED": 0.0, "CROSSING": 0.5, "NONE_DONE": 0.8}[self.st]
        if self.s_goal - s < 0.3:
            v = 0.0
            if not getattr(self, "_done", False):
                self.get_logger().info(f"done t={t:.1f}")
                self._done = True
                raise SystemExit
        if self.st == "APPROACH":
            v = min(v, max(0.1, dist))
        tw = Twist()
        tw.linear.x = v
        tw.angular.z = max(-0.5, min(0.5, -1.5 * lat - 2.0 * math.atan2(math.sin(yaw), math.cos(yaw))))
        self.cmd.publish(tw)
        self.state_pub.publish(String(data=json.dumps(dict(
            state=self.st.replace("NONE_DONE", "NONE"), poly_id="C0000", dist_to_stop=round(dist, 3),
            occ_points=len(occ), peds=det, occ_unknown=None,
            still_s=round(t - self.t_stop, 2) if self.st == "STOPPED" else 0.0, stopped_s=round(t - self.t_stop, 2) if self.st == "STOPPED" else 0.0))))


def main():
    rclpy.init()
    n = Mock()
    try:
        rclpy.spin(n)
    except (SystemExit, KeyboardInterrupt):
        pass
    n.cmd.publish(Twist())


if __name__ == "__main__":
    main()
