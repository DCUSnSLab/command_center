#!/usr/bin/env python3
"""횡단보도 보행자 감독기 — crosswalk.scenario.json 의 시나리오(X0~X3) 스케줄대로 키네마틱 보행자 모델을 움직인다.

ped_director.py 패턴(시뮬 시간, rclpy 타이머)을 따르되 생성/삭제 대신 월드에 미리 넣어 둔 모델(ped_1, ped_2)을
/gazebo/set_entity_state 로 옮긴다(월드에 gazebo_ros_state 플러그인 필요 — gen_crosswalk.py 가 넣는다).
쓰지 않는 보행자는 지하(hide_z)에 둔다. 차량 진행거리 s 는 /groundtruth/odom 을 경로에 투영해 잰다.

발행: /xw/peds (std_msgs/String JSON {t, peds:[{model,x,y,phase,visible}]}, 5 Hz) — 판정기·로그용.
로그: 위상 전이마다 한 줄(XW_PED ...).
사용: xw_ped_director.py --ros-args -p use_sim_time:=true -p scenario_file:=<crosswalk.scenario.json> -p scenario:=X1
"""
import json
import math
import os
import sys

import rclpy
from rclpy.executors import ExternalShutdownException
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import SetEntityState
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xw_common import Route, load_scenario  # noqa: E402


class Ped:
    def __init__(self, spec, hide_z, height):
        self.model = spec["model"]
        self.start = spec.get("start", "t0")
        self.visible_before = bool(spec.get("visible_before_start", False))
        self.phases = list(spec.get("phases", []))
        self.hide_z, self.height = hide_z, height
        first = next((p["walk"][0] for p in self.phases if "walk" in p), [0.0, 0.0])
        self.x, self.y = float(first[0]), float(first[1])
        self.visible = self.visible_before
        self.started = False
        self.idx = -1            # 현재 위상
        self.ph_t0 = None
        self.walk_i = 0
        self.stop_seen_t = None
        self.done = False
        self.yaw = 0.0

    def phase_name(self):
        if not self.started:
            return "pending"
        if self.done:
            return "done"
        return next(iter(self.phases[self.idx])) if 0 <= self.idx < len(self.phases) else "done"


class Director(Node):
    def __init__(self):
        super().__init__("xw_ped_director")
        path = self.declare_parameter("scenario_file", "").value
        self.scn_id = self.declare_parameter("scenario", "X0").value
        self.rate = float(self.declare_parameter("rate", 20.0).value)
        doc = load_scenario(path)
        sc = doc["scenarios"].get(self.scn_id) or doc["scenarios"].get(self.scn_id.rstrip("abz"))
        if sc is None:
            raise SystemExit(f"unknown scenario {self.scn_id}")
        self.route = Route(doc["route"])
        self.s_stop = float(doc["stop_line_s"])
        self.s_entry = float(doc["entry_s"])
        pd = doc["ped"]
        self.hide_z, self.height = float(pd["hide_z"]), float(pd["height"])
        self.peds = [Ped(p, self.hide_z, self.height) for p in sc.get("peds", [])]
        self.all_models = list(pd["models"])
        self.veh = None          # (s, speed)
        self.still_since = None
        self.create_subscription(Odometry, "/groundtruth/odom", self.gt_cb, 20)
        self.pub = self.create_publisher(String, "/xw/peds", 10)
        self.cli = self.create_client(SetEntityState, "/gazebo/set_entity_state")
        self.pending = 0
        self.t0 = None
        self.last_pub = -1.0
        self.hidden_init = False
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f"XW_PED scenario={self.scn_id} peds={[p.model for p in self.peds]} "
                               f"stop_line_s={self.s_stop} entry_s={self.s_entry}")

    # ---- 차량
    def gt_cb(self, m):
        p = m.pose.pose.position
        s, _ = self.route.project(p.x, p.y)
        v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.veh = (s, v)
        if v < 0.05:
            if self.still_since is None:
                self.still_since = t
        else:
            self.still_since = None
        self.veh_t = t

    def vehicle_stopped_near_line(self):
        if self.veh is None or self.still_since is None:
            return False
        s, _ = self.veh
        return (self.s_stop - 3.0 <= s <= self.s_entry) and (self.veh_t - self.still_since >= 0.5)

    # ---- 위상 실행
    def log(self, ped, t, msg):
        self.get_logger().info(f"XW_PED t={t:.1f} {ped.model} {msg} pos=({ped.x:.2f},{ped.y:.2f})"
                               + (f" veh_s={self.veh[0]:.2f} v={self.veh[1]:.2f}" if self.veh else ""))

    def next_phase(self, ped, t):
        ped.idx += 1
        ped.ph_t0 = t
        ped.walk_i = 0
        ped.stop_seen_t = None
        if ped.idx >= len(ped.phases):
            ped.done = True
            self.log(ped, t, "phases done")
            return
        ph = ped.phases[ped.idx]
        if "hide" in ph:
            ped.visible = False
            self.log(ped, t, "hide")
            self.next_phase(ped, t)
            return
        if "walk" in ph:
            ped.visible = True
            # 첫 점으로 순간이동(이미 거기 있으면 무변화)
            ped.x, ped.y = map(float, ph["walk"][0])
            ped.walk_i = 1
        self.log(ped, t, f"phase {ped.idx} {ph}")

    def step(self, ped, t, dt):
        if ped.done:
            return
        if not ped.started:
            st = ped.start
            go = st == "t0" or (isinstance(st, dict) and self.veh is not None
                                and self.veh[0] >= float(st.get("vehicle_s_ge", 1e9)))
            if go:
                ped.started = True
                self.log(ped, t, f"start ({st})")
                self.next_phase(ped, t)
            return
        ph = ped.phases[ped.idx]
        if "walk" in ph:
            pts, v = ph["walk"], float(ph.get("speed", 1.0))
            rem = v * dt
            while rem > 0 and ped.walk_i < len(pts):
                tx, ty = map(float, pts[ped.walk_i])
                d = math.hypot(tx - ped.x, ty - ped.y)
                if d > 1e-6:
                    ped.yaw = math.atan2(ty - ped.y, tx - ped.x)
                if d <= rem:
                    ped.x, ped.y = tx, ty
                    rem -= d
                    ped.walk_i += 1
                else:
                    ped.x += (tx - ped.x) * rem / d
                    ped.y += (ty - ped.y) * rem / d
                    rem = 0
            if ped.walk_i >= len(pts):
                self.next_phase(ped, t)
        elif "wait_s" in ph:
            if t - ped.ph_t0 >= float(ph["wait_s"]):
                self.next_phase(ped, t)
        elif "wait_vehicle_stop" in ph:
            w = ph["wait_vehicle_stop"]
            if ped.stop_seen_t is None:
                if self.vehicle_stopped_near_line():
                    ped.stop_seen_t = t
                    self.log(ped, t, f"vehicle stopped near line — hold {w.get('hold_s')} s")
                elif t - ped.ph_t0 >= float(w.get("timeout_s", 120.0)):
                    ped.stop_seen_t = t
                    self.log(ped, t, "vehicle stop timeout — hold from now")
            elif t - ped.stop_seen_t >= float(w.get("hold_s", 0.0)):
                self.next_phase(ped, t)
        else:
            self.next_phase(ped, t)

    def send(self, model, x, y, z, yaw):
        if not self.cli.service_is_ready() or self.pending > 6:
            return
        st = EntityState()
        st.name = model
        st.pose.position.x, st.pose.position.y, st.pose.position.z = float(x), float(y), float(z)
        st.pose.orientation.z, st.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        st.reference_frame = "world"
        req = SetEntityState.Request()
        req.state = st
        self.pending += 1
        self.cli.call_async(req).add_done_callback(self._done)

    def _done(self, _f):
        self.pending -= 1

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now <= 0:
            return
        if self.t0 is None:
            self.t0 = now
            self.prev = now
        t = now - self.t0
        dt = max(0.0, min(0.5, now - self.prev))
        self.prev = now
        if not self.hidden_init and self.cli.service_is_ready():
            # 시나리오에 없는 모델은 지하에 고정
            used = {p.model for p in self.peds}
            for i, m in enumerate(self.all_models):
                if m not in used:
                    self.send(m, -6.0 + 2.0 * i, -12.0, self.hide_z, 0.0)
            self.hidden_init = True
        out = []
        for p in self.peds:
            self.step(p, t, dt)
            z = self.height / 2 if p.visible else self.hide_z
            self.send(p.model, p.x, p.y, z, p.yaw)
            out.append(dict(model=p.model, x=round(p.x, 3), y=round(p.y, 3), phase=p.phase_name(),
                            visible=p.visible))
        if t - self.last_pub >= 0.2:
            self.last_pub = t
            self.pub.publish(String(data=json.dumps(dict(t=round(t, 2), scenario=self.scn_id, peds=out))))


def main():
    rclpy.init()
    n = Director()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
