#!/usr/bin/env python3
"""실차 bag 재생 + 가상 횡단보도로 BT 횡단보도 상태기를 돌리는 시나리오 노드 (시스템 파이썬 + ROS).

bag 에는 경로·semantic 지도·/goal_status 가 없다. 이 노드가 채운다:
  - /map_provider_node/utm (datum, latched), /map_provider_node/semantic (crosswalk 폴리곤, latched, map 프레임)
  - /planned_path_detailed: 녹화 궤적(map)을 node_spacing_m 간격 노드로(UTM = datum + map)
  - /goal_status: BT 현재 목표(/bt/multiple_waypoints) 도달·통과 판정(goal_status_synth.py 와 같은 규칙)
  - /tf_static: bag 첫머리 정적 TF 재발행(--start-offset 재생은 시작 전 /tf_static 을 건너뛴다)
그리고 /bt/crosswalk_state·/bt/behavior·/bt/pause_command 를 /clock(bag 시각) 기준으로 기록한다.

  python3 xw_bag_scenario.py <scenario.json> <out_dir>
scenario.json: {"traj": "traj.npy"(t,x,y[,h] map), "t_from": s, "tf_static_bag": "bag_0.mcap",
                "polygons": [{"id": "CW-A", "center": [x,y], "heading_deg": h, "along_m": 4, "across_m": 8}, ...]}
"""
import json
import math
import os
import sys

import numpy as np
import rclpy
import rclpy.executors
from geometry_msgs.msg import Point32
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from tf2_ros import StaticTransformBroadcaster
from command_center_interfaces.msg import ControllerGoalStatus, MultipleWaypoints, PauseCommand, PlannedPath
from map_interfaces.msg import GraphLayer, MapLink, MapNode, SemanticLayer, SemanticPolygon, UtmLayer

OE, ON = 482278.238, 3974410.535   # 임의 datum (map = UTM - datum)


def rect(cx, cy, hdg, along, across):
    c, s = math.cos(hdg), math.sin(hdg)
    pts = []
    for a, b in ((-along / 2, -across / 2), (along / 2, -across / 2), (along / 2, across / 2), (-along / 2, across / 2)):
        pts.append((cx + c * a - s * b, cy + s * a + c * b))
    return pts


def static_tfs(bag):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    r.set_filter(rosbag2_py.StorageFilter(topics=["/tf_static"]))
    out = {}
    while r.has_next():
        _, d, _ = r.read_next()
        for tr in deserialize_message(d, TFMessage).transforms:
            out[tr.child_frame_id] = tr
        if len(out) >= 26:
            break
    return list(out.values())


class Scenario(Node):
    def __init__(self, sc, out):
        super().__init__("xw_bag_scenario", parameter_overrides=[Parameter("use_sim_time", value=True)])
        lat = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.datum_pub = self.create_publisher(UtmLayer, "/map_provider_node/utm", lat)
        self.sem_pub = self.create_publisher(SemanticLayer, "/map_provider_node/semantic", lat)
        self.path_pub = self.create_publisher(PlannedPath, "/planned_path_detailed", 10)
        self.goal_pub = self.create_publisher(ControllerGoalStatus, "/goal_status", 10)
        self.stf = StaticTransformBroadcaster(self)
        T = np.load(sc["traj"])
        T = T[T[:, 0] >= T[0, 0] + sc.get("t_from", 0.0)] if sc.get("t_from_is_rel") else T[T[:, 0] >= sc.get("t_from", 0.0)]
        nodes, last = [], None
        for row in T:
            p = (float(row[1]), float(row[2]))
            if last is None or math.hypot(p[0] - last[0], p[1] - last[1]) >= sc.get("node_spacing_m", 2.0):
                nodes.append(p)
                last = p
        self.nodes = nodes
        self.ids = [f"N{i + 1:04d}" for i in range(len(nodes))]
        self.polys = sc["polygons"]
        self.goal_id, self.pose = None, None
        self.thr, self.passed_max = 1.6, 8.0
        self.create_subscription(MultipleWaypoints, "/bt/multiple_waypoints", self.wp_cb, 10)
        self.create_subscription(Odometry, sc.get("position_topic", "/global_pose"), self.pose_cb, 10)
        self.out = open(os.path.join(out, "bt_log.jsonl"), "w")
        for topic, typ in (("/bt/crosswalk_state", String), ("/bt/behavior", String), ("/bt/pause_command", PauseCommand)):
            self.create_subscription(typ, topic, lambda m, t=topic: self.log(t, m), 10)
        self.tfs = static_tfs(sc["tf_static_bag"]) if sc.get("tf_static_bag") else []
        self.sent = 0
        self.create_timer(0.1, self.tick)
        rings = [dict(p, ring=rect(*p["center"], math.radians(p["heading_deg"]), p["along_m"], p["across_m"]))
                 for p in self.polys]
        json.dump({"nodes": nodes, "ids": self.ids, "polygons": rings},
                  open(os.path.join(out, "scenario_resolved.json"), "w"))

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def log(self, topic, m):
        if isinstance(m, String):
            data = m.data
        else:
            data = {"pause_sec": m.pause_duration, "reason": m.reason, "node_id": m.node_id}
        self.out.write(json.dumps({"t": self.now_s(), "topic": topic, "data": data}) + "\n")
        self.out.flush()

    def wp_cb(self, m):
        self.goal_id = m.current_goal.header.frame_id

    def pose_cb(self, m):
        q = m.pose.pose.orientation
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y,
                     math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def send_static(self):
        u = UtmLayer()
        u.utm_zone, u.zone_letter, u.northern = 52, "S", True
        u.origin_easting, u.origin_northing = OE, ON
        self.datum_pub.publish(u)
        sl = SemanticLayer()
        for p in self.polys:
            sp = SemanticPolygon()
            sp.id, sp.class_name, sp.traversable, sp.priority = p["id"], "crosswalk", True, 35
            ring = rect(*p["center"], math.radians(p["heading_deg"]), p["along_m"], p["across_m"])
            sp.exterior.points = [Point32(x=float(x), y=float(y), z=0.0) for x, y in ring + [ring[0]]]
            sp.area_sqm = float(p["along_m"] * p["across_m"])
            sl.polygons.append(sp)
        self.sem_pub.publish(sl)
        if self.tfs:
            self.stf.sendTransform(self.tfs)

    def send_path(self):
        p = PlannedPath()
        p.header.stamp = self.get_clock().now().to_msg()
        p.path_id, p.goal_node_id = "bag_replay", self.ids[-1]
        g = GraphLayer()
        for i, (nid, (x, y)) in enumerate(zip(self.ids, self.nodes)):
            n = MapNode()
            n.id, n.node_type, n.easting, n.northing, n.source = nid, 1, OE + x, ON + y, "gps"
            j = min(i + 1, len(self.nodes) - 1)
            k = max(j - 1, 0)
            n.heading_deg = math.degrees(math.atan2(self.nodes[j][1] - self.nodes[k][1], self.nodes[j][0] - self.nodes[k][0]))
            g.nodes.append(n)
        for i in range(len(self.ids) - 1):
            ln = MapLink()
            ln.id, ln.from_node_id, ln.to_node_id = f"L{i}", self.ids[i], self.ids[i + 1]
            ln.length = math.hypot(self.nodes[i + 1][0] - self.nodes[i][0], self.nodes[i + 1][1] - self.nodes[i][1])
            g.links.append(ln)
        p.path_data = g
        self.path_pub.publish(p)

    def tick(self):
        if self.sent < 3 and self.pose is not None:   # 차량 위치가 들어온 뒤(bag 재생 시작) 정적 입력·경로를 몇 번
            self.send_static()
            self.send_path()
            self.sent += 1
        if self.goal_id in self.ids and self.pose is not None:
            i = self.ids.index(self.goal_id)
            gx, gy = self.nodes[i]
            x, y, h = self.pose
            d = math.hypot(gx - x, gy - y)
            behind = (gx - x) * math.cos(h) + (gy - y) * math.sin(h) < 0
            last = i == len(self.ids) - 1
            reached = d <= self.thr or (behind and d < self.passed_max and not last)
            m = ControllerGoalStatus()
            m.header.stamp = self.get_clock().now().to_msg()
            m.goal_id, m.distance_to_goal, m.goal_reached = self.goal_id, float(d), bool(reached)
            m.status_code = 1 if reached else 0
            self.goal_pub.publish(m)


def main():
    sc = json.load(open(sys.argv[1]))
    os.makedirs(sys.argv[2], exist_ok=True)
    rclpy.init()
    n = Scenario(sc, sys.argv[2])
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
