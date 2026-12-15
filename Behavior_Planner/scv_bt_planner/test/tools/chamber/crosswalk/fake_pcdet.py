#!/usr/bin/env python3
"""가짜 jay_tracker 검출기 — Gazebo 정답 보행자 위치를 /pcdet/detections 와 같은 형식으로 낸다(검출 보강 시험용).

형식(OpenPCDet tools/ros2_tracker.py publish_markers 와 같다):
  visualization_msgs/MarkerArray, 프레임 = 라이다 프레임(기본 'velodyne'), 대상마다
    CUBE  ns='tracked_obj' id=tid           pose=박스 중심, scale=(dx,dy,dz), 노랑(보행자), lifetime 0.6 s
    TEXT_VIEW_FACING ns='ids' id=tid+1000   text="<ClassName> <tid>", 박스 위 0.5 m, lifetime 0.6 s
  대상이 없어도 매 주기 빈 MarkerArray 를 낸다(실 트래커도 프레임마다 발행).
입력: /gazebo/model_states(gazebo_ros_state 플러그인) 의 이름이 ped_prefix 로 시작하는 모델, /groundtruth/odom(차량 base_link 정답).
  모델 z < hidden_z_below 면 숨김(지하) — 내지 않는다. max_range 밖도 내지 않는다.
라이다 자세 = 차량 정답 자세 ∘ (lidar_offset_xyz, URDF velodyne_joint 0.21 0 0.905). 수신측(BT)은 자기 TF(map←velodyne)로
변환하므로 위치추정 오차만큼 어긋난 자리가 되는데, 실차와 같은 성격이다.
파라미터: rate(10), class_name('Pedestrian'), track_id_base(0: ped_1 → id 1), position_noise(0 m), drop_prob(0),
  box_size([0.6,0.6,1.7]), enable(true — false 면 빈 배열만 낸다).
가짜 비전(11-28, xw_vision_fusion.py 대역): fov_deg > 0 이면 카메라 시야 부채꼴(카메라 원점 fov_origin_xyz = URDF camera_link
  0.405 0 0.585, 차량 정면 기준 ±fov_deg/2, min_range..max_range) 안 보행자만 낸다. 예:
  -p topic:=/xw/vision/detections -p fov_deg:=86 -p max_range:=15.0 (BT vision.fov_deg 80 보다 넓게 — 부채꼴 경계 보행자도 보임)
사용: fake_pcdet.py --ros-args -p use_sim_time:=true
"""
import math
import random

import rclpy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def world_to_lidar(px, py, pz, rx, ry, rz, ryaw, off):
    """세계 점 → 라이다 프레임(차량 roll/pitch 무시: 평지)."""
    c, s = math.cos(ryaw), math.sin(ryaw)
    lx, ly = rx + off[0] * c - off[1] * s, ry + off[0] * s + off[1] * c
    lz = rz + off[2]
    dx, dy = px - lx, py - ly
    return dx * c + dy * s, -dx * s + dy * c, pz - lz


class FakePcdet(Node):
    def __init__(self):
        super().__init__("fake_pcdet")   # 노드 이름은 --ros-args -r __node:=fake_vision 으로 바꿔 띄운다
        self.frame = self.declare_parameter("lidar_frame", "velodyne").value
        self.off = list(self.declare_parameter("lidar_offset_xyz", [0.21, 0.0, 0.905]).value)
        self.prefix = self.declare_parameter("ped_prefix", "ped_").value
        self.cls = self.declare_parameter("class_name", "Pedestrian").value
        self.id_base = int(self.declare_parameter("track_id_base", 0).value)
        self.max_range = float(self.declare_parameter("max_range", 20.0).value)
        self.noise = float(self.declare_parameter("position_noise", 0.0).value)
        self.drop = float(self.declare_parameter("drop_prob", 0.0).value)
        self.box = list(self.declare_parameter("box_size", [0.6, 0.6, 1.7]).value)
        self.hidden_z = float(self.declare_parameter("hidden_z_below", -1.0).value)
        self.enable = bool(self.declare_parameter("enable", True).value)
        self.fov = math.radians(float(self.declare_parameter("fov_deg", 0.0).value))
        self.fov_off = list(self.declare_parameter("fov_origin_xyz", [0.405, 0.0, 0.585]).value)
        self.min_range = float(self.declare_parameter("min_range", 0.0).value)
        rate = float(self.declare_parameter("rate", 10.0).value)
        topic = self.declare_parameter("topic", "/pcdet/detections").value
        self.peds = {}
        self.robot = None
        self.create_subscription(ModelStates, "/gazebo/model_states", self.ms_cb, 10)
        self.create_subscription(Odometry, "/groundtruth/odom", self.gt_cb, 20)
        self.pub = self.create_publisher(MarkerArray, topic, 10)
        self.create_timer(1.0 / rate, self.tick)
        self.n_pub = 0
        self.n_obj = 0
        self.get_logger().info(f"{self.get_name()} -> {topic} frame={self.frame} class={self.cls} enable={self.enable}"
                               f" fov={math.degrees(self.fov):.0f}deg range={self.min_range}..{self.max_range}")

    def ms_cb(self, m):
        d = {}
        for name, pose in zip(m.name, m.pose):
            if name.startswith(self.prefix):
                d[name] = (pose.position.x, pose.position.y, pose.position.z, yaw_of(pose.orientation))
        self.peds = d

    def gt_cb(self, m):
        p = m.pose.pose
        self.robot = (p.position.x, p.position.y, p.position.z, yaw_of(p.orientation))

    def tid(self, name):
        tail = name[len(self.prefix):]
        try:
            return self.id_base + int(tail)
        except ValueError:
            return self.id_base + (abs(hash(name)) % 900) + 100

    def tick(self):
        stamp = self.get_clock().now().to_msg()
        ma = MarkerArray()
        if self.enable and self.robot is not None:
            rx, ry, rz, ryaw = self.robot
            for name, (px, py, pz, pyaw) in sorted(self.peds.items()):
                if pz < self.hidden_z:
                    continue
                if self.drop > 0 and random.random() < self.drop:
                    continue
                if self.noise > 0:
                    px += random.gauss(0, self.noise)
                    py += random.gauss(0, self.noise)
                x, y, z = world_to_lidar(px, py, pz, rx, ry, rz, ryaw, self.off)
                if self.fov > 0:
                    cx, cy, _ = world_to_lidar(px, py, pz, rx, ry, rz, ryaw, self.fov_off)
                    r = math.hypot(cx, cy)
                    if r < self.min_range or r > self.max_range or abs(math.atan2(cy, cx)) > self.fov / 2:
                        continue
                elif math.hypot(x, y) > self.max_range:
                    continue
                yaw = pyaw - ryaw
                tid = self.tid(name)
                b = Marker()
                b.header.frame_id, b.header.stamp = self.frame, stamp
                b.ns, b.id, b.type, b.action = "tracked_obj", tid, Marker.CUBE, Marker.ADD
                b.pose.position.x, b.pose.position.y, b.pose.position.z = x, y, z
                b.pose.orientation.z, b.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                b.scale.x, b.scale.y, b.scale.z = map(float, self.box)
                b.color.r, b.color.g, b.color.b, b.color.a = 1.0, 1.0, 0.0, 0.8
                b.lifetime = Duration(seconds=0.6).to_msg()
                ma.markers.append(b)
                t = Marker()
                t.header.frame_id, t.header.stamp = self.frame, stamp
                t.ns, t.id, t.type, t.action = "ids", tid + 1000, Marker.TEXT_VIEW_FACING, Marker.ADD
                t.pose.position.x, t.pose.position.y = x, y
                t.pose.position.z = z + float(self.box[2]) / 2 + 0.5
                t.pose.orientation.w = 1.0
                t.scale.z, t.text = 0.5, f"{self.cls} {tid}"
                t.color.r = t.color.g = t.color.b = t.color.a = 1.0
                t.lifetime = Duration(seconds=0.6).to_msg()
                ma.markers.append(t)
                self.n_obj += 1
        self.pub.publish(ma)
        self.n_pub += 1
        if self.n_pub % 100 == 0:
            self.get_logger().info(f"published {self.n_pub} arrays, {self.n_obj} detections total")


def main():
    rclpy.init()
    n = FakePcdet()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
