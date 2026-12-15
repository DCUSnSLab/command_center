#!/usr/bin/env python3
# 사용(ROS·perception_interface 를 source 한 셸, 도메인은 따로):
#   python3 scripts/xw_vision_fusion.py --ros-args -p out_frame:=map &
#   python3 test/tools/vision_bag/fusion_blind_check.py      → FUSION_BLIND_TEST OK
"""xw_vision_fusion 12-10 수정 확인: 위치 추정을 못 돌리는 동안(camera_info·TF 없음) 사람 유무와 상관없이 아무것도 내지 않는다
(빈 배열도 BT 에는 '비전 신선·시야 안 사람 없음'이다). camera_info+TF 가 생기면 사람은 위치로(지면 대체), 사람이 없으면
빈 배열(생존 신호)을 낸다."""
import sys, time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point32, TransformStamped
from sensor_msgs.msg import CameraInfo
from visualization_msgs.msg import MarkerArray
from tf2_ros import StaticTransformBroadcaster
from perception_interface.msg import DetectionArray, DetectionResult

rclpy.init()
n = Node("blind_test")
got = []
n.create_subscription(MarkerArray, "/xw/vision/detections", lambda m: got.append(len(m.markers)), 10)
det = n.create_publisher(DetectionArray, "/yolo/detections", 5)
info = n.create_publisher(CameraInfo, "/camera/camera/color/camera_info", 10)


def spin(s):
    t0 = time.time()
    while time.time() - t0 < s:
        rclpy.spin_once(n, timeout_sec=0.05)


def send(person, k=5):
    for _ in range(k):
        m = DetectionArray()
        m.header.stamp = n.get_clock().now().to_msg()
        m.header.frame_id = "camera_color_optical_frame"
        if person:
            d = DetectionResult()
            d.class_name, d.confidence, d.track_id = "person", 0.9, 3
            d.bounding_box.points = [Point32(x=300.0, y=200.0), Point32(x=340.0, y=200.0), Point32(x=340.0, y=400.0),
                                     Point32(x=300.0, y=400.0)]
            m.detections = [d]
        det.publish(m)
        spin(0.1)


t0 = time.time()
while det.get_subscription_count() == 0 and time.time() - t0 < 15:
    spin(0.2)
ok = True
got.clear(); send(False); spin(0.5)
print("1 사람 없음, camera_info 없음:", got); ok &= len(got) == 0
got.clear(); send(True); spin(0.5)
print("2 사람 있음, camera_info 없음:", got); ok &= len(got) == 0
ci0 = CameraInfo(); ci0.header.frame_id = "camera_color_optical_frame"; ci0.width, ci0.height = 640, 480   # K = 0(미보정 드라이버)
for _ in range(3):
    info.publish(ci0); spin(0.1)
got.clear(); send(True); spin(0.5)
print("2b 사람 있음, camera_info K=0:", got); ok &= len(got) == 0
ci = CameraInfo(); ci.header.frame_id = "camera_color_optical_frame"; ci.width, ci.height = 640, 480
ci.k = [400.0, 0.0, 320.0, 0.0, 400.0, 240.0, 0.0, 0.0, 1.0]
for _ in range(3):
    info.publish(ci); spin(0.1)
got.clear(); send(True); spin(0.5)
print("3 사람 있음, camera_info 있음·TF 없음:", got); ok &= len(got) == 0
got.clear()
for k in range(6):
    send(k % 2 == 0, 1)
spin(0.5)
print("3b 사람 있음·없음 번갈아, TF 없음:", got); ok &= len(got) == 0
br = StaticTransformBroadcaster(n)
def tr(parent, child, x=0.0, y=0.0, z=0.0, q=(0.0, 0.0, 0.0, 1.0)):
    t = TransformStamped(); t.header.stamp = n.get_clock().now().to_msg(); t.header.frame_id, t.child_frame_id = parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, y, z
    t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
    return t
br.sendTransform([tr("map", "base_link"), tr("base_link", "camera_link", 0.3, 0.0, 1.0),
                  tr("camera_link", "camera_color_optical_frame", q=(-0.5, 0.5, -0.5, 0.5))])
spin(1.0)
got.clear(); send(True); spin(0.5)
print("4 사람 있음, camera_info·TF 있음(점군 없음 → 지면 대체):", got); ok &= len(got) > 0 and max(got) == 2
got.clear(); send(False); spin(0.5)
print("5 사람 없음, camera_info·TF 있음(생존 신호):", got); ok &= len(got) > 0 and max(got) == 0
print("FUSION_BLIND_TEST", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
