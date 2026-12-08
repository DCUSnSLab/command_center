#!/usr/bin/env python3
"""bag 재생 시험용 YOLO 검출 발행기 — 차량 ultralytics_ros2 대신 /yolo/detections(perception_interface/DetectionArray)를 낸다.

  source /opt/ros/humble/setup.bash && source <perception_interface 가 있는 install>/setup.bash
  PYTHONNOUSERSITE=1 ~/miniconda3/envs/xw_yolo/bin/python yolo_det_pub.py [--weights yolo11n.pt] [--conf 0.4]
      [--image /camera/camera/color/image_raw/compressed] [--log dets.jsonl]
압축(CompressedImage)·원본(Image) 모두 받는다. 헤더는 영상 헤더를 그대로 쓴다(융합 노드가 같은 stamp 로 낸다).
박스는 ultralytics_ros2 처럼 4점 Polygon, 사람(COCO 0)만. 처리가 밀리면 최신 영상만 처리한다(큐 1).
--log: 메시지마다 {stamp, boxes[[x1,y1,x2,y2,conf]]} 한 줄 — replay_check.py 가 융합 출력과 맞춰 본다.
"""
import argparse
import json

import cv2
import numpy as np
import rclpy
import rclpy.executors
from geometry_msgs.msg import Point32
from perception_interface.msg import DetectionArray, DetectionResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from ultralytics import YOLO


class YoloPub(Node):
    def __init__(self, a):
        super().__init__("yolo_det_pub")
        self.model = YOLO(a.weights)
        self.conf = a.conf
        self.log = open(a.log, "w") if a.log else None
        typ = CompressedImage if a.image.endswith("compressed") else Image
        self.create_subscription(typ, a.image, self.cb, qos_profile_sensor_data)
        self.pub = self.create_publisher(DetectionArray, "/yolo/detections", 5)
        self.n = 0

    def cb(self, m):
        if isinstance(m, CompressedImage):
            bgr = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)
        else:
            a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, : m.width * 3].reshape(m.height, m.width, 3)
            bgr = a if m.encoding.lower() == "bgr8" else np.ascontiguousarray(a[:, :, ::-1])
        r = self.model.predict(bgr, conf=self.conf, classes=[0], verbose=False)[0]
        out = DetectionArray()
        out.header = m.header
        out.model_name = "yolo11n"
        boxes = []
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            d = DetectionResult()
            d.header = m.header
            d.class_name = "person"
            d.confidence = float(c)
            d.bounding_box.points = [Point32(x=float(x), y=float(y), z=0.0)
                                     for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
            d.track_id = -1
            out.detections.append(d)
            boxes.append([round(float(v), 1) for v in (x1, y1, x2, y2)] + [round(float(c), 3)])
        self.pub.publish(out)
        if self.log:
            self.log.write(json.dumps({"stamp": m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, "boxes": boxes}) + "\n")
        self.n += 1
        if self.n % 300 == 0:
            self.get_logger().info(f"{self.n} frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--image", default="/camera/camera/color/image_raw/compressed")
    ap.add_argument("--log", default="")
    a, _ = ap.parse_known_args()
    rclpy.init()
    n = YoloPub(a)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if n.log:
            n.log.close()


if __name__ == "__main__":
    main()
