#!/usr/bin/env python3
"""/hunter_status 를 고정 control_mode 로 발행 — 챔버에서 RC/자율 상태 재현.

[횡단보도 시험 사본 2026-11-27] 원본 ~/scv_ws/tools/gazebo/hunter_status_pub.py 와 같고, linear_velocity 만 채운다.
원본은 항상 0 이라 BT(min_stop_s 를 /hunter_status.linear_velocity 로 재는 물리 정지 판정)가 시뮬에서 늘 '정지'로 본다.
속도 = /groundtruth/odom twist(p3d, world 프레임) 를 차량 기수 방향에 투영(전진 +, 후진 -). 정답 속도이므로 실차
엔코더보다 깨끗하다. 하니스는 SCV_HUNTER_STATUS_PUB 로 이 사본을 고른다(run_field_sequence_bt.sh).

behavior planner 의 합류 노드 재선택은 control_mode 3(RC) -> 1(CAN/자율)
전이로 발동한다. 실차 베이스가 내는 이 토픽이 챔버에 없으면 planner 가
게이트를 통째로 생략해(hunter_msgs ImportError 분기) 2026-08-06 수정이
동작하는지 확인할 수 없다.

사용: hunter_status_pub.py <control_mode> [--mode-file F]   # 0=대기 1=CAN(자율) 3=RC(수동)
  --mode-file F: 매 틱 F 의 정수를 읽어 모드를 바꾼다. 10/01: 모드마다 프로세스를 kill/재기동하면
  늦게 뜬 참여자가 간헐적으로 디스커버리되지 않아(Pod run3 bt3: 자율 전환 보고가 BT·base_mux 에 미도달)
  런이 RC 뒤에 멈췄다 — 한 프로세스가 끝까지 살며 파일로 전환한다.
"""
import os
import sys

import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node

from hunter_msgs.msg import HunterStatus


class Pub(Node):
    def __init__(self, mode: int, mode_file=None):
        # use_sim_time 은 rclpy 가 이미 선언해 둔다 — 다시 선언하면
        # ParameterAlreadyDeclaredException 으로 즉사한다. 값은 호출부에서
        # --ros-args -p use_sim_time:=true 로 넘긴다.
        super().__init__('hunter_status_sim')
        self.mode = mode
        self.mode_file = mode_file
        self.pub = self.create_publisher(HunterStatus, '/hunter_status', 10)
        self.v = 0.0
        self.v_t = None
        self.create_subscription(Odometry, '/groundtruth/odom', self._gt, 20)
        self.create_timer(0.1, self.tick)     # 실차 베이스와 같은 10 Hz
        self.get_logger().info(f'control_mode={mode} 발행 시작')

    def _gt(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        t = m.twist.twist.linear
        self.v = t.x * math.cos(yaw) + t.y * math.sin(yaw)
        self.v_t = self.get_clock().now()

    def tick(self):
        if self.mode_file and os.path.exists(self.mode_file):
            try:
                new = int(open(self.mode_file).read().strip() or self.mode)
            except ValueError:
                new = self.mode
            if new != self.mode:
                self.get_logger().info(f'control_mode {self.mode} -> {new}')
                self.mode = new
        m = HunterStatus()
        m.header.stamp = self.get_clock().now().to_msg()
        m.control_mode = self.mode
        # 정답이 0.5 s 넘게 끊기면 0(원본과 같은 값)으로 — 낡은 속도를 계속 내지 않는다
        if self.v_t is not None and (self.get_clock().now() - self.v_t).nanoseconds < 5e8:
            m.linear_velocity = float(self.v)
        self.pub.publish(m)


def main():
    args = sys.argv[1:]
    mode = int(args[0]) if args and args[0].lstrip('-').isdigit() else 1
    mode_file = args[args.index('--mode-file') + 1] if '--mode-file' in args else None
    rclpy.init(args=sys.argv)
    n = Pub(mode, mode_file)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass        # SIGINT/SIGTERM(하니스 종료) — 트레이스백 없이 끝낸다
    finally:
        n.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
