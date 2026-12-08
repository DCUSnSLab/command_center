# fast_lio 스텁 런치 — 챔버에서는 with_fastlio:=false 라 포함되지 않는다. 포함돼도 아무 노드를 띄우지 않고 경고만 남긴다.
from launch import LaunchDescription
from launch.actions import LogInfo


def generate_launch_description():
    return LaunchDescription([
        LogInfo(msg='[fast_lio stub] 실제 FAST-LIO 가 아니다 — /odometry/fast_lio 는 sim_relays 가 대체한다'),
    ])
