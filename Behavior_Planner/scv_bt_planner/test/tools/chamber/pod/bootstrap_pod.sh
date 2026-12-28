#!/bin/bash
# Pod 안에서 실행(ship_to_pod.sh 가 nohup 으로 띄움): 파이썬 의존(torch cu121 등) 설치 + 챔버에 필요한 패키지 빌드.
# 이미지 gazebo-desktop:stack2-20260901 기준(ROS 2 Humble·Gazebo 11·robot_localization·pcl 포함, torch/numba 없음, sudo 없음).
# 멱등: pip 는 설치돼 있으면 건너뛰고, colcon 은 바뀐 패키지만 다시 빌드한다. 로그 ~/bootstrap.log.
export PATH=$HOME/.local/bin:$PATH
source /opt/ros/humble/setup.bash     # set -u 보다 먼저: setup.bash 가 AMENT_TRACE_SETUP_FILES 미정의 참조로 죽는다(10/19 실측)
set -u
cd ~
echo "== pip start $(date)"
# numpy 는 반드시 1.25 미만으로 먼저 고정한다 — 시스템 scipy 1.8(apt) 이 numpy<1.25 ABI 라, pip 가 numba 의존으로 numpy 2.2 를
# ~/.local 에 넣으면 scipy.ndimage import 가 깨져 mppi_main_node·curb_detection_node 가 기동 즉시 죽는다(10/19 zone1 런 무효).
pip3 install --user -q "numpy<1.25" 2>&1 | tail -2
python3 -c 'import torch' 2>/dev/null || pip3 install --user -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -2
python3 -c 'import numba, zmq, utm, scipy' 2>/dev/null || pip3 install --user -q numba pyzmq utm scipy 2>&1 | tail -2
python3 -c 'import numpy,scipy.ndimage;print("numpy",numpy.__version__,"scipy.ndimage ok")' 2>&1 | tail -1
python3 -c 'import torch;print("torch",torch.__version__,"cuda",torch.cuda.is_available())' 2>&1 | tail -1
python3 -c 'import numba,zmq,utm,scipy;print("numba",numba.__version__,"zmq",zmq.__version__)' 2>&1 | tail -1

# robot_localization scv_dual_ekf.launch.py 는 with_fastlio:=false 여도 fast_lio 공유 디렉터리를 찾는다(없으면 런치 전체 실패 → EKF 미기동 →
# planner "현재 위치 미수신"). 실제 FAST-LIO(129 MB, livox 의존) 대신 스텁을 둔다. 진짜 fast_lio 가 있으면 건너뛴다.
if ! grep -rqs --include=package.xml "<name>fast_lio</name>" ~/vehicle_ws/src --exclude-dir=fast_lio_stub; then
  mkdir -p ~/vehicle_ws/src/third_party
  cp -r ~/bt_chamber/fast_lio_stub ~/vehicle_ws/src/third_party/ && echo "fast_lio stub -> src/third_party/fast_lio_stub"
fi

echo "== build start $(date)"
cd ~/vehicle_ws
export MAKEFLAGS=-j8
colcon build --packages-up-to scv_bt_planner simple_behavior_planner sequential_global_planner smppi local_costmap \
    pcd_ground_filter map_provider scv_global_planner robot_localization gmserver waypoint_manage fast_lio \
  --parallel-workers 3 --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DBTCPP_EXAMPLES=OFF \
    -DBTCPP_BUILD_TOOLS=OFF -DBTCPP_UNIT_TESTS=OFF \
  --event-handlers console_cohesion- status- 2>&1 | grep -E "^(Starting|Finished|Failed|Summary|Aborted)|error:|CMake Error"
echo "== build exit ${PIPESTATUS[0]} $(date)"
ls install | tr '\n' ' '; echo
grep -c "string  zone" install/map_interfaces/share/map_interfaces/msg/MapNode.msg 2>/dev/null | sed 's/^/MapNode.zone in install: /'
mkdir -p ~/scv_sim/bt_ab ~/bt_chamber/rec
echo BOOTSTRAP_DONE
