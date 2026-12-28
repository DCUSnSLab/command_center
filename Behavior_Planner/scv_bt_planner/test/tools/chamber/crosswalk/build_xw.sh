#!/bin/bash
# Pod 안에서 실행(ship_crosswalk.sh 가 nohup 으로 띄움): 횡단보도 작업에 바뀐 패키지만 다시 빌드한다.
# bootstrap_pod.sh 와 같은 cmake 인자. 로그 ~/xw_build.log, 끝에 XW_BUILD_DONE.
export PATH=$HOME/.local/bin:$PATH
source /opt/ros/humble/setup.bash
set -u
cd ~/vehicle_ws
export MAKEFLAGS=-j8
echo "== xw build start $(date)"
colcon build --packages-up-to scv_bt_planner map_provider sequential_global_planner \
  --parallel-workers 3 --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DBTCPP_EXAMPLES=OFF \
    -DBTCPP_BUILD_TOOLS=OFF -DBTCPP_UNIT_TESTS=OFF \
  --event-handlers console_cohesion- status- 2>&1 | grep -E "^(Starting|Finished|Failed|Summary|Aborted)|error:|CMake Error"
echo "== xw build exit ${PIPESTATUS[0]} $(date)"
grep -c "crosswalk" install/scv_bt_planner/share/scv_bt_planner/config/bt_planner_params.yaml 2>/dev/null | sed 's/^/crosswalk.* lines in installed params: /'
python3 -c "import gazebo_msgs.srv, visualization_msgs.msg; print('gazebo_msgs/visualization_msgs ok')"
echo XW_BUILD_DONE
