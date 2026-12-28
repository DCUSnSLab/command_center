#!/bin/bash
# ppub 로컬 스모크(자율 스택 없이): 월드 로드 · 라이다 가시성(키네마틱 원기둥 vs Gazebo actor) · 감독기 · fake_pcdet ·
# map_provider 번들 · (drive 모드) 모의 주행 + 판정기 파이프라인.
#   bash smoke_local.sh probe [gpu|cpu]     # 가시성: 로봇 정지, ped_2 (5,-1.5) 고정 + ped_1 X3 위치 + actor (6,2~3) 왕복
#   bash smoke_local.sh drive <X0|X1|X2|X3a|X3b> [cpu|gpu]   # mock_drive.py 가 BT 흉내(정지선 정지·대기·통과) → xw_judge 판정
# 다른 세션과 충돌하지 않게 GAZEBO_MASTER_URI/ROS_DOMAIN_ID 를 고유값으로 쓰고, 자기 프로세스 그룹만 정리한다
# (하니스 kill_stack 은 이름 패턴으로 기계 전체를 죽이므로 로컬에서 쓰지 않는다).
set -u
MODE=${1:-probe}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
G=$HOME/SCV/scv_ws/tools/gazebo
XW=${XW_DIR:-$HOME/scv_sim/crosswalk}
OUT=${XW_SMOKE_OUT:-/tmp/claude-1000/xw_smoke}
mkdir -p "$OUT"
if [ "$MODE" = probe ]; then RAY=${2:-gpu}; SCN=X3; WORLD=${XW_PROBE_WORLD:-$XW/crosswalk_probe.world}
else SCN=${2:?X0|X1|X2|X3a|X3b}; RAY=${3:-cpu}; WORLD=$XW/crosswalk.world; fi
URDF=$G/scv_sim_robot_chamber.urdf; [ "$RAY" = gpu ] && URDF=$G/scv_sim_robot_chamber_gpu.urdf
L=$OUT/${MODE}_${SCN}_${RAY}${XW_TAG:-}; rm -rf "$L"; mkdir -p "$L"

set +u
source /opt/ros/humble/setup.bash
source $HOME/SCV/vehicle_ws/install/setup.bash
[ -f $HOME/scv_sim/xw_build_a/install/setup.bash ] && source $HOME/scv_sim/xw_build_a/install/setup.bash   # map_provider(semantic 1.1)
set -u
export ROS_DOMAIN_ID=${XW_DOMAIN:-173} ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:${XW_GZPORT:-11397}
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 RCUTILS_LOGGING_BUFFERED_STREAM=0
PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null; done; sleep 2
  for p in "${PIDS[@]}"; do pkill -9 -P "$p" 2>/dev/null; kill -9 "$p" 2>/dev/null; done
  pkill -9 -f "gzserver.*$(basename "$WORLD").*" -U "$(id -u)" 2>/dev/null   # 자기 월드 파일의 gzserver 만
}
trap cleanup EXIT

echo "[smoke] mode=$MODE scn=$SCN ray=$RAY world=$WORLD logs=$L domain=$ROS_DOMAIN_ID gz=$GAZEBO_MASTER_URI"
xvfb-run -a gzserver -s libgazebo_ros_init.so -s libgazebo_ros_factory.so "$WORLD" > "$L/gzserver.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 40); do ros2 service list 2>/dev/null | grep -q /spawn_entity && break; sleep 1; done
SX=0; SY=0; [ "$MODE" = drive ] && { SX=-1.0; SY=0.0; }
ros2 run gazebo_ros spawn_entity.py -entity scv -file "$URDF" -x $SX -y $SY -z 0.05 > "$L/spawn.log" 2>&1
python3 $HERE/xw_ped_director.py --ros-args -p use_sim_time:=true -p scenario_file:=$XW/crosswalk.scenario.json \
  -p scenario:=$SCN > "$L/director.log" 2>&1 &
PIDS+=($!)
FP_EN=true; [ "$SCN" = X3b ] && FP_EN=false
python3 $HERE/fake_pcdet.py --ros-args -p use_sim_time:=true -p enable:=$FP_EN > "$L/fake_pcdet.log" 2>&1 &
PIDS+=($!)
ros2 run map_provider map_provider_node --ros-args -p bundle_dir:=$XW/bundle -p publish_pcd_cloud:=false \
  > "$L/map_provider.log" 2>&1 &
PIDS+=($!)
sleep 6
echo "== map_provider"; grep -E "published map|error|Error" "$L/map_provider.log" | head -3
timeout 15 ros2 topic echo --once /map_provider_node/semantic map_interfaces/msg/SemanticLayer 2>/dev/null \
  | grep -E "^  id|class_name" | paste - - | head -6

if [ "$MODE" = probe ]; then
  ros2 service call /gazebo/set_entity_state gazebo_msgs/srv/SetEntityState \
    "{state: {name: ped_2, pose: {position: {x: ${XW_PED2_X:-5.0}, y: ${XW_PED2_Y:--1.5}, z: 0.85}, orientation: {w: 1.0}}, reference_frame: world}}" > /dev/null 2>&1
  sleep 4
  echo "== model_states names"; timeout 10 ros2 topic echo --once /gazebo/model_states gazebo_msgs/msg/ModelStates --field name 2>/dev/null | head -3
  echo "== lidar probe"; timeout 120 python3 $HERE/lidar_probe.py --frames 15 --actor 6,2.5 --ros-args -p use_sim_time:=true 2>&1 | grep LIDAR_PROBE
  echo "== /pcdet/detections (1 msg)"; timeout 10 ros2 topic echo --once /pcdet/detections 2>/dev/null | grep -E "frame_id|text|^    ns|      x:|      y:" | head -12
  echo "== director"; grep XW_PED "$L/director.log" | head -5
  echo "== rate"; timeout 12 ros2 topic hz /velodyne_points 2>/dev/null | grep average | tail -1
else
  DUR=${XW_DUR:-260}
  python3 $HERE/xw_judge.py "$L/xw.json" $XW/crosswalk.scenario.json $SCN $DUR --ros-args -p use_sim_time:=true > "$L/judge.log" 2>&1 &
  JP=$!; PIDS+=($JP)
  python3 $HERE/hunter_status_pub_xw.py 1 --ros-args -p use_sim_time:=true > "$L/hs.log" 2>&1 &
  PIDS+=($!)
  ( sleep 25; timeout 8 ros2 topic echo /hunter_status hunter_msgs/msg/HunterStatus --field linear_velocity 2>/dev/null | head -20 ) > "$L/hs_echo.txt" &
  PIDS+=($!)
  DET=true; [ "$SCN" = X3b ] && DET=false
  timeout $((DUR + 10)) python3 $HERE/mock_drive.py --ros-args -p use_sim_time:=true -p scenario_file:=$XW/crosswalk.scenario.json \
    -p use_detections:=$DET ${XW_MOCK_ARGS:-} > "$L/mock_drive.log" 2>&1
  kill -INT $JP 2>/dev/null; sleep 3
  echo "== mock_drive"; grep -E "STATE|done" "$L/mock_drive.log" | head -12
  echo "== director"; grep XW_PED "$L/director.log" | head -12
  echo "== /hunter_status.linear_velocity (t≈25 s 부근 표본)"; grep -oE "^-?[0-9.]+" "$L/hs_echo.txt" | tr '\n' ' ' | cut -c1-200; echo
  echo "== judge"; grep -E "XW_JUDGE" "$L/judge.log" | tail -4
fi
echo SMOKE_DONE
