#!/bin/bash
# Pod 안에서 실행: 횡단보도 시나리오 런 1개 (설계 계약 v1 §5).
#   bash ~/bt_chamber/crosswalk/crosswalk_run.sh <X0|X1|X2|X3a|X3b|X0z|X4|probe> [태그] [dur]
#     X0   보행자 없음                       X1  접근 중 보행자 횡단
#     X2   보행자 40 s 체류(assist 기대)      X3a 옆 보도 보행자 + 검출 보강 ON(fake_pcdet)
#     X3b  같은 배치 + 검출 보강 OFF(fake_pcdet 가 빈 배열만)
#     X0z  폴리곤 없는 번들(zone 노드만) — 종전 PauseBeforeEntry 하위 호환 참고 런
#     X4   회귀: 기존 챔버 표준 코스(zone·semantic 없음, map_provider 미기동) → 하니스 verdict PASS_REACHED
#     probe 자율 스택 없이 월드+로봇+보행자만 띄워 라이다 가시성·거리대(gpu_ray 원거리 절단 여부) 확인(~1 분)
# 결과: ~/scv_sim/bt_ab/xw_<ID><태그>.json (하니스 gz_judge) + .xw.json (횡단보도 판정기) + logs_xw_<ID><태그>/
#   logs 에 하니스 로그(bt.log·mppi.log…) + map_provider.log·ped.log·fake_pcdet.log·xw_judge.log
# 동시 2 런 금지(CPU 12) — 이미 하니스가 돌고 있으면 중단한다. 데스크톱에 Gazebo 를 띄운 채 돌리지 말 것(README 주의).
# XW_OCC=pc: BT 점유 입력을 지면 제거 점군(/velodyne_points_curb)으로 바꾼 비교 런(B 의 crosswalk.occupancy_source 파라미터).
# XW_FLAT=1: 차도 단차 0 월드(횡단보도 옆면 연석 없음) — 연석이 점유로 잡혀 영영 '비어 있음'이 안 되는지 가르는 대조. 태그를 따로 줄 것.
# 추가 BT 인자: XW_BT_ARGS="-p crosswalk.xxx:=…" (모든 런), XW_BT_DET_OFF_ARGS (X3b 에만, 기본 "-p crosswalk.use_detections:=false").
set -u
ID=${1:?X0|X1|X2|X3a|X3b|X0z|X4|probe}; TAG=${2:-};
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BTC=$(cd "$HERE/.." && pwd)                       # ~/bt_chamber (env.sh·run_one.sh)
XW=${XW_DIR:-$HOME/scv_sim/crosswalk}
RES=${XW_RES:-$HOME/scv_sim/bt_ab}
N=xw_${ID}${TAG}
case "$ID" in X2) DEF_DUR=540;; X4) DEF_DUR=420;; probe) DEF_DUR=60;; *) DEF_DUR=420;; esac
DUR=${3:-$DEF_DUR}

if pgrep -f "run_gazebo_experiment_bt.sh|gz_judge.py" >/dev/null; then
  echo "다른 챔버 런이 진행 중이다(동시 2 런 금지): $(pgrep -fa 'run_gazebo_experiment_bt.sh|gz_judge.py' | head -2)"; exit 1
fi
source "$BTC/env.sh"
set +u; source /opt/ros/humble/setup.bash; source "$SCV_WS/install/setup.bash"; set -u
export ROS_DOMAIN_ID=$SCV_DOMAIN ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1
SCN_JSON=$XW/crosswalk.scenario.json
for f in "$SCN_JSON" "$XW/crosswalk.world" "$XW/bundle/manifest.yaml"; do [ -e "$f" ] || { echo "missing $f (ship_crosswalk.sh 를 먼저)"; exit 1; }; done

# ---------------------------------------------------------------- probe
if [ "$ID" = probe ]; then
  L=$RES/logs_$N; rm -rf "$L"; mkdir -p "$L"
  GZ="xvfb-run -a"; [ "${SCV_VGL:-0}" = 1 ] && GZ="$GZ vglrun -d ${VGL_DISPLAY:-egl}"
  setsid nohup $GZ gzserver -s libgazebo_ros_init.so -s libgazebo_ros_factory.so "$XW/crosswalk.world" > "$L/gzserver.log" 2>&1 < /dev/null &
  for _ in $(seq 1 40); do ros2 service list --no-daemon 2>/dev/null | grep -q /spawn_entity && break; sleep 1; done
  ros2 run gazebo_ros spawn_entity.py -entity scv -file "$SCV_URDF" -x 0 -y 0 -z 0.05 > "$L/spawn.log" 2>&1
  for p in "ped_1 10.5 2.8" "ped_2 5.0 -1.5"; do set -- $p
    ros2 service call /gazebo/set_entity_state gazebo_msgs/srv/SetEntityState \
      "{state: {name: $1, pose: {position: {x: $2, y: $3, z: 0.85}, orientation: {w: 1.0}}, reference_frame: world}}" > /dev/null 2>&1; done
  sleep 3
  echo "URDF=$SCV_URDF VGL=${SCV_VGL:-0}"
  timeout 90 python3 "$HERE/lidar_probe.py" --frames 15 --ros-args -p use_sim_time:=true 2>&1 | grep LIDAR_PROBE | tee "$L/probe.txt"
  timeout 15 ros2 topic hz /velodyne_points 2>/dev/null | grep average | tail -1
  pkill -9 -f "gzserver.*crosswalk.world" 2>/dev/null     # 이 월드의 gzserver 만
  echo "기대: ped_1(10.9 m)·ped_2(5.2 m) 모두 점>0, range_max 가 ~20 m. range_max≈8.8 이면 gpu_ray 원거리 절단(ppub llvmpipe 실측) — 보고할 것"
  echo XW_PROBE_DONE; exit 0
fi

# ---------------------------------------------------------------- X4 (회귀)
if [ "$ID" = X4 ]; then
  export SCV_BT_EXTRA="-p bt_log_file:=$RES/$N.btlog ${XW_BT_ARGS:-}"
  export SCV_BT_ARGS="-p groot2_port:=1667 $SCV_BT_EXTRA"
  echo "[$(date +%T)] $N: 표준 챔버 design=$SCV_DESIGN (zone·semantic 없음) dur=$DUR"
  bash "$BTC/run_one.sh" bt "$RES/$N.json" "$DUR"
  # 남은 하니스 셸 정리(아래 X0~X3 경로와 같다 — 11-28 Pod 에서 X4 하니스가 21 h 남아 있었다)
  for p in $(pgrep -f "run_gazebo_experiment_bt.sh $RES/$N.json" 2>/dev/null); do pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done
  python3 - "$RES/$N.json" "$RES/logs_$N/bt.log" <<'PY'
import json, re, sys
d = json.load(open(sys.argv[1]))
try:
    bt = open(sys.argv[2], errors="replace").read()
except OSError:
    bt = ""
xw = len(re.findall(r"crosswalk", bt, re.I))
v = d.get("verdict")
print("X4_RESULT", json.dumps(dict(verdict=v, pass_=v == "PASS_REACHED", duration=d.get("duration"),
      min_goal_dist=d.get("min_goal_dist"), distance=d.get("distance"), bt_log_crosswalk_mentions=xw)))
PY
  echo XW_RUN_DONE; exit 0
fi

# ---------------------------------------------------------------- X0~X3, X0z
case "$ID" in
  X0|X1|X2|X3a|X3b) export SCV_DESIGN=$XW/crosswalk.pod.design.json; BUNDLE=$XW/bundle
    [ "${XW_FLAT:-0}" = 1 ] && export SCV_DESIGN=$XW/crosswalk_flat.pod.design.json ;;
  X0z) export SCV_DESIGN=$XW/crosswalk_zone_only.pod.design.json; BUNDLE=$XW/bundle_zone_only ;;
  *) echo "unknown scenario $ID"; exit 2 ;;
esac
DET_ON=true; BT_DET=""
[ "$ID" = X3a ] && BT_DET="-p crosswalk.use_detections:=true"
[ "$ID" = X3b ] && { DET_ON=false; BT_DET=${XW_BT_DET_OFF_ARGS:--p crosswalk.use_detections:=false}; }
# XW_OCC=pc: 점유를 /costmap 대신 지면 제거 점군으로(B 권고 비교 런 — costmap 누적 해제 지연이 X1 출발을 늦추는지)
[ "${XW_OCC:-}" = pc ] && BT_DET="$BT_DET -p crosswalk.occupancy_source:=pointcloud -p crosswalk.occupancy_topic:=/velodyne_points_curb"
# XW_OCC=raw: 원시 라이다(/velodyne_points) + 국소 지면 높이 필터(cloud_min_height_m) — curb 점군의 가상 벽 점을 피한다(11-27)
[ "${XW_OCC:-}" = raw ] && BT_DET="$BT_DET -p crosswalk.occupancy_source:=pointcloud -p crosswalk.occupancy_topic:=/velodyne_points"
[ "${XW_OCC:-}" = costmap ] && BT_DET="$BT_DET -p crosswalk.occupancy_source:=costmap -p crosswalk.occupancy_topic:=/costmap"   # 11-27 이전 기본(비교용)
# 비전(11-28, 주 판정): XW_VIS=fake(기본) 가짜 비전(fake_pcdet FOV 모드 → /xw/vision/detections),
#   off = 비전 노드 없음(BT vision stale → 라이다 백업 시험), disable = BT vision.enable:=false(11-27 동작).
#   X3b(검출 보강 끔)는 비전도 끈다 — pcdet·비전 모두 없을 때 옆 보도 보행자를 기다리지 않음을 본다.
VIS=${XW_VIS:-fake}
[ "$ID" = X3b ] && VIS=disable
[ "$VIS" = disable ] && BT_DET="$BT_DET -p crosswalk.vision.enable:=false"
export SCV_BT_EXTRA="-p bt_log_file:=$RES/$N.btlog ${XW_BT_ARGS:-} $BT_DET"
export SCV_BT_ARGS="-p groot2_port:=1667 $SCV_BT_EXTRA"
L=$RES/logs_$N
# /hunter_status.linear_velocity 를 정답 속도로 채운 사본(원본은 항상 0 → BT 물리 정지 판정이 늘 '정지')
export SCV_HUNTER_STATUS_PUB=$HERE/hunter_status_pub_xw.py
echo "[$(date +%T)] $N: design=$SCV_DESIGN bundle=$BUNDLE fake_pcdet=$DET_ON vision=$VIS dur=$DUR bt_extra='$SCV_BT_EXTRA'"

# 부가 노드: 하니스가 시작할 때 kill_stack(이름 패턴) 을 돌리므로 그 뒤(로봇 스폰 = /groundtruth/odom 등장)에 띄운다.
# 하니스는 시작 시 logs 디렉터리를 지우므로 부가 로그는 임시 위치에 쓰고 끝나면 옮긴다.
XL=$(mktemp -d /tmp/xw_extra.XXXX)
extras() {
  sleep 5
  for _ in $(seq 1 90); do ros2 topic list --no-daemon 2>/dev/null | grep -q '^/groundtruth/odom$' && break; sleep 2; done
  ros2 run map_provider map_provider_node --ros-args -p use_sim_time:=true -p bundle_dir:="$BUNDLE" \
    -p publish_pcd_cloud:=false > "$XL/map_provider.log" 2>&1 &
  echo $! > "$XL/pids"
  python3 "$HERE/xw_ped_director.py" --ros-args -p use_sim_time:=true -p scenario_file:="$SCN_JSON" -p scenario:="$ID" \
    > "$XL/ped.log" 2>&1 &
  echo $! >> "$XL/pids"
  python3 "$HERE/fake_pcdet.py" --ros-args -p use_sim_time:=true -p enable:=$DET_ON > "$XL/fake_pcdet.log" 2>&1 &
  echo $! >> "$XL/pids"
  if [ "$VIS" = fake ]; then
    python3 "$HERE/fake_pcdet.py" --ros-args -r __node:=fake_vision -p use_sim_time:=true -p topic:=/xw/vision/detections \
      -p fov_deg:=86.0 -p min_range:=0.5 -p max_range:=15.0 -p track_id_base:=500 > "$XL/fake_vision.log" 2>&1 &
    echo $! >> "$XL/pids"
  fi
  python3 "$HERE/xw_judge.py" "$RES/$N.xw.json" "$SCN_JSON" "$ID" $((DUR + 120)) --ros-args -p use_sim_time:=true \
    > "$XL/xw_judge.log" 2>&1 &
  echo $! > "$XL/judge_pid"
  wait
}
extras & EXPID=$!

bash "$BTC/run_one.sh" bt "$RES/$N.json" "$DUR"

# 정리: 판정기는 SIGINT 로 최종 판정을 쓰게 하고, 나머지는 자기 PID 만 죽인다(map_provider 는 latched 참여자 — 누수 금지).
[ -f "$XL/judge_pid" ] && kill -INT "$(cat "$XL/judge_pid")" 2>/dev/null
sleep 4
for p in $(cat "$XL/pids" 2>/dev/null); do pkill -INT -P "$p" 2>/dev/null; kill -INT "$p" 2>/dev/null; done
sleep 2
for p in $(cat "$XL/pids" 2>/dev/null) $(cat "$XL/judge_pid" 2>/dev/null); do pkill -9 -P "$p" 2>/dev/null; kill -9 "$p" 2>/dev/null; done
pkill -f "map_provider_node.*$BUNDLE" 2>/dev/null
kill "$EXPID" 2>/dev/null
# run_one.sh 가 끝나도 하니스 셸(run_gazebo_experiment_bt.sh <이 런 json>)이 `sleep 99999` 자식과 남아 다음 런의
# 동시 2 런 검사에 걸린다(11-27 Pod X0) — 이 런의 결과 파일을 인자로 가진 것만 정리한다.
for p in $(pgrep -f "run_gazebo_experiment_bt.sh $RES/$N.json" 2>/dev/null); do pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done
mkdir -p "$L"; cp "$XL"/*.log "$L/" 2>/dev/null; rm -rf "$XL"

python3 - "$RES/$N.json" "$RES/$N.xw.json" <<'PY'
import json, sys
try:
    h = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    h = {}
try:
    x = json.load(open(sys.argv[2]))
except (OSError, ValueError):
    x = {"verdict": "NO_XW_RESULT", "reasons": []}
hv = h.get("verdict")
ok = x.get("verdict") == "PASS" and hv == "PASS_REACHED"
x["harness_verdict"] = hv
x["overall"] = "PASS" if ok else "FAIL"
json.dump(x, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print("XW_RESULT", json.dumps(dict(overall=x["overall"], xw_verdict=x.get("verdict"), reasons=x.get("reasons"),
      harness_verdict=hv, main_stop=x.get("main_stop"), enter_t=x.get("enter_t"), reached=x.get("reached"),
      violations=x.get("violations"), min_sep_m=x.get("min_sep_m"), assist=(x.get("assist") or {}).get("n"),
      bt_seen=(x.get("bt_state") or {}).get("seen"), ped_release_t=x.get("ped_release_t"),
      depart_delay_after_ped_s=x.get("depart_delay_after_ped_s"),
      occ_unknown=(x.get("occ_unknown") or {}).get("frac_by_state"),
      occ_unknown_reasons=(x.get("occ_unknown") or {}).get("reasons"), vision=x.get("vision")), ensure_ascii=False))
PY
echo "== bt.log [XW] lines"; grep -E "\[XW\]" "$L/bt.log" 2>/dev/null | head -20
echo "== assist (bt.log)"; grep -E "\[XW\] assist requested|\[BLOCKED\]" "$L/bt.log" 2>/dev/null | head -5
echo "== ped"; grep XW_PED "$L/ped.log" 2>/dev/null | head -8
echo XW_RUN_DONE
