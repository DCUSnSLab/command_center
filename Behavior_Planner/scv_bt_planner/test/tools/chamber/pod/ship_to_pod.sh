#!/bin/bash
# ppub(521-0) 에서 실행: V100 Pod 홈을 처음부터 다시 채운다 (2026-10-16 19:59 KST 에 sim-dev-a-0·b-0 홈 PVC 가 비워진 뒤 재구축용).
#   bash ship_to_pod.sh            # Pod 를 pick_pod.sh 로 고르고(10/19 부터 V100 1개 = sim-dev Pod 1개만 사용 가능) 소스·도구·챔버·
#                                  # 스크립트를 전송한 뒤 Pod 안에서 bootstrap_pod.sh 를 백그라운드 기동
#   POD=sim-dev-b-0 bash ship_to_pod.sh   # Pod 지정(Running+GPU 가 아니면 중단)
# 전송만 하고 빌드는 하지 않으려면 NO_BOOTSTRAP=1. 진행은 끝에 찍히는 tail 명령으로 본다(Pod 이름은 `bash pick_pod.sh`).
# 소스 기준(기본값): command_center = 이 스크립트가 든 저장소, SCV_MapManager = ~/scv_sim/mapmgr_wt(MapNode.zone 포함 브랜치),
# 나머지 패키지(BehaviorTree.CPP·hunter_msgs·pcd_ground_filter·robot_localization) = ~/SCV/vehicle_ws/src.
set -u
NS=${NS:-ppub-gazebo-sim}
KUBECTL=${KUBECTL:-$HOME/bin/kubectl}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
POD=$(bash "$HERE/pick_pod.sh") || exit 1        # V100 1개 체제: Running+GPU 인 sim-dev Pod 를 자동 선택(POD= 로 지정 가능)
K="$KUBECTL -n $NS exec -i $POD --"
CC_SRC=${CC_SRC:-$(cd "$HERE/../../../../../.." && pwd)}              # command_center 루트 (pod→chamber→tools→test→scv_bt_planner→Behavior_Planner→루트)
MAPMGR_SRC=${MAPMGR_SRC:-$HOME/scv_sim/mapmgr_wt}
VEHICLE_SRC=${VEHICLE_SRC:-$HOME/SCV/vehicle_ws/src}
TOOLS=${TOOLS:-$HOME/SCV/scv_ws/tools}
CHAMBER=${CHAMBER:-$HOME/scv_sim/chamber}
X="--exclude=.git --exclude=__pycache__ --exclude=build --exclude=install --exclude=log --exclude=*.pptx --exclude=*.mp4"
for d in "$CC_SRC/Behavior_Planner/scv_bt_planner" "$MAPMGR_SRC/map_interfaces" "$VEHICLE_SRC/third_party/BehaviorTree.CPP" "$TOOLS/gazebo" "$CHAMBER/chamber_20260803.world"; do
  [ -e "$d" ] || { echo "missing: $d"; exit 1; }
done
grep -q "string  zone" "$MAPMGR_SRC/map_interfaces/msg/MapNode.msg" || { echo "MAPMGR_SRC 의 MapNode.msg 에 zone 필드가 없다: $MAPMGR_SRC"; exit 1; }

echo "== ship to $POD start $(date +%T)  command_center=$CC_SRC"
$K nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/gpu: /' || echo "경고: $POD 에서 nvidia-smi 실패 — env.sh 가 llvmpipe 로 내려간다"
echo "home: $($K du -sh /home/ubuntu 2>/dev/null | cut -f1) (vehicle_ws $($K test -d /home/ubuntu/vehicle_ws 2>/dev/null && echo 있음 || echo 없음))"
$K mkdir -p /home/ubuntu/vehicle_ws/src/third_party /home/ubuntu/vehicle_ws/src/SCV_MapManager /home/ubuntu/scv_ws \
  /home/ubuntu/scv_sim/chamber /home/ubuntu/scv_sim/bt_ab /home/ubuntu/bt_chamber/rec || exit 1
tar -C "$VEHICLE_SRC" -czf - $X third_party/BehaviorTree.CPP vehicle/hunter_ros2/hunter_msgs perception/jay_tracker/pcd_ground_filter \
  localization/robot_localization | $K tar -xzf - -C /home/ubuntu/vehicle_ws/src && echo "ok: BehaviorTree.CPP hunter_msgs pcd_ground_filter robot_localization"
tar -C "$(dirname "$CC_SRC")" -czf - $X --transform "s#^$(basename "$CC_SRC")#command_center#" "$(basename "$CC_SRC")" \
  | $K tar -xzf - -C /home/ubuntu/vehicle_ws/src && echo "ok: command_center"
tar -C "$MAPMGR_SRC" -czf - $X map_interfaces map_provider | $K tar -xzf - -C /home/ubuntu/vehicle_ws/src/SCV_MapManager && echo "ok: SCV_MapManager(map_interfaces, map_provider)"
tar -C "$(dirname "$TOOLS")" -czf - $X "$(basename "$TOOLS")" | $K tar -xzf - -C /home/ubuntu/scv_ws && echo "ok: scv_ws/tools"
tar -C "$CHAMBER" -czf - $(cd "$CHAMBER" && ls -d chamber_20260803* c0803 2>/dev/null) | $K tar -xzf - -C /home/ubuntu/scv_sim/chamber && echo "ok: chamber worlds"
tar -C "$HERE" -czf - --exclude=__pycache__ . | $K tar -xzf - -C /home/ubuntu/bt_chamber && echo "ok: bt_chamber scripts"
$K cp /home/ubuntu/bt_chamber/chamber_20260803_graph_zones.json /home/ubuntu/scv_sim/chamber/ && echo "ok: zone graph -> scv_sim/chamber"
$K bash -c 'cat > /home/ubuntu/bt_chamber/bt_viewer.py' < "$HERE/../../bt_viewer.py"
$K chmod +x /home/ubuntu/bt_chamber/bootstrap_pod.sh /home/ubuntu/bt_chamber/zone_run.sh /home/ubuntu/bt_chamber/run_one.sh
$K bash -c 'du -sh /home/ubuntu/vehicle_ws/src /home/ubuntu/scv_ws /home/ubuntu/scv_sim /home/ubuntu/bt_chamber 2>/dev/null'
if [ "${NO_BOOTSTRAP:-0}" = 1 ]; then echo "(NO_BOOTSTRAP) 빌드는 Pod 에서 bash ~/bt_chamber/bootstrap_pod.sh"; exit 0; fi
$K bash -c 'nohup bash /home/ubuntu/bt_chamber/bootstrap_pod.sh > /home/ubuntu/bootstrap.log 2>&1 & echo "bootstrap pid $!"'
echo "== ship done $(date +%T)."
echo "진행:  $KUBECTL -n $NS exec $POD -- tail -n 20 /home/ubuntu/bootstrap.log     # BOOTSTRAP_DONE 까지"
echo "시험:  $KUBECTL -n $NS exec $POD -- bash /home/ubuntu/bt_chamber/zone_run.sh zone1"
