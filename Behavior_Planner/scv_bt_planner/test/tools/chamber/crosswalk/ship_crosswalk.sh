#!/bin/bash
# ppub(521-0) 에서 실행: 횡단보도 시험 한 벌을 V100 Pod 로 보내고(선택) 바뀐 패키지를 Pod 에서 빌드한다.
#   bash ship_crosswalk.sh                 # pick_pod.sh 로 Pod 선택(vehicle_ws 가 있는 쪽 우선 = sim-dev-a-0)
#   POD=sim-dev-a-0 bash ship_crosswalk.sh
#   NO_SRC=1   소스(command_center·SCV_MapManager)는 보내지 않고 시험 파일만 — 주의: 하니스의 SCV_HUNTER_STATUS_PUB 훅
#              (run_field_sequence_bt.sh, 11-27)도 command_center 에 들어 있어 NO_SRC=1 이면 Pod 하니스가 원본(속도 0)을 쓴다
#   NO_BUILD=1 전송만(빌드는 Pod 에서 bash ~/bt_chamber/crosswalk/build_xw.sh)
# 보내는 것:
#   - 시험 스크립트(이 디렉터리)              → Pod ~/bt_chamber/crosswalk/          (신규 디렉터리)
#   - 챔버 진입 스크립트(../pod: env.sh·run_one.sh 등) → Pod ~/bt_chamber/             (ship_to_pod.sh 와 같은 자리, 덮어씀)
#   - 월드·번들·설계·시나리오(~/scv_sim/crosswalk) → Pod ~/scv_sim/crosswalk/          (신규 디렉터리)
#   - 소스: command_center(이 저장소 = bt_xw_wt 작업 트리) → ~/vehicle_ws/src/command_center,
#           SCV_MapManager map_interfaces·map_provider(~/scv_sim/mapmgr_wt)       → ~/vehicle_ws/src/SCV_MapManager
# 빌드(Pod, nohup, 로그 ~/xw_build.log, 끝에 XW_BUILD_DONE): colcon --packages-up-to scv_bt_planner map_provider sequential_global_planner
# 521-0 auto 모드는 Pod 쓰기(kubectl exec … tar)를 거부하므로 사용자가 `!` 로 직접 실행한다. 런 중(챔버·데스크톱 Gazebo)에는 보내지 말 것.
set -u
NS=${NS:-ppub-gazebo-sim}
KUBECTL=${KUBECTL:-$HOME/bin/kubectl}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PODDIR=$(cd "$HERE/../pod" && pwd)
POD=$(bash "$PODDIR/pick_pod.sh") || exit 1
K="$KUBECTL -n $NS exec -i $POD --"
CC_SRC=${CC_SRC:-$(cd "$HERE/../../../../../.." && pwd)}      # crosswalk→chamber→tools→test→scv_bt_planner→Behavior_Planner→루트
MAPMGR_SRC=${MAPMGR_SRC:-$HOME/scv_sim/mapmgr_wt}
XW=${XW_DIR:-$HOME/scv_sim/crosswalk}
X="--exclude=.git --exclude=__pycache__ --exclude=build --exclude=install --exclude=log --exclude=*.pptx --exclude=*.mp4"

[ -f "$CC_SRC/Behavior_Planner/scv_bt_planner/package.xml" ] || { echo "command_center 루트가 아니다: $CC_SRC"; exit 1; }
# 산출물을 Pod 경로로 다시 만든다(멱등). design 의 world/graph 경로가 /home/ubuntu 기준인지 확인.
python3 "$HERE/gen_crosswalk.py" --out-dir "$XW" --pod-home /home/ubuntu || exit 1
grep -q '"/home/ubuntu/scv_sim/crosswalk/crosswalk.world"' "$XW/crosswalk.pod.design.json" || { echo "pod design 경로 이상"; exit 1; }
if $K pgrep -f "run_gazebo_experiment_bt.sh|gz_judge.py" >/dev/null 2>&1; then echo "$POD 에서 챔버 런이 진행 중 — 끝난 뒤 다시"; exit 1; fi

echo "== ship crosswalk to $POD $(date +%T)  command_center=$CC_SRC"
$K mkdir -p /home/ubuntu/bt_chamber/crosswalk /home/ubuntu/scv_sim/crosswalk /home/ubuntu/scv_sim/bt_ab || exit 1
tar -C "$HERE" -czf - --exclude=__pycache__ . | $K tar -xzf - -C /home/ubuntu/bt_chamber/crosswalk && echo "ok: bt_chamber/crosswalk"
tar -C "$PODDIR" -czf - --exclude=__pycache__ . | $K tar -xzf - -C /home/ubuntu/bt_chamber && echo "ok: bt_chamber(pod scripts)"
tar -C "$XW" -czf - crosswalk.world crosswalk_flat.world crosswalk_probe.world crosswalk.scenario.json crosswalk.pod.design.json \
  crosswalk_flat.pod.design.json \
  crosswalk_zone_only.pod.design.json bundle bundle_zone_only | $K tar -xzf - -C /home/ubuntu/scv_sim/crosswalk && echo "ok: scv_sim/crosswalk"
if [ "${NO_SRC:-0}" != 1 ]; then
  tar -C "$(dirname "$CC_SRC")" -czf - $X --transform "s#^$(basename "$CC_SRC")#command_center#" "$(basename "$CC_SRC")" \
    | $K tar -xzf - -C /home/ubuntu/vehicle_ws/src && echo "ok: command_center"
  tar -C "$MAPMGR_SRC" -czf - $X map_interfaces map_provider | $K tar -xzf - -C /home/ubuntu/vehicle_ws/src/SCV_MapManager \
    && echo "ok: SCV_MapManager(map_interfaces, map_provider)"
fi
$K chmod +x /home/ubuntu/bt_chamber/crosswalk/crosswalk_run.sh /home/ubuntu/bt_chamber/crosswalk/build_xw.sh
if [ "${NO_BUILD:-0}" = 1 ]; then echo "(NO_BUILD) 빌드는 Pod 에서: bash ~/bt_chamber/crosswalk/build_xw.sh"; exit 0; fi
$K bash -c 'nohup bash /home/ubuntu/bt_chamber/crosswalk/build_xw.sh > /home/ubuntu/xw_build.log 2>&1 & echo "build pid $!"'
echo "== ship done $(date +%T)."
echo "진행:  $KUBECTL -n $NS exec $POD -- tail -n 15 /home/ubuntu/xw_build.log     # XW_BUILD_DONE 까지"
echo "가시성: $KUBECTL -n $NS exec $POD -- bash /home/ubuntu/bt_chamber/crosswalk/crosswalk_run.sh probe"
echo "런:    $KUBECTL -n $NS exec $POD -- bash /home/ubuntu/bt_chamber/crosswalk/crosswalk_run.sh X0"
