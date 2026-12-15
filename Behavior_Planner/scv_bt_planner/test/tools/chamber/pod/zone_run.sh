#!/bin/bash
# Pod 안에서 실행: 구역(Zone) 전달 경로 시험 — Zone 을 넣은 챔버 그래프(C03 crosswalk, C05·C06 shared_road)로 BT 런 1개.
#   bash ~/bt_chamber/zone_run.sh [이름=zone1] [dur=420] [bt|shadow]
# 확인할 것: bt.log 의 "zone 지정 노드 3", 행동 전이에 crosswalk / shared_road, C03 진입 전 pause 1회(PauseBeforeEntry 2 s),
# 결과 json verdict(PASS_REACHED 기대 — 구역 행동은 속도 배수만 바꾸므로 도달 자체는 유지돼야 한다).
N=${1:-zone1}; DUR=${2:-420}; MODE=${3:-bt}
source $HOME/bt_chamber/env.sh
export SCV_DESIGN=$HOME/bt_chamber/chamber_20260803_zones.pod.design.json
export SCV_BT_EXTRA="-p bt_log_file:=$HOME/scv_sim/bt_ab/$N.btlog"
export SCV_BT_ARGS="-p groot2_port:=1667 $SCV_BT_EXTRA"
OUT=$HOME/scv_sim/bt_ab/$N.json
echo "[$(date +%T)] zone run $N mode=$MODE dur=$DUR design=$SCV_DESIGN"
$HOME/bt_chamber/run_one.sh "$MODE" "$OUT" "$DUR"
L=$HOME/scv_sim/bt_ab/logs_$N
echo "== result"; python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d.get(k) for k in ('verdict','duration','min_goal_dist','reach_t','behavior_transitions')})" "$OUT" 2>/dev/null
echo "== bt.log zone lines"; grep -E "zone 지정 노드|모르는 zone|전 노드 sidewalk" "$L/bt.log" 2>/dev/null | head -5
echo "== [BEHAVIOR] overlays (bt.log)"; grep -oE "overlay='[a-z_]*'" "$L/bt.log" 2>/dev/null | sort | uniq -c | sort -rn | head -10
echo "== [BEHAVIOR] lines"; grep -E "\[BEHAVIOR\]" "$L/bt.log" 2>/dev/null | head -12
echo "== pause"; grep -iE "pause" "$L/bt.log" 2>/dev/null | head -5
if [ -f "$HOME/scv_sim/bt_ab/$N.btlog" ]; then
  echo "== btlog summary"; python3 $HOME/vehicle_ws/src/command_center/Behavior_Planner/scv_bt_planner/test/tools/btlog_to_csv.py "$HOME/scv_sim/bt_ab/$N.btlog" --summary 2>/dev/null | head -30
fi
echo ZONE_RUN_DONE
