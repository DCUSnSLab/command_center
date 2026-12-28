#!/bin/bash
# ppub(521-0) 에서 실행: 사용할 V100 Pod 이름을 stdout 으로 한 줄 출력한다.
# 2026-10-19 부터 V100 2개 중 1개만 쓸 수 있어 sim-dev-a-0 / sim-dev-b-0 중 어느 쪽이 남을지 고정하지 않고 고른다.
#   bash pick_pod.sh            # 자동 선택
#   POD=sim-dev-b-0 bash …      # 지정값 그대로(존재·GPU 는 확인)
# 우선순위: Running + 삭제 예약 없음 + nvidia.com/gpu 한도 ≥1 인 sim-dev-* Pod 중
#   1) 홈에 vehicle_ws 가 이미 있는 것(재구축 결과를 잃지 않기 위해)  2) 이름순(a 먼저)
# 아무것도 없으면 stderr 로 이유를 쓰고 1 로 끝난다.
set -u
NS=${NS:-ppub-gazebo-sim}; KUBECTL=${KUBECTL:-$HOME/bin/kubectl}
cands=$($KUBECTL -n "$NS" get pods -o json 2>/dev/null | python3 -c '
import json,sys
d=json.load(sys.stdin)
for p in sorted(d["items"], key=lambda p: p["metadata"]["name"]):
    m=p["metadata"]; n=m["name"]
    if not n.startswith("sim-dev") or p["status"].get("phase")!="Running" or m.get("deletionTimestamp"): continue
    gpu=sum(int(c.get("resources",{}).get("limits",{}).get("nvidia.com/gpu",0)) for c in p["spec"]["containers"])
    if gpu>=1: print(n)')
if [ -n "${POD:-}" ]; then
  grep -qx "$POD" <<<"$cands" || { echo "pick_pod: $POD 는 Running+GPU 상태가 아니다. 후보: $(echo $cands)" >&2; exit 1; }
  echo "$POD"; exit 0
fi
[ -n "$cands" ] || { echo "pick_pod: ns=$NS 에 Running+GPU 인 sim-dev Pod 가 없다" >&2; exit 1; }
for p in $cands; do
  if $KUBECTL -n "$NS" exec "$p" -- test -d /home/ubuntu/vehicle_ws 2>/dev/null; then echo "$p"; exit 0; fi
done
echo "$cands" | head -1
