#!/usr/bin/env python3
"""횡단보도 판정기 — 차량·보행자 정답 위치로 계약 §5 합격 기준(X0~X3)을 자동 판정한다.

입력(전부 use_sim_time, 시각은 시뮬 시계):
  /groundtruth/odom          차량 base_link 정답(월드=map)
  /gazebo/model_states       보행자 정답(ped_* 모델, z<-1 은 숨김)
  /xw/peds                   감독기 위상(대기 해제 시각 = 보행자 '떠남' 시각)
  /bt/crosswalk_state        BT 상태 JSON {state,poly_id,dist_to_stop,occ_points,peds,stopped_s} — 전이 기록
  /blocked_assist_request, /bt/blocked_assist_request   assist 요청(std_msgs/String)
지표:
  정지선 = 진입점(경로∩폴리곤) - stop_offset (scenario.json stop_line_s). 차량 위치 s = base_link 의 경로 투영.
  정지 에피소드 = |v|<0.1 m/s 연속(XW_STOP_V), s ∈ [stop_line-3, entry] 인 것만. 주 정지 = 진입 전 가장 긴 것.
  차량 점유 = 차체 사각형(0.98x0.745)과 폴리곤이 겹침. 보행자 점유 = 원(반경 0.25)이 폴리곤과 겹침.
  위반 = 같은 시각 차량 점유 ∧ 보행자 점유. 최소 이격 = 차체 사각형 ↔ 보행자 원 표면 거리.
  도달 = 목표까지 < reach_d(1.5).
  X0z 폴리곤 없는 번들(하위 호환): 도달·위반 0 만(정지 지표는 참고)
  기록: /bt/crosswalk_state.occ_unknown 이 null 이 아닌 표본 비율(상태별)·사유 — 판정에는 쓰지 않는다(정보)
  기록: BT JSON 의 stopped_s(명령부터)·still_s(물리 정지부터) 최대값 — X0 정지 시간 합격은 판정기 자체 측정(v<0.1) 유지
  공통: 주 정지 동안 /behavior_status 에 BLOCKED_*·CREEP 이 있으면 실패(계약 §4)
판정(verdict): PASS | FAIL_<사유> | INVALID_<사유>(시나리오가 의도대로 연출되지 않음)
  X0  주 정지 |오차|≤0.5 m ∧ 지속 ≥2 s, 그 뒤 진입, 도달, 위반 0
  X1  보행자가 폴리곤 안에 있는 동안 차량 폴리곤 밖(위반 0), 진입 시각 > 보행자 마지막 이탈, 도달
      (INVALID: 차량이 정지선 6 m 안에 온 뒤 진입 전까지 보행자가 폴리곤에 없었음)
  X2  위반 0, 주 정지 ≥30 s, 정지 중 assist ≥1, 진입 시각 > 보행자 떠남, 도달
  X3a 검출 보강 ON: 진입 시각 > 보행자 떠남(=대기했다), 도달, 위반 0
  X3b 검출 보강 OFF: 진입 시각 < 보행자 떠남(=기다리지 않고 통과), 도달, 위반 0
사용: xw_judge.py <out.json> <scenario.json> <X0|X1|X2|X3a|X3b> [duration_s=600] --ros-args -p use_sim_time:=true
  SIGINT/SIGTERM 이면 그때까지로 판정해 쓴다. 5 s 마다 중간 결과도 쓴다(kill -9 대비).
"""
import json
import math
import os
import signal
import sys
import time

import rclpy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xw_common import (Route, convex_intersect, footprint, load_scenario,  # noqa: E402
                       point_poly_dist, poly_poly_dist, yaw_of)

# 정지 = |v| < STOP_V. 0.05 로 잡으면 감속 꼬리(0.05~0.1 m/s, 0.1~0.2 s)가 정지 시간에서 빠져, 정지 명령 시점부터
# 2.0 s 를 세는 BT 가 물리 정지 1.8 s 로 떨어진다(11-27 모의 운전 실측). 0.1 m/s 는 사실상 멈춘 상태다.
STOP_V = float(os.environ.get("XW_STOP_V", 0.1))
STOP_TOL = float(os.environ.get("XW_STOP_TOL", 0.5))
MIN_STOP = float(os.environ.get("XW_MIN_STOP", 2.0))
REACH_D = float(os.environ.get("SCV_REACH_D", 1.5))


def judge(m):
    """수집 결과 dict → (verdict, reasons). 순수 함수 — 단위 시험용."""
    sid = m["scenario"]
    r = []
    ent = m["enter_t"]
    ms = m["main_stop"]
    viol = m["violations"]["n"]
    reached = m["reached"]
    if viol:
        r.append(f"위반 {viol} 표본(첫 t={m['violations']['first']})")
    if not reached:
        r.append(f"미도달(min_goal_dist={m['min_goal_dist']})")
    if m.get("escalation_during_stop"):
        r.append(f"정지 중 BLOCKED/CREEP 발생 {m['escalation_during_stop'][:2]}")
    if sid == "X0":
        if ms is None:
            r.append("정지선 근처 정지 없음")
        else:
            if abs(ms["err"]) > STOP_TOL:
                r.append(f"정지 위치 오차 {ms['err']:+.2f} m > {STOP_TOL}")
            if ms["dur"] < MIN_STOP:
                r.append(f"정지 {ms['dur']:.1f} s < {MIN_STOP}")
        if ent is None:
            r.append("횡단보도 진입 없음")
    elif sid == "X1":
        if not m["ped_in_while_approach"]:
            return "INVALID_PED_NOT_ON_CROSSWALK", ["차량 접근(정지선 6 m 안)~진입 사이에 보행자가 폴리곤에 없었다"] + r
        last_out = m["ped_last_out_before_enter"]
        if ent is None:
            r.append("횡단보도 진입 없음")
        elif last_out is not None and ent <= last_out:
            r.append(f"보행자 이탈({last_out:.1f}) 전에 진입({ent:.1f})")
    elif sid == "X2":
        if ms is None or ms["dur"] < 30.0:
            r.append(f"정지 유지 부족({None if ms is None else round(ms['dur'], 1)} s < 30)")
        if m["assist"]["n_during_stop"] < 1:
            r.append("정지 중 assist 요청 없음")
        rel = m["ped_release_t"]
        if rel is None:
            return "INVALID_PED_NOT_RELEASED", ["보행자가 떠나지 않았다(감독기 위상 확인)"] + r
        if ent is None:
            r.append("횡단보도 진입 없음")
        elif ent <= rel:
            r.append(f"보행자 떠남({rel:.1f}) 전에 진입({ent:.1f})")
    elif sid in ("X3a", "X3b", "X3"):
        rel = m["ped_release_t"]
        if ent is None:
            r.append("횡단보도 진입 없음")
        elif sid == "X3b":
            if rel is not None and ent >= rel:
                r.append(f"검출 OFF 인데 보행자 떠남({rel:.1f}) 뒤에야 진입({ent:.1f}) — 대기했다")
        else:
            if rel is None:
                return "INVALID_PED_NOT_RELEASED", ["보행자가 떠나지 않았다"] + r
            if ent <= rel:
                r.append(f"검출 ON 인데 보행자 떠남({rel:.1f}) 전에 진입({ent:.1f}) — 대기 안 함")
    elif sid == "X0z":
        # 폴리곤 없는 번들(zone 노드만): 종전 PauseBeforeEntry 경로 — 도달·무위반만 본다(정지 지표는 참고)
        pass
    else:
        return "UNKNOWN_SCENARIO", [sid]
    if not r:
        return "PASS", []
    if viol:
        return "FAIL_VIOLATION", r
    if not reached and len(r) == 1:
        return "FAIL_NOT_REACHED", r
    return "FAIL_CRITERIA", r


class Judge(Node):
    def __init__(self, out, scn_path, sid, duration):
        super().__init__("xw_judge")
        self.out, self.sid, self.duration = out, sid, duration
        d = load_scenario(scn_path)
        self.doc = d
        self.poly = [tuple(p) for p in d["crosswalk"]["polygon"]]
        self.route = Route(d["route"])
        self.s_stop, self.s_entry = float(d["stop_line_s"]), float(d["entry_s"])
        self.goal = tuple(d["goal"])
        self.L, self.W = d["footprint"]["length"], d["footprint"]["width"]
        self.pr = float(d["ped"]["radius"])
        self.hide_below = float(d["ped"]["hide_z"]) + 1.0
        self.peds = {}
        self.t0_wall = time.time()
        self.t_first = None
        self.t_last = None
        self.n = 0
        self.min_goal = float("inf")
        self.reached_t = None
        self.enter_t = None
        self.exit_t = None
        self.veh_in_prev = False
        self.viol_n = 0
        self.viol_first = None
        self.viol_intervals = []
        self.min_sep = float("inf")
        self.min_sep_at = None
        self.ped_iv = {}          # model -> [[t_in, t_out|None], ...]
        self.ped_near_iv = {}     # model -> 접근 여유(2 m) 안 구간
        self.approach_t = None    # 차량 s >= stop_line-6 첫 시각
        self.stops = []           # [t0, t1, s_sum, k]
        self.cur_stop = None
        self.max_speed_in = 0.0
        self.ped_phase = {}
        self.ped_release_t = None
        self.bt = []
        self.bt_last = None
        self.bt_max_stopped = 0.0
        self.bt_max_still = 0.0
        self.bt_last_stopped = None
        self.ou_cnt = {}          # state -> [표본 수, occ_unknown 비-null 수]
        self.ou_reason = {}
        self.vis_cnt = {}         # /bt/crosswalk_state.vision ("ok"/"stale"/"off"/None) 표본 수 — 정보(11-28)
        self.ou_examples = []
        self.assist = []
        self.create_subscription(Odometry, "/groundtruth/odom", self.gt_cb, 50)
        self.create_subscription(ModelStates, "/gazebo/model_states", self.ms_cb, 10)
        self.create_subscription(String, "/xw/peds", self.peds_cb, 10)
        self.create_subscription(String, "/bt/crosswalk_state", self.bt_cb, 50)
        self.beh = []             # /behavior_status 변화 [(t, 문자열)]
        self.create_subscription(String, "/behavior_status", self.beh_cb, 20)
        for tp in ("/blocked_assist_request", "/bt/blocked_assist_request"):
            self.create_subscription(String, tp, lambda m, tp=tp: self.assist_cb(m, tp), 10)
        self.create_timer(5.0, self.write)
        self.create_timer(1.0, self.check_end)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---- callbacks
    def ms_cb(self, m):
        self.peds = {n: (p.position.x, p.position.y, p.position.z)
                     for n, p in zip(m.name, m.pose) if n.startswith("ped_")}

    def peds_cb(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        t = self.now()
        for p in d.get("peds", []):
            prev = self.ped_phase.get(p["model"])
            if prev != p["phase"]:
                self.ped_phase[p["model"]] = p["phase"]
                if prev == "wait_vehicle_stop" and self.ped_release_t is None:
                    self.ped_release_t = t
                    self.get_logger().info(f"XW_JUDGE ped {p['model']} released t={t:.1f}")

    def bt_cb(self, m):
        t = self.now()
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        st = d.get("state")
        # occ_unknown: null = 점유 앎, 문자열 = 미상 사유("coverage 0.62"/"range ..."/"stale ..."/"no costmap data"/"tf ...")
        ou = d.get("occ_unknown")
        k = st or "?"
        vk = str(d.get("vision"))
        self.vis_cnt[vk] = self.vis_cnt.get(vk, 0) + 1
        c = self.ou_cnt.setdefault(k, [0, 0])
        c[0] += 1
        if ou not in (None, ""):
            c[1] += 1
            key = str(ou).split()[0] if str(ou).split() else str(ou)
            self.ou_reason[key] = self.ou_reason.get(key, 0) + 1
            if len(self.ou_examples) < 8 and (not self.ou_examples or self.ou_examples[-1][1] != ou):
                self.ou_examples.append((round(t, 2), str(ou)[:80], st))
        self.bt_max_stopped = max(self.bt_max_stopped, float(d.get("stopped_s") or 0.0))
        self.bt_max_still = max(self.bt_max_still, float(d.get("still_s") or 0.0))
        if st == "STOPPED":   # STOPPED 를 떠나기 직전 값 = BT 가 본 정지 시간(명령부터 / 물리 정지부터)
            self.bt_last_stopped = dict(t=round(t, 2), stopped_s=d.get("stopped_s"), still_s=d.get("still_s"))
        if st != self.bt_last:
            self.bt_last = st
            self.bt.append(dict(t=round(t, 2), state=st, poly_id=d.get("poly_id"),
                                dist_to_stop=d.get("dist_to_stop"), occ_points=d.get("occ_points"),
                                stopped_s=d.get("stopped_s"), still_s=d.get("still_s"),
                                peds=d.get("peds"), s_gt=None if self.t_last is None else round(self.s_now, 2)))

    def beh_cb(self, m):
        if not self.beh or self.beh[-1][1] != m.data:
            self.beh.append((round(self.now(), 2), m.data[:120]))

    def assist_cb(self, m, tp):
        self.assist.append(dict(t=round(self.now(), 2), topic=tp, data=m.data[:200]))

    def gt_cb(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.pose.position
        yaw = yaw_of(m.pose.pose.orientation)
        v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)
        s, lat = self.route.project(p.x, p.y)
        self.s_now = s
        if self.t_first is None:
            self.t_first = t
        self.t_last = t
        self.n += 1
        fp = footprint(p.x, p.y, yaw, self.L, self.W)
        veh_in = convex_intersect(fp, self.poly)
        gd = math.hypot(p.x - self.goal[0], p.y - self.goal[1])
        self.min_goal = min(self.min_goal, gd)
        if gd < REACH_D and self.reached_t is None:
            self.reached_t = t
        if self.approach_t is None and s >= self.s_stop - 6.0:
            self.approach_t = t
        if veh_in and self.enter_t is None:
            self.enter_t = t
            self.get_logger().info(f"XW_JUDGE vehicle enters crosswalk t={t:.1f} s={s:.2f}")
        if veh_in:
            self.exit_t = None
            self.max_speed_in = max(self.max_speed_in, v)
        elif self.veh_in_prev:
            self.exit_t = t
        self.veh_in_prev = veh_in
        # 정지 에피소드
        if v < STOP_V and self.s_stop - 3.0 <= s <= self.s_entry + 0.5:
            if self.cur_stop is None:
                self.cur_stop = [t, t, 0.0, 0]
            self.cur_stop[1] = t
            self.cur_stop[2] += s
            self.cur_stop[3] += 1
        elif self.cur_stop is not None:
            self.stops.append(self.cur_stop)
            self.cur_stop = None
        # 보행자
        any_ped_in = []
        for name, (px, py, pz) in self.peds.items():
            if pz < self.hide_below:
                inside = near = False
            else:
                dpoly = point_poly_dist(px, py, self.poly)
                inside = dpoly <= self.pr
                near = dpoly <= 2.0
                sep = max(0.0, poly_poly_dist(fp, [(px, py)]) - self.pr)
                if sep < self.min_sep:
                    self.min_sep = sep
                    self.min_sep_at = dict(t=round(t, 2), ped=name, veh=[round(p.x, 2), round(p.y, 2)],
                                           ped_xy=[round(px, 2), round(py, 2)])
            for iv_map, flag in ((self.ped_iv, inside), (self.ped_near_iv, near)):
                ivs = iv_map.setdefault(name, [])
                if flag and (not ivs or ivs[-1][1] is not None):
                    ivs.append([t, None])
                elif not flag and ivs and ivs[-1][1] is None:
                    ivs[-1][1] = t
            if inside:
                any_ped_in.append(name)
        if veh_in and any_ped_in:
            self.viol_n += 1
            if self.viol_first is None:
                self.viol_first = round(t, 2)
                self.get_logger().warn(f"XW_JUDGE VIOLATION t={t:.1f} veh=({p.x:.2f},{p.y:.2f}) peds={any_ped_in}")

    # ---- 결과
    def metrics(self):
        stops = list(self.stops) + ([self.cur_stop] if self.cur_stop else [])
        eps = [dict(t0=round(a, 2), t1=round(b, 2), dur=round(b - a, 2), s=round(ss / k, 3),
                    err=round(ss / k - self.s_stop, 3)) for a, b, ss, k in stops if k > 0]
        before = [e for e in eps if self.enter_t is None or e["t0"] < self.enter_t]
        main = max(before, key=lambda e: e["dur"]) if before else None
        ent = self.enter_t
        ped_in_appr = False
        last_out = None
        for ivs in self.ped_iv.values():
            for a, b in ivs:
                b_eff = b if b is not None else (self.t_last or a)
                lo = self.approach_t if self.approach_t is not None else float("inf")
                hi = ent if ent is not None else (self.t_last or 0)
                if a < hi and b_eff > lo:
                    ped_in_appr = True
                if ent is None or a < ent:
                    last_out = max(last_out or b_eff, b_eff)
        n_assist_stop = 0
        esc = []
        if main:
            # 정지 중 BlockedEscalation 이 끼면 안 된다(계약 §4). 구간 안에서 바뀐 상태 + 구간 시작 시 유효 상태를 본다.
            prev = [b for b in self.beh if b[0] <= main["t0"]]
            win = ([prev[-1]] if prev else []) + [b for b in self.beh if main["t0"] < b[0] <= main["t1"]]
            esc = [b for b in win if any(k in b[1] for k in ("BLOCKED", "CREEP"))]
            n_assist_stop = sum(1 for a in self.assist if main["t0"] - 0.5 <= a["t"] <= main["t1"] + 0.5)

        def rnd(v):
            return None if v is None else round(v, 2)
        return dict(
            scenario=self.sid, t_first=rnd(self.t_first), t_last=rnd(self.t_last), samples=self.n,
            stop_line_s=self.s_stop, entry_s=self.s_entry,
            main_stop=main, stop_episodes=eps[:20],
            enter_t=rnd(ent), exit_t=rnd(self.exit_t), max_speed_in_crosswalk=round(self.max_speed_in, 3),
            reached=self.reached_t is not None, reached_t=rnd(self.reached_t),
            min_goal_dist=round(self.min_goal, 3) if self.min_goal < 1e9 else None,
            violations=dict(n=self.viol_n, first=self.viol_first),
            min_sep_m=round(self.min_sep, 3) if self.min_sep < 1e9 else None, min_sep_at=self.min_sep_at,
            ped_in_polygon=self._ivs(self.ped_iv), ped_near_polygon_2m=self._ivs(self.ped_near_iv),
            ped_in_while_approach=ped_in_appr, ped_last_out_before_enter=rnd(last_out),
            depart_delay_after_ped_s=rnd(ent - last_out) if (ent is not None and last_out is not None) else None,
            escalation_during_stop=esc[:10], behavior_status=self.beh[:40],
            ped_release_t=rnd(self.ped_release_t), approach_t=rnd(self.approach_t),
            assist=dict(n=len(self.assist), n_during_stop=n_assist_stop, events=self.assist[:10]),
            bt_state=dict(transitions=self.bt[:40], n_transitions=len(self.bt),
                          seen=sorted({b["state"] for b in self.bt if b["state"]}),
                          max_stopped_s=round(self.bt_max_stopped, 2),     # BT: 정지 명령부터
                          max_still_s=round(self.bt_max_still, 2),         # BT: 물리 정지(|v|<0.05)부터
                          last_stopped_sample=self.bt_last_stopped),
            occ_unknown=dict(
                frac_by_state={k: round(v[1] / v[0], 3) for k, v in self.ou_cnt.items() if v[0]},
                samples_by_state={k: v[0] for k, v in self.ou_cnt.items()},
                reasons=self.ou_reason, examples=self.ou_examples),
            vision=self.vis_cnt,
            wall_s=round(time.time() - self.t0_wall, 1))

    @staticmethod
    def _ivs(d):
        return {k: [[round(a, 2), None if b is None else round(b, 2)] for a, b in v][:20] for k, v in d.items()}

    def write(self, final=False):
        m = self.metrics()
        v, reasons = judge(m)
        m["verdict"], m["reasons"], m["final"] = v, reasons, final
        tmp = self.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(m, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.out)
        if final:
            print("XW_JUDGE", json.dumps(dict(verdict=v, reasons=reasons, main_stop=m["main_stop"],
                                              enter_t=m["enter_t"], reached=m["reached"],
                                              violations=m["violations"], min_sep_m=m["min_sep_m"],
                                              assist=m["assist"]["n"], bt_seen=m["bt_state"]["seen"],
                                              occ_unknown=m["occ_unknown"]["frac_by_state"],
                                              vision=m["vision"]),
                                         ensure_ascii=False), flush=True)
        return m

    def check_end(self):
        if time.time() - self.t0_wall > self.duration:
            raise SystemExit


def main():
    argv = rclpy.utilities.remove_ros_args(sys.argv)
    if len(argv) < 4:
        print(__doc__)
        return 2
    out, scn, sid = argv[1], argv[2], argv[3]
    dur = float(argv[4]) if len(argv) > 4 else 600.0
    rclpy.init()
    n = Judge(out, scn, sid, dur)

    def _term(*_a):
        raise SystemExit
    signal.signal(signal.SIGTERM, _term)
    try:
        rclpy.spin(n)
    except (SystemExit, KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        n.write(final=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
