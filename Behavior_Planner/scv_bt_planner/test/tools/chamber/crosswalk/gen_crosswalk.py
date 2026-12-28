#!/usr/bin/env python3
"""횡단보도 챔버 한 벌 생성기 — 월드·map_provider 번들·하니스 설계 파일·시나리오 정의 (2026-11-27, 설계 계약 v1 §5).

기하 (월드 = map 프레임, 지도 datum 0,0 — 하니스 SCV_PLANNER_ARGS 의 datum 고정과 같다):

        y
     20 +------+-------+------------------+
        |      | road  |                  |
        |      | R0000 |                  |
      2 | 보도A +-------+       보도B      |
   경로 | X00 ─ ─│ C0000 │─ ─ ─ ─ X15(목표) |
     -2 | S0000 +-------+       S0001      |
        |      | road  |                  |
        |      | R0001 |                  |
    -20 +------+-------+------------------+
       -8    11.5    18.5                36   -> x
  - 경로: y=0 직선 X00(0,0) → X15(30,0), 2 m 간격 16 노드. 횡단보도 안 노드(x=12,14,16,18)는 Zone=crosswalk, 나머지 sidewalk.
  - 횡단보도 C0000: x 11.5~18.5(길이 7 m = 차도 폭) × y -2~2(폭 4 m). 보도와 같은 높이의 고원식(raised) — 하니스 판정기
    gz_judge 가 절대 z<-0.10 을 '추락'으로 보므로 차량이 차도 높이로 내려가면 안 된다. 횡단보도 좌우 옆면(y=±2)은
    차도로 0.17 m 단차(연석) — 연석 검출이 4 m 폭 회랑 벽으로 본다.
  - semantic(1.1): sidewalk 2(S0000·S0001) · road 2(R0000 y 2..20, R0001 y -20..-2) · crosswalk 1(C0000). 서로소(경계만 공유).
    서로소 배치를 유지한다(crosswalk 35 > road 30 이라 겹쳐도 횡단보도가 이기지만, 판정기·시험이 경계만 공유하는 배치를 전제).
  - 정지선: 경로가 폴리곤에 들어가는 점(x=11.5) 에서 stop_offset_m(1.0) 뒤 = x 10.5. 판정기·감독기가 같은 값을
    crosswalk.scenario.json 에서 읽는다.
  - 보행자: 키네마틱 원기둥 모델 ped_1·ped_2(중력 끔, kinematic, 충돌 있음 → CPU ray·gpu_ray 모두에 잡힌다).
    쓰지 않을 때는 지하(z=-3, 지면 상자 하단 -0.6 아래)에 숨긴다. xw_ped_director.py 가 /gazebo/set_entity_state 로 옮긴다
    (월드에 gazebo_ros_state 플러그인, model_states 10 Hz).

산출 (--out-dir, 기본 ~/scv_sim/crosswalk):
  crosswalk.world                 하니스 월드
  crosswalk_flat.world            차도 단차 0 변형(횡단보도 옆 연석 없음) + crosswalk_flat(.pod).design.json
  crosswalk_probe.world           가시성 시험용(위 + Gazebo actor 1 명) — 하니스에는 쓰지 않는다
  bundle/{manifest.yaml,graph.json,semantic.json}       map_provider 번들(폴리곤 + 노드 Zone)
  bundle_zone_only/{manifest.yaml,graph.json}           폴리곤 없는 번들(하위 호환 시험: zone 노드 PauseBeforeEntry)
  crosswalk.design.json / crosswalk.pod.design.json     run_field_sequence_bt.sh 의 SCV_DESIGN (ppub / Pod 경로)
  crosswalk.scenario.json         기하 + 시나리오 X0~X3 보행자 스케줄(감독기·판정기 공용)

사용: gen_crosswalk.py [--out-dir DIR] [--pod-home /home/ubuntu]
"""
import argparse
import json
import math
import os

# ---------------------------------------------------------------- 기하 상수 (m)
XW_X0, XW_X1 = 11.5, 18.5          # 횡단보도 = 차도 횡단 구간 (길이 7)
XW_Y0, XW_Y1 = -2.0, 2.0           # 폭 4
SWA = (-8.0, XW_X0, -20.0, 20.0)   # 보도 A (S0000)
SWB = (XW_X1, 36.0, -20.0, 20.0)   # 보도 B (S0001)
ROAD_N = (XW_X0, XW_X1, XW_Y1, 20.0)    # R0000
ROAD_S = (XW_X0, XW_X1, -20.0, XW_Y0)   # R0001
ROAD_DROP = 0.17
BOTTOM = -0.6
ROUTE_X = [float(x) for x in range(0, 31, 2)]   # 0..30, 16 노드
STOP_OFFSET = 1.0
X3_PED = [10.5, 2.8]               # 계약 변경 11-27: 진입측 보도 x 9.5~11, |y|<=3. 폴리곤까지 1.28 m
PED_R, PED_H = 0.25, 1.7
PED_MODELS = ("ped_1", "ped_2")
HIDE_Z = -3.0
# 차체(URDF base box 0.98 x 0.745) — gz_judge ScenarioTracker 기본값과 같다
FOOT_L, FOOT_W = 0.98, 0.745

SIDEWALK_RGBA = "0.55 0.55 0.55 1"
ROAD_RGBA = "0.25 0.25 0.28 1"
XW_RGBA = "0.62 0.62 0.60 1"
STRIPE_RGBA = "0.95 0.95 0.95 1"
PED_RGBA = "0.85 0.15 0.55 1"

CLASS_DEFAULTS = {   # SCV_MapManager map_generator/map_layer/semantic_classes.py (1.1) 와 같은 값
    "sidewalk":    {"traversable": True,  "cost_weight": 1.0,    "speed_limit": 2.0, "priority": 10},
    "gps_denied":  {"traversable": True,  "cost_weight": 1.0,    "speed_limit": 1.2, "priority": 12},
    "shared_road": {"traversable": True,  "cost_weight": 2.0,    "speed_limit": 0.5, "priority": 15},
    "road":        {"traversable": False, "cost_weight": 1000.0, "speed_limit": 0.0, "priority": 30},
    "crosswalk":   {"traversable": True,  "cost_weight": 5.0,    "speed_limit": 0.5, "priority": 35},
}

HEADER = """<?xml version="1.0"?>
<sdf version="1.7">
  <world name="scv_log_world">
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <latitude_deg>35.91361</latitude_deg>
      <longitude_deg>128.80308</longitude_deg>
      <elevation>0</elevation>
      <heading_deg>180</heading_deg>
    </spherical_coordinates>
    <physics type="ode"><real_time_update_rate>1000</real_time_update_rate>
      <max_step_size>0.001</max_step_size></physics>
    <scene><ambient>0.6 0.6 0.6 1</ambient></scene>  <!-- sky 없음: gpu_ray 가 하늘 돔을 ~8.8 m 벽으로 본다(11-27 Pod probe) -->
    <light name="sun" type="directional"><pose>0 0 20 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse><direction>-0.3 0.2 -0.9</direction>
      <cast_shadows>false</cast_shadows></light>
    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">
      <ros><namespace>/gazebo</namespace></ros><update_rate>10.0</update_rate></plugin>
"""
FOOTER = "  </world>\n</sdf>\n"


def _geom_box(name, x0, x1, y0, y1, z0, z1, rgba, collide=True):
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    g = f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
    out = ""
    if collide:
        out += f"""        <collision name="c_{name}"><pose>{cx:.3f} {cy:.3f} {cz:.4f} 0 0 0</pose>{g}</collision>\n"""
    out += (f"""        <visual name="v_{name}"><pose>{cx:.3f} {cy:.3f} {cz:.4f} 0 0 0</pose>{g}\n"""
            f"""          <material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>\n""")
    return out


def ground_model(drop=ROAD_DROP):
    """정적 지면 한 모델(링크 1개에 상자 여러 개) — 모델당 고정 오버헤드(1.7 MB)를 피한다(10/14 메모리 실측)."""
    parts = ""
    # 차도 바닥: 전 범위, 상면 -0.17
    parts += _geom_box("road", SWA[0], SWB[1], SWA[2], SWA[3], BOTTOM, -drop if drop > 0 else -0.01, ROAD_RGBA)
    # 보도 A·B·고원식 횡단보도: 차도 바닥 위에 얹는다(상면 0)
    zb = -drop if drop > 0 else -0.01    # 단차 0(평면 변형): 차도 상면을 -0.01 로, 보도 상자는 그 위 1 cm
    parts += _geom_box("sidewalk_a", *SWA, zb, 0.0, SIDEWALK_RGBA)
    parts += _geom_box("sidewalk_b", *SWB, zb, 0.0, SIDEWALK_RGBA)
    parts += _geom_box("crosswalk", XW_X0, XW_X1, XW_Y0, XW_Y1, zb, 0.0, XW_RGBA)
    # 줄무늬(시각 전용, 4 mm) — 보행 방향(x)으로 긴 띠 4줄
    for i, yc in enumerate((-1.5, -0.5, 0.5, 1.5)):
        parts += _geom_box(f"stripe{i}", XW_X0 + 0.5, XW_X1 - 0.5, yc - 0.25, yc + 0.25, 0.0, 0.004,
                           STRIPE_RGBA, collide=False)
    return f"""    <model name="xw_ground"><static>true</static>
      <pose>0 0 0 0 0 0</pose>
      <link name="link">
{parts}      </link>
    </model>
"""


def ped_model(name, x, y):
    """키네마틱 보행자 원기둥. 중력 끔 + kinematic: 물리가 밀지 않고 set_entity_state 가 정한 자리에 있다.
    충돌이 있으므로 CPU ray(물리 레이캐스트)·gpu_ray(렌더) 모두에 잡히고, 차량이 부딪히면 실제로 막힌다."""
    z = HIDE_Z
    return f"""    <model name="{name}">
      <pose>{x:.2f} {y:.2f} {z:.2f} 0 0 0</pose>
      <link name="body">
        <gravity>false</gravity><kinematic>true</kinematic>
        <inertial><mass>70</mass></inertial>
        <collision name="c"><geometry><cylinder><radius>{PED_R}</radius><length>{PED_H}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{PED_R}</radius><length>{PED_H}</length></cylinder></geometry>
          <material><ambient>{PED_RGBA}</ambient><diffuse>{PED_RGBA}</diffuse></material></visual>
      </link>
    </model>
"""


def actor_probe():
    """가시성 시험용 Gazebo actor: 보도 A (6, 2.5) 근처에서 y 방향 1 m 왕복(걷기 애니메이션)."""
    return """    <actor name="actor_walker">
      <skin><filename>walk.dae</filename><scale>1.0</scale></skin>
      <animation name="walking"><filename>walk.dae</filename><scale>1.0</scale><interpolate_x>true</interpolate_x></animation>
      <script><loop>true</loop><delay_start>0</delay_start><auto_start>true</auto_start>
        <trajectory id="0" type="walking">
          <waypoint><time>0</time><pose>6 2.0 0 0 0 1.5708</pose></waypoint>
          <waypoint><time>2</time><pose>6 3.0 0 0 0 1.5708</pose></waypoint>
          <waypoint><time>2.5</time><pose>6 3.0 0 0 0 -1.5708</pose></waypoint>
          <waypoint><time>4.5</time><pose>6 2.0 0 0 0 -1.5708</pose></waypoint>
          <waypoint><time>5</time><pose>6 2.0 0 0 0 1.5708</pose></waypoint>
        </trajectory>
      </script>
    </actor>
"""


def world(probe=False, drop=ROAD_DROP):
    s = HEADER + ground_model(drop)
    for i, m in enumerate(PED_MODELS):
        s += ped_model(m, -6.0 + 2.0 * i, -12.0)
    if probe:
        s += actor_probe()
    return s + FOOTER


# ---------------------------------------------------------------- 번들
def rect(x0, x1, y0, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def area(ring):
    a = 0.0
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
        a += x0 * y1 - x1 * y0
    return abs(a) / 2


def semantic():
    polys = [("S0000", "sidewalk", rect(*SWA)), ("S0001", "sidewalk", rect(*SWB)),
             ("R0000", "road", rect(*ROAD_N)), ("R0001", "road", rect(*ROAD_S)),
             ("C0000", "crosswalk", rect(XW_X0, XW_X1, XW_Y0, XW_Y1))]
    return {
        "version": "1.1",
        "map_origin": {"easting": 0.0, "northing": 0.0, "zone": "52S"},
        "frame": "map",
        "classes": list(CLASS_DEFAULTS),
        "class_defaults": CLASS_DEFAULTS,
        "Polygon": [{"ID": pid, "class": c, "exterior": ring, "holes": [], "z": 0.0,
                     "area_sqm": round(area(ring), 3), "properties": dict(CLASS_DEFAULTS[c]),
                     "source": {"generator": "gen_crosswalk.py"}} for pid, c, ring in polys],
    }


def graph(with_zone=True):
    nodes, links = [], []
    for i, x in enumerate(ROUTE_X):
        n = {"ID": f"X{i:02d}", "NodeType": 1,
             "GpsInfo": {"Lat": 0.0, "Long": 0.0, "Alt": 0.0},
             "UtmInfo": {"Easting": x, "Northing": 0.0, "Zone": "sim"},
             "Position": {"X": x, "Y": 0.0}, "Heading": 0.0, "src": "gps"}
        if with_zone:
            n["Zone"] = "crosswalk" if XW_X0 <= x <= XW_X1 else "sidewalk"
        nodes.append(n)
    for i in range(len(ROUTE_X) - 1):
        links.append({"ID": f"L{i:02d}", "FromNodeID": f"X{i:02d}", "ToNodeID": f"X{i + 1:02d}",
                      "Length": ROUTE_X[i + 1] - ROUTE_X[i], "Bidirectional": True})
    return {"Node": nodes, "Link": links}


def manifest(sem):
    m = {"map_id": "xw_crosswalk_sim", "format_version": 1,
         "utm": {"zone": 52, "zone_letter": "S", "northern": True,
                 "origin_easting": 0.0, "origin_northing": 0.0},
         "pcd_layers": []}
    if sem is not None:
        counts, areas = {}, {}
        for p in sem["Polygon"]:
            counts[p["class"]] = counts.get(p["class"], 0) + 1
            areas[p["class"]] = round(areas.get(p["class"], 0.0) + p["area_sqm"], 2)
        m["semantic"] = {"file": "semantic.json", "version": sem["version"], "n_polygons": len(sem["Polygon"]),
                         "class_counts": counts, "class_area_sqm": areas}
    return m


def dump_yaml(d, path):
    try:
        import yaml
        with open(path, "w") as f:
            yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)
    except ImportError:            # JSON 은 YAML 의 부분집합이다
        with open(path, "w") as f:
            json.dump(d, f, indent=1)


# ---------------------------------------------------------------- 시나리오
def scenarios():
    """보행자 스케줄. 위상(phase) 목록을 순서대로 실행한다(xw_ped_director.py).
      start: "t0"(감독기 시작 즉시) | {"vehicle_s_ge": s}(차량 경로 진행거리 s 이상)
      visible_before_start: true 면 시작 전에도 첫 점에 서 있다(아니면 지하에 숨김)
      phases: {"walk": [[x,y],...], "speed": v} | {"wait_vehicle_stop": {"hold_s": h, "timeout_s": T}}
              | {"wait_s": n} | {"hide": true}
      wait_vehicle_stop: 차량이 정지선 근처(s ∈ [s_stop-3, entry])에서 멈춘(|v|<0.05, 0.5 s) 뒤 hold_s 를 더 기다린다.
                         timeout_s 안에 차량이 안 멈추면 그 시점부터 hold_s 를 센다(판정기가 위반으로 잡는다)."""
    s_stop = XW_X0 - STOP_OFFSET
    return {
        "X0": {"desc": "보행자 없음", "peds": []},
        "X1": {"desc": "접근 중 보행자가 횡단보도를 건넘(먼 쪽→가까운 쪽, 이탈 후 보도 A 북쪽으로)",
               "peds": [{"model": "ped_1", "start": {"vehicle_s_ge": s_stop - 3.0},
                         "phases": [{"walk": [[20.0, 1.3], [11.1, 1.3], [11.1, 9.0]], "speed": 0.6},
                                    {"hide": True}]}]},
        "X2": {"desc": "보행자가 횡단보도 위에 머묾(차량 정지 후 40 s), 이후 보도 B 로 떠남",
               "peds": [{"model": "ped_1", "start": {"vehicle_s_ge": s_stop - 8.0},
                         "phases": [{"walk": [[20.5, 0.6], [15.0, 0.6]], "speed": 0.8},
                                    {"wait_vehicle_stop": {"hold_s": 40.0, "timeout_s": 90.0}},
                                    {"walk": [[15.0, 0.6], [20.5, 0.6], [20.5, 6.0]], "speed": 0.8},
                                    {"hide": True}]}]},
        "X3": {"desc": "보행자가 진입측 보도 A(x 10.5, y 2.8)에 서 있음(폴리곤+0.5 밖, +2.0 안). 차량 정지 20 s 뒤 떠남",
               "peds": [{"model": "ped_1", "start": "t0", "visible_before_start": True,
                         "phases": [{"walk": [X3_PED], "speed": 0.6},
                                    {"wait_vehicle_stop": {"hold_s": 20.0, "timeout_s": 240.0}},
                                    {"walk": [X3_PED, [6.0, 10.0]], "speed": 0.8},
                                    {"hide": True}]}]},
    }


def scenario_doc():
    poly = rect(XW_X0, XW_X1, XW_Y0, XW_Y1)
    # X3 보행자 위치 검산: 폴리곤까지 거리
    px, py = X3_PED
    d3 = math.hypot(max(XW_X0 - px, 0, px - XW_X1), max(XW_Y0 - py, 0, py - XW_Y1))
    return {
        "name": "crosswalk_v1",
        "frame": "world=map (datum 0,0)",
        "crosswalk": {"id": "C0000", "polygon": poly},
        "route": [[x, 0.0] for x in ROUTE_X],
        "goal": [ROUTE_X[-1], 0.0],
        "entry_s": XW_X0 - ROUTE_X[0],
        "stop_offset_m": STOP_OFFSET,
        "stop_line_s": XW_X0 - STOP_OFFSET - ROUTE_X[0],
        "footprint": {"length": FOOT_L, "width": FOOT_W},
        "ped": {"radius": PED_R, "height": PED_H, "models": list(PED_MODELS), "hide_z": HIDE_Z},
        "x3_ped_dist_to_polygon_m": round(d3, 3),
        "scenarios": scenarios(),
    }


def design(out_dir, home_out, name, graph_path, world_file="crosswalk.world"):
    return {
        "name": name,
        "world": f"{home_out}/{world_file}",
        "graph": graph_path,
        "route": {"nodes": len(ROUTE_X), "length_m": ROUTE_X[-1] - ROUTE_X[0], "spacing_m": 2.0,
                  "start": [ROUTE_X[0], 0.0], "goal": [ROUTE_X[-1], 0.0], "goal_node": f"X{len(ROUTE_X) - 1:02d}"},
        # 스폰: datum 밖(-3,-1), 경로와 평행. RC 2 m 전진 후 자율 전환 → 첫 노드 근처에서 합류.
        "spawn": {"x": -3.0, "y": -1.0, "yaw_to_route": 0.0, "rc_distance_m": 2.0},
        "crosswalk": {"polygon_id": "C0000", "entry_x": XW_X0, "stop_line_x": XW_X0 - STOP_OFFSET},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.expanduser("~/scv_sim/crosswalk"))
    ap.add_argument("--pod-home", default="/home/ubuntu")
    a = ap.parse_args()
    out = os.path.abspath(a.out_dir)
    os.makedirs(os.path.join(out, "bundle"), exist_ok=True)
    os.makedirs(os.path.join(out, "bundle_zone_only"), exist_ok=True)

    open(os.path.join(out, "crosswalk.world"), "w").write(world())
    open(os.path.join(out, "crosswalk_probe.world"), "w").write(world(probe=True))
    # 평면 변형: 차도 단차 0. 횡단보도 옆면 연석이 점유(폴리곤+0.5) 안에 '정적 장애물'로 잡히는지 가르는 대조용.
    open(os.path.join(out, "crosswalk_flat.world"), "w").write(world(drop=0.0))
    sem = semantic()
    json.dump(sem, open(os.path.join(out, "bundle", "semantic.json"), "w"), indent=1)
    json.dump(graph(), open(os.path.join(out, "bundle", "graph.json"), "w"), indent=1)
    dump_yaml(manifest(sem), os.path.join(out, "bundle", "manifest.yaml"))
    json.dump(graph(), open(os.path.join(out, "bundle_zone_only", "graph.json"), "w"), indent=1)
    dump_yaml(manifest(None), os.path.join(out, "bundle_zone_only", "manifest.yaml"))
    json.dump(scenario_doc(), open(os.path.join(out, "crosswalk.scenario.json"), "w"), indent=1, ensure_ascii=False)

    pod_out = f"{a.pod_home}/scv_sim/crosswalk"
    for fname, home in (("crosswalk.design.json", out), ("crosswalk.pod.design.json", pod_out)):
        json.dump(design(out, home, "crosswalk_v1", f"{home}/bundle/graph.json"),
                  open(os.path.join(out, fname), "w"), indent=1, ensure_ascii=False)
    for fname, home in (("crosswalk_flat.design.json", out), ("crosswalk_flat.pod.design.json", pod_out)):
        json.dump(design(out, home, "crosswalk_v1_flat", f"{home}/bundle/graph.json", "crosswalk_flat.world"),
                  open(os.path.join(out, fname), "w"), indent=1, ensure_ascii=False)
    for fname, home in (("crosswalk_zone_only.design.json", out), ("crosswalk_zone_only.pod.design.json", pod_out)):
        json.dump(design(out, home, "crosswalk_v1_zone_only", f"{home}/bundle_zone_only/graph.json"),
                  open(os.path.join(out, fname), "w"), indent=1, ensure_ascii=False)
    print(f"{out}: world, probe world, bundle(semantic {len(sem['Polygon'])}: "
          f"{[p['class'] for p in sem['Polygon']]}), bundle_zone_only, design(local/pod), scenario.json")
    print(f"  crosswalk x {XW_X0}..{XW_X1} y {XW_Y0}..{XW_Y1}, stop line x={XW_X0 - STOP_OFFSET}, "
          f"X3 ped dist to polygon {scenario_doc()['x3_ped_dist_to_polygon_m']} m")


if __name__ == "__main__":
    main()
