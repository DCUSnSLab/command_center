# scv_bt_planner 통합 가이드 (팀원용)

2026-10-15 기준, main 9cb6889 이후. 질문은 PR #23·#24·#25 스레드 또는 Park 에게.

BT 행동 플래너는 **기존 simple_behavior_planner 와 같은 입출력 계약** 위에서 "다음 행동" 결정만 BehaviorTree.CPP v4 트리로 바꾼 것입니다.
**기본값은 전부 현행 유지**(simple BP 기동, BT 미기동)라 아무것도 하지 않으면 동작이 바뀌지 않습니다.

## 1. 한눈에

| 항목 | 내용 |
|---|---|
| 패키지 | `Behavior_Planner/scv_bt_planner` (C++17, ament_cmake) |
| 외부 의존 | `behaviortree_cpp` 4.x (`sudo apt install ros-humble-behaviortree-cpp`, 4.10 확인) · `hunter_msgs`(SCV 슈퍼프로젝트 `src/vehicle/hunter_ros2`) |
| 의존 없을 때 | CMake 가 경고 후 **패키지를 건너뜀** — 나머지 빌드·기본 런치 영향 없음 |
| 켜는 방법 | 런치 인자 `behavior_planner:=simple|bt|shadow` (`scv_system.launch.py`, `field_drive.launch.py`) |
| 입력 | `/planned_path_detailed`(PlannedPath), 위치(`/odom` 또는 `/odometry/global`), `/goal_status`, `/hunter_status`, `/emergency_stop`, `/stop_flag`, `/map_provider_node/utm`(datum), `/costmap`(합류 통행성) |
| 출력(active) | `/multiple_waypoints` 또는 `/target_waypoints`, `/mppi_update_params`, `/pause_command`, `/behavior_status`, `/blocked_assist_request`, `/behavior/localization_hint` — simple BP 와 동일 토픽 |
| 출력(shadow) | 위 토픽에 `/bt/` 접두. 명령 없음 |
| 항상 | `/bt/behavior` — 결정이 바뀔 때마다 `행동|에스컬레이션|목표노드|zone=..|type=..` |
| 기록 | `bt_log_file:=auto` → `~/.ros/btlog/bt_<시각>.btlog` (틱 단위 전이, `test/tools/btlog_to_csv.py` 로 CSV) |

## 2. 설치·빌드

```
sudo apt install ros-humble-behaviortree-cpp        # 4.10.0, 한 번만
cd ~/SCV && colcon build --packages-select scv_bt_planner command_center_launch
```
- 차량은 플레인 빌드(심볼릭 아님)라 런치·XML·yaml 을 고쳐도 **재빌드해야 반영**됩니다.
- 소스 빌드가 필요하면 `src/third_party/BehaviorTree.CPP`(4.10.0 서브모듈, SCV 슈퍼프로젝트 `feature/bt-planner`) 를 쓰고 `--cmake-args -DBTCPP_EXAMPLES=OFF -DBTCPP_BUILD_TOOLS=OFF`.
- v3(`behaviortree_cpp_v3`)와 패키지명이 달라 공존합니다.

## 3. 운용 순서 (권장)

1. **shadow 로 먼저** — simple 이 주행하고 BT 는 결정만 방송. 실차 위험 0.
   ```
   ros2 launch command_center_launch scv_system.launch.py behavior_planner:=shadow bt_log_file:=auto
   ros2 bag record /bt/behavior /behavior_status /bt/behavior_status /bt/mppi_update_params /mppi_update_params \
                   /bt/multiple_waypoints /multiple_waypoints /goal_status /odometry/global /hunter_status
   ```
   `/bt/behavior_status` 와 `/behavior_status`, `/bt/multiple_waypoints` 와 `/multiple_waypoints` 가 같은 시각에 같은 값이면 동등.
   (bag 137 재생 기준: 전이 34건 순서 동일, 시각 차 ≤0.07 s, 목표 일치 99.7 %.)
2. **bt 로 전환** — `behavior_planner:=bt`. simple 은 뜨지 않고 BT 가 기존 토픽으로 명령.
3. 문제 시 인자만 빼면 즉시 현행으로 복귀(코드 변경 불필요).

`field_drive.launch.py`(개인 운용 런치)도 같은 인자를 받습니다.

## 4. 결정 구조 (수정할 때 알아야 할 것)

- 트리: `behavior_trees/scv_behavior.xml`. **모든 노드가 즉시 SUCCESS/FAILURE** 를 돌려주는 결정 트리이고 20 Hz 마다 루트부터 다시 평가합니다. RUNNING 을 쓰지 않으므로 상태(에스컬레이션 타이머·pause 발동·발행 이력)는 `Context`(`bt_nodes.hpp`)에 둡니다.
- 순서: SafetyGuards(비상정지→Stop) → MissionReady → SafetyPause → AvoidHazardWaypoints(기본 비활성) → CrosswalkRules(ForceSuccess[Fallback: CrosswalkStop → ZoneEntryRules(zone 횡단보도 진입 pause)]) → BlockedEscalation[SelectBehavior] → RefreshWaypoints.
- SelectBehavior(Fallback): NeedsReverse → IsTurn 좌/우 → CrosswalkActive → ZoneIs crosswalk/shared_road/gps_denied/road → 기본 Drive(sidewalk).
- 횡단보도(4-1절): semantic crosswalk 폴리곤이 있으면 `CrosswalkStop` 이 맡고(SUCCESS), 없으면 FAILURE 로 기존 zone pause 경로.
- 그림: `docs/pres/graph/bt_tree_part1_top.png`(상위), `bt_tree_part2_select.png`(행동 선택) — 노드별 근거·전이 조건 포함. Graphviz 소스 `.dot` 동봉.
- 행동 프로필: `config/behavior_profiles.yaml` = `node_profiles`(node_type → 현행 behavior_modifiers 와 **동일 값**) × `overlays`(구역·회전). MPPIParams = smppi baseline × node_profile × overlay. `Drive(sidewalk)` 는 overlay 없음 = simple 과 같은 결정.
- 구역(Zone): graph.json 의 `Node.Zone`(`sidewalk|road|crosswalk|shared_road|gps_denied`). 없으면 sidewalk. 전달은 토픽으로: map_provider 가 `MapNode.zone` 에 실어 발행 → path_planner 가 경로 노드에 그대로 복사 → BT 는 `PlannedPath.path_data.nodes[].zone` 을 읽는다. **SCV_MapManager 의 `map_interfaces`(MapNode `zone` 필드, 브랜치 `feature/mapnode-zone_park`) 와 함께 빌드해야 한다.** 번들 graph.json 에 Zone 이 없으면 빈 값으로 와서 종전과 같은 동등성 모드. 모르는 값은 경고 후 sidewalk. `map_file_path`(파일 직접 읽기)는 하위 호환용으로 남겨 두었고, 경로 노드에 zone 이 없을 때만 참조한다.

### 4-1. 횡단보도 (2026-11-27)

| 항목 | 내용 |
|---|---|
| 켜지는 조건 | `crosswalk.enable`(기본 true) AND `/map_provider_node/semantic` 에 `class_name=="crosswalk"` 폴리곤이 있음. 아니면 무동작 → zone pause(동등성) |
| 상태기 | NONE →(정지선 ≤ 6 m) APPROACH(≤0.5 m/s) →(≤0.3 m·지나침) STOPPED(정지) →(물리 정지 |v|<0.05 후 ≥2 s, 비어 있음 1.5 s 연속; 속도 미상이면 명령 시점부터) CROSSING(≤0.5 m/s) →(폴리곤 밖 1 m) NONE. 30 s 넘게 막히면 정지 유지 + assist(15 s 반복), CREEP 없음 |
| 정지 방법 | `/pause_command` 0.6 s 를 0.2 s 마다 재발행(smppi pause 연장). `/emergency_stop` 은 쓰지 않음. 정지 중 정체 에스컬레이션 정지(`crosswalk_hold`) |
| 점유 | `crosswalk.occupancy_source`: `pointcloud`(기본 원시 `/velodyne_points` + 국소 지면 위 0.3~2.2 m 높이 필터) / `costmap`(`/costmap`, 셀 ≥ 100) / `none`. 폴리곤+0.5 m 안 ≥ 3. 오래된(>1 s) 입력, costmap 커버리지 < `occupancy_min_coverage`(0.9), 점군 최원점 > `cloud_max_range_m`(20) = 미상 → 비어 있지 않음(사유 JSON `occ_unknown`·assist 문구) |
| 검출 | `/pcdet/detections` TEXT `"<Class> <id>"`, Pedestrian·Cyclist, 폴리곤+2 m 안, 0.5 s 이내. `crosswalk.use_detections` |
| 비전(주 판정) | `scripts/xw_vision_fusion.py`: `/yolo/detections`(YOLO 사람 박스) + 박스 안 `/velodyne_points` 투영 거리 → `/xw/vision/detections`(같은 TEXT 형식). 신선(0.5 s)하면 camera_link 기준 80°·0.5~15 m 부채꼴 안 라이다 점유 제외, 밖·끊김은 라이다 백업. `crosswalk.vision.*` |
| 상태 토픽 | `/bt/crosswalk_state` JSON `{"state","poly_id","dist_to_stop","occ_points","occ_unknown","vision","peds","stopped_s","still_s"}` (모드 무관) |
| 로그 | `[XW] APPROACH -> STOPPED poly=xw_1: dist_to_stop=0.30 m <= tol 0.30 (occ=20 peds=[Pedestrian 7])` |
| 코드 | 상태기·기하 `crosswalk_monitor.{hpp,cpp}`(ROS 무의존, `test_crosswalk_monitor`), 노드 `CrosswalkStop`·`CrosswalkActive`(`bt_nodes.cpp`), ROS 입출력 `bt_planner_node.cpp`(`fillCrosswalkInput`·`countGrid`·`countCloud`·`onDetections`) |

점유 소스를 원시 점군 + 높이 필터로 고른 이유(11-27 V100 시뮬): 처음 기본이던 `/costmap` 은 횡단보도 옆 연석(0.17 m 단차)을
~420 셀 장애물로 세고, 단차 없는 평지에서도 1~18 셀이 깜빡여 보행자가 없어도 영영 출발하지 못했다(X0 FAIL, assist 23 회).
`/costmap` 은 smppi 가 피해야 할 모든 것(연석 포함)을 담는 게 맞으니 '사람이 있나' 판정과 목적이 다르다. 원시 `/velodyne_points` 에
국소 지면(0.5 m 칸 주변 3x3 최저점) 위 0.3~2.2 m 만 세면 연석·지면은 빠지고 보행자는 남는다(X0 PASS). 경사는 칸 단위로 흡수된다.
`/velodyne_points_curb`(연석 검출기 출력)는 가상 벽 점이 섞이므로 쓰지 않는다. 한계: 폴리곤+0.5 m 안의 고정 기둥·화분 같은
0.3 m 이상 구조물은 계속 점유로 잡힌다 — 그런 자리는 지도 폴리곤을 그만큼 비켜 그리거나 `occupancy_margin_m` 를 줄인다.

비전을 주 판정으로 둔 이유(11-28): 연석이 `/costmap` 점유로 잡히는 것은 시뮬 전용이 아니다 — `curb_detection_node` 가 연석 너머 차도에
가상 벽을 세우는 것이 설계이고 실차 `field_drive.launch.py` 도 같은 체인이다. 실제 횡단보도는 차도 면이라 내부 전체가 벽이 될 수 있다.
높이 필터 점유도 고정 구조물·경사·차체 피치에 흔들리므로, '사람인가'는 카메라가 판단하고 거리만 라이다로 잰다. 카메라 시야(D455 ~90°)
밖과 카메라 끊김은 라이다 점유가 메운다. 한계: YOLO 미검출(가림·역광·야간)은 시야 안에서 백업되지 않는다 —
보수적으로 가려면 `vision.suppress_lidar_in_fov:=false`. 융합 노드는 `perception_interface` 를 실행 시 import 한다(빌드 의존 아님).

## 5. 확장 방법

| 하고 싶은 것 | 손댈 곳 |
|---|---|
| 새 조건/행동 노드 | `bt_nodes.hpp/.cpp` 에 클래스 추가 → `registerScvNodes()` 등록 → XML 에 배치. 즉시 SUCCESS/FAILURE 만 반환할 것 |
| 구역별 속도·가중치 | `behavior_profiles.yaml` `overlays` 값 (코드 변경 없음, 재빌드만) |
| node_type 프로필 | `behavior_profiles.yaml` `node_profiles` — simple 의 behavior_modifiers 와 같이 유지해야 동등성 보존 |
| 에스컬레이션 시간 | `config/bt_planner_params.yaml` `blocked.*` (detect 4 s → wait 12 s → creep 10 s → assist 15 s 반복) |
| 회전 판정 | `turn.min_deg`(35) `turn.window_m`(6) |
| 트리 편집 | Groot2 로 XML 편집 가능(노드 모델은 `registerScvNodes` 의 포트 정의) |

변경 뒤 확인 순서: `colcon test --packages-select scv_bt_planner`(gtest 6 바이너리 77건 — `test_behavior_tree` 가 실제 XML 을 로드해 결정 순서·포트 값·에스컬레이션을 틱 단위로 확인하고 틱 비용 `[BENCH]` 를 찍는다) → `test/tools/shadow_smoke.py` → bag 재생 `test/tools/run_replay_compare.sh` → 챔버(Gazebo) `test/tools/chamber/`.

## 6. 검증 도구

| 도구 | 용도 |
|---|---|
| `test/tools/btlog_to_csv.py run.btlog --summary --ticks` | 전이 기록 → CSV, 노드별 SUCCESS/FAILURE, 틱별 경로 |
| `test/tools/bt_viewer.py --port 1667 [--design …]` | 실시간 트리 색칠·지도(`groot2_port:=1667` 필요, PyQt5·pyzmq) |
| `test/tools/scvsys_modes.sh <install/setup.bash> [domain]` | scv_system 3모드 기동 가용성 점검 |
| `test/tools/replay_compare.py`, `run_replay_compare.sh` | bag 재생 simple vs BT 결정 비교 |
| `test/tools/chamber/` | Gazebo 챔버 A/B 하니스(V100 Pod 스크립트 포함) |
| 노드 로그 `[TICK]` | 틱 비용 통계(평균·최대·주기 초과 횟수), `tick_stats_sec`(기본 60 s, 0 = 끔). 한 틱이 주기(50 ms)를 넘기면 즉시 경고 |

## 7. 알려진 제약·미구현

1. Zone 은 map_provider → path_planner → PlannedPath 로 전달된다(4절). 번들에 Zone 을 넣는 도구는 SCV_MapManager `ros2 run map_generator graph_zones --bundle ~/scv_maps/<map_id> [--set ID=zone …] --write`(dry-run 기본; 음영 게이트→gps_denied, semantic crosswalk 폴리곤→crosswalk 자동, 나머지 수동). **차량 운용 번들에는 아직 적용 전** — 횡단보도·도로 구간 노드 ID 를 정해 적용해야 구역 행동이 켜진다. 차량 워크스페이스는 SCV_MapManager 의 `zone` 필드 포함 버전으로 `map_interfaces` 를 다시 빌드해야 한다(의존 패키지 전체 재빌드). 챔버(V100 Pod)에서는 10/19 경로 전달·구역 행동(crosswalk pause, shared_road 감속)을 확인했다.
2. 인지 입력 미사용: 장애물·구덩이는 코스트맵을 통해 SMPPI 가 피하고, BT 는 막힘 에스컬레이션만 담당. 위험 코스 통과 여부는 perception 품질에 좌우됨(10/08 Pod: 차량 perception 으로는 simple·bt 모두 S1 구덩이 실패).
3. 미이식: probe far_wall 분류, node_type 12/13 재계획, 후방 목표 자동 후진(`reverse.allow_behind_goal` 기본 false), traffic_light 정지.
4. `AvoidHazardWaypoints` 는 기본 비활성(`hazard.enable=false`) — 챔버에서 hold 교착이 있어 켜지 말 것.
5. simple BP 의 `join_frame_fix`(기본 false)는 합류 프레임 결함 수정 스위치 — 팀 결정 전까지 끔.

## 8. 함정 (실제로 겪은 것)

- 횡단보도 상태기는 `path_id` 가 바뀔 때만 리셋한다(같은 id 재발행은 유지) — 정지 중 리셋되면 정지·wait_timeout 타이머가 처음부터 돈다.
- BT XML 에 새 노드를 넣고 C++ 등록 없이 올리면 `Node not recognized` 로 노드가 죽는다 — XML 과 C++ 는 함께 빌드·배포.
- 차량 git 전역 신원이 backgroundmin 이라 차량에서 커밋하면 그 이름이 찍힌다 — `git -c user.name=…` 로 명시.
- `ros2 run` 래퍼를 kill 하면 자식 `bt_planner_node` 가 살아남는다 — `pkill -x bt_planner_node`.
- 스모크에서 위치를 순간이동시키면 teleport 재정렬·4 s 정체 감지가 발동(정상) — 점진 이동.
- `.btlog` 는 20 Hz 에서 약 4 MB/10 min. 장시간 주행이면 `bt_log_file` 경로를 큰 디스크로.

## 9. 이력

- 9/28 신축 → 10/03 `BT_implement` 태그 → PR #23 main 병합(10/12) → PR #24 전이 기록(10/13) → PR #25 scv_system 스위치(10/13). 설계 원칙·검증 수치는 `README.md`, `docs/PRESENTATION_GUIDE.md`, `docs/pres/numbers.md`.
