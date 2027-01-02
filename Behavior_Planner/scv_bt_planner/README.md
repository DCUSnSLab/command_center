# scv_bt_planner

SCV 행동 플래너의 BehaviorTree.CPP(v4) 신축본. `simple_behavior_planner` 와 **같은 입출력 계약**(토픽·메시지) 위에서
"다음 행동"만 BT 로 판단한다.

> **2026-12-22 구성.** 기본 동작은 전역 경로의 단순 추종이고, 상황별 동작은 `BehaviorSelector` 안에서만 고른다.
> graph 지도에서는 노드 위치·연결만 읽는다. 노드 유형(type)과 구역(zone)은 쓰지 않는다. 주행 상황은 이 노드가 센서·위치 추정 품질과
> 인지 모듈 결과로 직접 판단한다. `simple_behavior_planner` 와의 **결정 동등성은 목표가 아니다**.
> 루트 순서: `SafetyGuards → SelfDiagnosis → MissionReady → BehaviorSelector → RefreshWaypoints` (그림 `docs/diagrams/bt_2_tree_order.svg`,
> `bt_5_behavior_select.svg`). 설계 문서: claude.ai/artifact/BFLHvg8jxnqx1Kv1hnXuBC (2026-09-28, 이전 구성 기준).
>
> **2026-12-22 정지 거리 수정.** 경유점은 1.6 m 앞에서 도달 처리되는데, 횡단보도 경로선을 직전 노드부터 만들어 그 순간 차량 투영이 잘렸다.
> 정지선까지 거리가 짧게 계산돼 일찍 섰다(폐루프에서 노드 간격 2 m 일 때 0.45 m, 1 m 일 때 1.45 m 앞). 지난 노드를 5 m 이상 이어 붙여
> 고쳤다(`CrosswalkStop`, 시험 `CrosswalkDistanceUnaffectedByGoalAdvance`). PR #33 의 b1509ff 에는 이 결함이 남아 있다.

## 구성

| 파일 | 역할 |
|---|---|
| `behavior_trees/scv_behavior.xml` | 트리 (Groot2 편집 가능). 모든 노드가 즉시 SUCCESS/FAILURE 를 돌려주는 결정 트리 |
| `config/behavior_profiles.yaml` | 기본(base) 프로필 + BT 오버레이(행동별) |
| `config/bt_planner_params.yaml` | 노드 파라미터 (이름은 simple_behavior_planner 와 동일) |
| `src/path_manager.cpp` | 합류·통과 이력 (원본 path_manager.py 이식, gtest 로 동등성 검증) |
| `src/blocked_wait_monitor.cpp` | NORMAL→BLOCKED_WAIT→CREEP→ASSIST (원본 이식) |
| `include/scv_bt_planner/situation.hpp`, `src/situation.cpp` | 상황 판단: 환경(라이다 수신·위치 신뢰도·통로 폭)과 사람(마주 옴·앞사람·추월 가능). ROS 무의존 |
| `src/profiles.cpp` | smppi baseline × 기본 프로필 × 오버레이 → MPPIParams |
| `include/scv_bt_planner/self_diagnosis.hpp` | 차량 자가 진단(`/hunter_status` 오류 코드·모터 드라이버·배터리·수신 끊김). ROS 무의존 |
| `src/crosswalk_monitor.cpp` | 횡단보도 상태기(NONE→APPROACH→STOPPED→CROSSING) + 폴리곤·경로 기하. ROS 무의존 |
| `src/bt_nodes.cpp` | 조건/액션/데코레이터 + Context |
| `src/bt_planner_node.cpp` | ROS 노드 (콜백 이식, 틱 루프, 발행) |

## 모드

- `mode:=shadow` (기본): `/bt/` 접두 토픽으로만 발행. simple BP 와 같은 주행에서 결정만 비교. 명령 없음.
- `mode:=active`: 기존 토픽으로 발행 → simple BP 를 대체 (둘을 동시에 active 로 띄우지 말 것).
- 모드와 무관하게 `/bt/behavior` 에 `행동|에스컬레이션|목표노드` 를 변경 시마다 방송한다.

## 행동 선택 (BehaviorSelector, 2026-12-22)

위에서부터 처음 맞는 가지 하나를 고른다.

| 순서 | 가지 | 조건 | 동작 (`/bt/behavior` 이름) |
|---|---|---|---|
| 1 | Crosswalk | 횡단보도 상태기가 동작 중(아래 절) | 정지선 정지 → 차 확인 → 횡단 (`crosswalk`) |
| 2 | EnvironmentUnsafe | 라이다가 1.0 s 넘게 끊김 / GPS 가 약하고 라이다 위치 추정도 나쁨 / 경로 앞 1~4 m 의 폭이 1.4 m 미만(인지된 사람은 빼고 잰다) | 라이다 끊김은 정지, 나머지는 0.5 m/s 이하 (`caution`) |
| 3 | PersonOncoming | 경로 위에서 사람이 마주 옴 | 0.5 m/s 이하, 간격 1.5 m 미만이면 정지, 그 사람이 멈춰 서면 3 s 뒤 최저 속도로 비켜 감 (`yield_person`) |
| 4 | OvertakePerson | 앞사람이 더 느리고 추월해도 안전함 | 판단만 기록하고 항상 FAILURE — 다음 가지로 간다 |
| 5 | PersonFollow | 앞에 사람이 있음 | 간격 2 m 를 두고 속도를 맞춤, 최저 0.3 m/s (`follow_person`) |
| 6 | FollowPath | 위 어느 것도 아님 | 전역 경로 단순 추종 (`sidewalk`) |

- 2·3·5 는 공통 노드 `SafetyLimit` 으로 환경·사람 제한을 **함께** 적용한다. 속도는 가장 낮은 상한을 따르고, 환경 가지가 먼저 뽑혀도
  사람 앞 정지는 빠지지 않는다. 횡단보도 가지에서도 차도에 들어서기 전(접근·출발 직후)까지는 건다.
- **차도 위의 사람**(선택 기능, 기본 꺼짐): 기본으로는 차도 위에서 사람 제한을 걸지 않고 마저 건넌다. `crosswalk.person_limit_on_road: true` 로 켜면
  차도 입력이 신선하고 확인된 접근 차량이 없을 때만 사람 앞 감속·정지를 건다. 접근 차량이 확인되거나 차도 상태를 모르면 바로 풀고 마저 건넌다.
  차일 수도 있는 물체만 있으면 정지는 유지한다(`crosswalk.person_stop_when_unsure`). 단, 그때 앞사람 뒤에서 느리게 따라가지는 않는다.
  켜져 있으면 차도 위에서 옆에서 들어오는 사람(`person.side_*`)도 본다 — 그 사람과 차가 같은 자리를 지나는 시간이 겹치면 감속하고,
  앞끝에서 2 m 안이면 정지한다.
- **출발 전 앞사람 여유**(선택 기능, 기본 꺼짐): `crosswalk.lead_room_m` 을 0 이상(시험값 2.0)으로 두면 같은 방향으로 걷는 앞사람을 따라잡지 않고
  차도를 벗어날 여유가 있는지 보고, 없으면 정지선에서 더 기다린다. 모의 시험은 두 기능을 함께 켜고 했다.
- **사람을 놓쳤을 때**: 추적기는 "못 봄"과 "없음"을 구분해 주지 않고, 두 사람이 엇갈리면 번호를 앞사람에게 옮겨 붙이기도 한다. 그래서
  마주 오던 사람이 지나가기 전에 사라지면 마지막 속도로 `lost_hold_s`(3.0) 동안 위치를 예상해 감속·정지하고, 간격 1.5 m 안에서 막 잡힌 사람은
  다가오는지 알 때까지 먼저 선다(최대 `unsure_stop_s` 2.0). 옆을 지나는 사람은 차량 중심 뒤로 `pass_clear_m`(1.0) 벗어난 뒤에 출발한다.
  번호가 천천히 옮겨 붙거나 가까이서야 처음 검출되면 막지 못한다. 장애물 회피는 지역 경로계획(SMPPI)이 맡는다.
- 사람·차량은 인지 모듈의 `/tracked_objects_3d`(`tracking_msgs/DetectedObjectArray`)에서 받는다. 횡단보도의 차 확인만 라이다 점군을 함께 본다. 나머지는 이 노드가 직접 판단한다.
- `/behavior/localization_hint` 는 GPS 가 약하면 `pcd_hold`, 아니면 `gps`.
- 판단 근거는 `/bt/situation`(std_msgs/String JSON)에 남는다. 기준값은 `config/bt_planner_params.yaml` 의 `perception.*`·`env.*`·`person.*`.
- 런치 인자 `map_file_path` 는 호환용으로 받기만 하고 쓰지 않는다.

## 횡단보도 (semantic crosswalk 폴리곤, 2026-11-27)

SCV_MapManager semantic layer(`/map_provider_node/semantic`, `map_interfaces/SemanticLayer`, transient_local)의
`class_name=="crosswalk"` 폴리곤이 있으면 `CrosswalkStop` 노드가 횡단보도 상태기를 돈다. 폴리곤이 없거나
`crosswalk.enable=false` 면 횡단보도 동작은 없다.

```
NONE ──(경로상 정지선까지 ≤ slow_dist_m 6)──▶ APPROACH  overlay crosswalk + speed ≤ approach_speed 0.5
APPROACH ──(정지선까지 ≤ stop_tolerance_m 0.3 또는 지나침)──▶ STOPPED  정지 유지(hold)
STOPPED ──(정지 ≥ min_stop_s 2 AND 출발 가능 clear_hold_s 1.5 연속)──▶ CROSSING  speed ≤ cross_speed 1.0
STOPPED ──(wait_timeout_s 30 초과)──▶ 계속 정지 + /blocked_assist_request 1회, 이후 assist_repeat_s 15 마다. CREEP 없음
CROSSING ──(폴리곤을 벗어나 exit_margin_m 1 지남)──▶ NONE  (같은 폴리곤 재트리거 금지, 새 path_id 에서 리셋)
```

- **출발 가능**: 인지 모듈 결과와 라이다 점군이 모두 신선하고 다가오는 차가 없으며, 라이다 수신과 위치 추정에 문제가 없을 때. 횡단보도 위 보행자는 출발 조건이
  아니다(`wait_pedestrians: true` 면 아래 점유·검출도 비어야 한다).
- **신호등**: `/tl/state_id` 를 인식했으면(`crosswalk.signal.enable`) 신호를 따른다. 초록이면 차 확인 없이 출발하며, 인지 모듈 결과가 끊겨
  있어도 같다. 빨강·노랑이면 기다린다. 라이다 끊김·위치 불신으로 인한 출발 보류는 초록이어도 적용된다.
- **차 확인**: `crosswalk.vehicle.source` = `union`(기본). 인지 모듈 결과(`/tracked_objects_3d`)와 이 노드가 라이다 점군(`/velodyne_points`)을 직접 묶어
  추적한 결과를 함께 보고, 어느 쪽이든 다가오는 차가 있으면 기다린다. 둘 중 하나라도 없거나 1.0 s 넘게 오래되면 정지선에서 출발하지 않고
  `wait_timeout_s` 뒤 도움을 요청한다. 건너는 중에 끊기면 남은 쪽만 보고 계속 건넌다(차도에 묶이지 않게).
  점군을 함께 보는 까닭: 추적기는 정면으로 다가오는 새 차를 확정하기 전까지 내보내지 않아, 결과만으로는 "못 봄"과 "없음"을 가릴 수 없다.
  `perception`(인지 모듈만)과 `cloud`(점군만)로 바꿀 수 있다.
- **잠깐 보인 차**: 인지 모듈이 차도에서 본 차가 서 있거나 멀어지는 것으로 확인되지 않은 채 사라지면 `sight_hold_s`(3.0) 동안 출발하지 않는다.
  멈춘 물체의 위치 떨림은 차로 치지 않는다(처음 본 곳에서 `trk_min_travel_m` 1.5 m 이상 옮겨 가야 움직이는 차).
- **건너는 중**: 차마다 충돌을 예상해, 아직 그 차로 앞이고 통과 시간이 겹치면 정지한다. 이미 차로 안이면, 차가 오기 전에
  `escape_margin_s`(0.3) 여유로 빠져나갈 수 있거나 지금 서면 차로를 `intrude_max_m`(0.5) 넘게 막을 때만 계속 가고, 아니면 선다. 예상에 쓰는 속도와 실제 상한이
  같도록 `crosswalk` 프로필의 속도 배율은 1.0 이다.
- **정지선**: 차량에서 `lookahead_m`(15) 안, 경로 polyline(직전 노드→목표→이후, UTM−datum)이 폴리곤에 처음 들어가는 점에서
  경로를 따라 `stop_offset_m`(1.0) 뒤. 차량이 이미 폴리곤 안이면 새로 세우지 않는다.
- **정지 방법**: `/pause_command`(`pause_sec` 0.6 s)를 `pause_refresh_s` 0.2 s 마다 재발행해 smppi 의 pause(0 명령)를
  이어 붙인다 — 자가 진단 정지(Hold)와 같은 경로라 제어기·실차 계약 변경 없음. BT 가 죽으면 0.6 s 안에 풀린다.
  `/emergency_stop` 은 안전 가드 전용이라 쓰지 않고, MPPIParams 속도 0 은 `Profiles::validate` 가 거부한다.
  STOPPED 동안 `Context::crosswalk_hold` 가 `shouldBeMoving()` 을 거짓으로 만들어 정체 에스컬레이션(WAIT/CREEP/ASSIST)이 돌지 않는다.
- **정지 시간**: `min_stop_s` 는 차량이 실제로 멈춘 시점(|v| < `stopped_speed_eps` 0.05 m/s)부터 센다. 속도는
  `/hunter_status.linear_velocity`(바퀴 실측) 우선, 없으면 위치 토픽 Odometry twist, 둘 다 `speed_timeout_s`(0.5 s) 넘게
  안 오면 정지 명령 시점부터(폴백, 로그 `[XW] vehicle speed source: none …`). JSON `stopped_s`=명령부터, `still_s`=물리 정지부터.
- **점유(`wait_pedestrians: true` 일 때 출발 조건, 아니면 기록)**: 폴리곤을 `occupancy_margin_m`(0.5) 키운 영역 안 장애물 수 ≥ `occupancy_min_points`(3) 이면 점유.
  `occupancy_source`: `pointcloud`(기본, 원시 라이다 `/velodyne_points` — 0.5 m 칸 주변 3x3 최저점을 국소 지면으로 잡고
  그 위 `cloud_min_height_m` 0.3 ~ `cloud_max_height_m` 2.2 m 점만 센다: 연석·지면 잡음 제외, 보행자 포함)
  | `costmap`(`/costmap` 셀 ≥ `occupancy_cost_min` 100 — 연석도 장애물로 세서 11-27 시뮬에서 출발 불가) | `none`. 입력이 `occupancy_timeout_s`(1 s) 보다 오래되면
  '미상' = 비어 있지 않음(출발 안 함, 30 s 뒤 assist). 차량 중심 `self_radius_m`(0.8) 안은 무시.
  격자 밖·미지 셀을 '비어 있음'으로 세지 않도록, costmap 이 watch 영역(폴리곤+margin)을 `occupancy_min_coverage`(0.9) 미만 덮거나
  pointcloud 에서 watch 최원점이 센서로부터 `cloud_max_range_m`(20) 밖이면 역시 미상. 사유는 JSON `occ_unknown`
  (예 `"coverage 0.62"`, `"range 23.4>20.0"`, `"stale 1.4s"`, 알면 null) 과 assist 문구 `occ=unknown: …` 에 남는다.
- **검출(보강)**: `/pcdet/detections`(jay_tracker MarkerArray) 의 TEXT Marker `"<ClassName> <track_id>"` 중
  `detection_classes`(Pedestrian, Cyclist, 대소문자 무시)를 TF 로 map 변환, 폴리곤 + `approach_margin_m`(2.0) 안이면
  '접근 중 보행자'. `detection_timeout_s`(0.5) 보다 오래된 메시지는 무시. `use_detections:=false` 로 끈다.
- **비전(주 판정, 11-28)**: `scripts/xw_vision_fusion.py` 가 YOLO 사람 박스(`ultralytics_ros2` → `/yolo/detections`,
  `perception_interface/DetectionArray`)에 원시 라이다 점을 투영해 박스 안 가장 가까운 점 덩어리로 거리를 잡고(점이 모자라면
  박스 아래 화소 광선 ∩ 지면 평면), 같은 TEXT Marker 형식으로 `/xw/vision/detections` 에 낸다(검출 메시지마다, 빈 배열 포함).
  BT 는 이 토픽이 `vision.timeout_s`(0.5) 안에 오면 카메라 시야 부채꼴(`vision.frame` camera_link 기준 `fov_deg` 80°,
  `min_range_m` 0.5 ~ `max_range_m` 15) **안의 라이다 점유는 세지 않고** 비전 검출에 맡긴다. 부채꼴 밖·비전 끊김이면 라이다 점유가
  그대로 백업한다(로그 `[XW] vision ok|stale`, JSON `vision`). 비전 검출은 pcdet 와 함께 `approach_margin_m` 판정에 들어간다.
  `vision.suppress_lidar_in_fov:=false` 면 보강만, `vision.enable:=false` 면 11-27 동작. 외부 파라미터는 TF(URDF 공칭값)다.
  융합 노드 파라미터 중 둘은 07-14 주간 bag 검증(`test/tools/vision_bag/`, 사람 박스 76/364개)에서 나왔다.
  `person_max_height_m`(2.1)·`size_gate_margin`(1.3): 박스 높이로 본 깊이 상한보다 먼 점을 버려, 가는 박스 틈으로 보이는 뒤 배경을
  사람으로 잡지 않게 한다. 상한만 쓰므로 가까운 쪽으로만 틀리고, 박스가 영상 위·아래에 닿으면 게이트를 끈다.
  카메라 장착 후보정(11-30): `extrinsic_pitch_deg`·`extrinsic_yaw_deg`(광학 x·y 축 회전, 음수 pitch = 점이 아래로,
  양수 yaw = 점이 오른쪽으로)와 `camera_flipped_180`(거꾸로 장착 + 영상 180° 회전: 컬러 센서 오프셋 반전, 주점 W-1-cx·H-1-cy,
  `camera_link_frame`)이 있다. 기본값은 모두 0·끔이다.
  값은 bag 마다 `test/tools/vision_bag/depth_calib.py` 로 구한다. RealSense 깊이 영상과 라이다를 정합하는 방식이라
  사람이나 조명이 없어도 된다. 결과는 각 bag 폴더의 `CALIB_NOTES.md` 에 있다.
  | bag | camera_link TF | pitch | yaw |
  |---|---|---|---|
  | 06-30 야간 | 회전 0 | -1.2° | +2.9° |
  | 07-14 주간 | 회전 0 | -0.8° | +1.6° |
  | 07-31 두 개 | pitch 21.5° 아래 | -0.4° | -0.5 / -0.3° |
  | 10-21~10-29 (mcap 4개) | 09-14 ICP, pitch 10.75° 아래 | -4.9 ~ -5.4° | +1.0 ~ +3.1° |
  | 11-06~12-02 (mcap 6개) | 09-14 ICP, pitch 10.75° 아래 | -9.9 ~ -11.1° | +2.8 ~ +4.0° |
  현재 차량용 값은 `config/xw_vision_fusion_scv.yaml`(pitch -10.6·yaw +3.4, 12-03, URDF 수정 전 임시)에 있다.
  점군은 검출 영상 stamp 에 가장 가까운 것을 쓴다(`cloud_buffer_s` 1.0, `cloud_max_age_s` 0.3 = 허용 |Δstamp|). bag 재생 시험은
  `test/tools/vision_bag/yolo_det_pub.py`(ultralytics_ros2 대용 YOLO 발행기) + `replay_check.py`(융합 출력 기록·요약).
  - 모든 bag 의 영상이 정립 장착 모양이다(깊이 무효 띠가 왼쪽, 지면이 아래). 그래서 flip 은 끈다.
  - 9월 이후 10개는 TF 가 같은데 실제 pitch 가 10-29 와 11-06 사이에 약 5.5° 바뀌었다(장착 변경 추정).
    현재 구성(11-06 이후)은 pitch 약 -10.6°, yaw 약 +3.4° 이다. 차량에서는 TF 자체를 고치는 편이 낫다.
  - 07-14 컬러 사람 박스 검증: 공칭 0.71 → 이 보정 0.92. 같은 값에 flip 을 켜면 0.70 으로 떨어진다.
  - 컬러 사람 박스 지표는 거리만 보므로 flip 을 가르지 못한다(가설마다 pitch 를 다시 맞추면 bag 마다 우열이 바뀐다).
  - 11월 이후 bag 은 mcap·압축 영상이다. `bag_extract.py --image …/color/image_raw/compressed
    --depth …/depth/image_rect_raw/compressedDepth` 로 읽고, `depth_calib.py --span 3 --center <pitch> <yaw>` 로 범위를 옮겨 구한다.
- **차량 자세**: TF `map`→`base_link`(위치 토픽이 odom 프레임 `/odom` 이어도 맞게). TF 가 없으면 위치 토픽이 map 프레임일 때만 그것.
- **출력**: `/bt/crosswalk_state`(std_msgs/String JSON, 모드 무관, 폴리곤이 있을 때 10 Hz + 전이 즉시)
  `{"state","poly_id","dist_to_stop","occ_points","occ_unknown","vision","peds":["Pedestrian 7",…],"stopped_s","still_s"}`. 전이마다 노드 로그 `[XW] A -> B poly=… : 사유`.
  pause·assist 는 shadow 면 `/bt/` 접두(기존 규칙).
- 파라미터는 전부 `config/bt_planner_params.yaml` 의 `crosswalk.*`.

## 빌드·시험

의존: `behaviortree_cpp`(v4) — `sudo apt install ros-humble-behaviortree-cpp`(4.10) 또는 SCV 슈퍼프로젝트의
`src/third_party/BehaviorTree.CPP` 서브모듈(4.10.0) 소스 빌드. `hunter_msgs` 는 SCV 슈퍼프로젝트(`src/vehicle/hunter_ros2`),
`tracking_msgs` 는 SCV_Perception. 하나라도 없으면 CMake 가 경고만 내고 이 패키지를 건너뛴다(`behavior_planner:=simple` 은 영향 없음).

```
colcon build --packages-up-to scv_bt_planner --cmake-args -DBTCPP_EXAMPLES=OFF -DBTCPP_BUILD_TOOLS=OFF
colcon test --packages-select scv_bt_planner && colcon test-result --verbose
```

gtest 는 ROS 없이 돈다: `test_path_manager`(합류 규칙 동등성) · `test_blocked_wait_monitor` · `test_profiles` ·
`test_situation`(환경·사람 판단) ·
`test_crosswalk_monitor`(횡단보도 기하·상태 전이, 시나리오 X0~X3 단위 흉내) · `test_behavior_tree`(실제 `scv_behavior.xml` 을 로드해 결정 순서·포트 값·에스컬레이션을 틱 단위로
확인, 마지막 케이스가 틱 비용 `[BENCH] tick avg … us, heap allocs/tick …` 를 찍는다 — 2026-10-17 x86 Release 기준 약 2 µs·0 회).
`bt_nodes.cpp` 는 `scv_bt_planner_bt` 라이브러리로 분리돼 노드와 이 시험이 같은 코드를 링크한다.

### 틱 비용
- XML 리터럴 포트는 첫 틱에 한 번만 파싱한다(`readPortOnce`). 틱마다 바뀌는 값은 포트가 아니라 `Context` 로 넘길 것.
- 노드 로그 `[TICK] n ticks / s: avg, max, >period` (`tick_stats_sec`, 기본 60 s, 0 = 끔). 한 틱이 주기(1/`tick_hz`)를 넘기면 즉시 경고.

## 자가 진단 (SelfDiagnosis, 2026-12-21)

주변 환경이 아니라 **차량 하드웨어 자체**를 본다. 입력은 차체 드라이버의 `/hunter_status`(`hunter_msgs/HunterStatus`) 하나.

| 판정 | 기본값 | 파라미터 |
|---|---|---|
| `error_code` 비트 | 배터리 고장·모터 통신 1~4·조향 엔코더·모터 드라이버·상위 통신 (0x03F9). 배터리 경고(0x0002)·RC 신호 없음(0x0004) 제외 | `self_diag.fault_mask` |
| `actuator_states[].driver_state` 비트 | 과열·과부하·센서 고장·드라이버 고장 (0x3E). 입력 전압 낮음(0x01) 제외 | `self_diag.driver_fault_mask` |
| 배터리 전압 하한 | 검사 안 함(0) — 차량 실측 후 정할 것 | `self_diag.min_battery_v` |
| 수신 끊김 | 받다가 1.0 s 넘게 안 옴 | `self_diag.timeout_s` |
| 한 번도 못 받음 | 정상 취급(시뮬레이터·bag) | `self_diag.require_status` |

이상이면 `Hold` 가 `/pause_command`(0.6 s)를 0.2 s 마다 다시 내 정지를 유지한다(`/bt/behavior` = `HOLD:self_diagnosis:<사유>`,
로그 `[HOLD]`). `/emergency_stop` 래치가 아니라서 원인이 사라지면 바로 주행으로 돌아가고, 정지 중에는 정체 에스컬레이션이 돌지 않는다.
정지 중에는 새 주행 설정을 보내지 않고 마지막 설정(속도 상한 포함)을 유지한다.

**횡단 중(CROSSING)**: 고장이 보고되면(오류 비트·모터 드라이버·배터리) 차도 위라도 바로 멈춘다. 상태 수신만 끊겼고 마지막 상태가
정상이었으면 횡단을 마친 뒤(폴리곤을 `exit_margin_m` 지나면) 멈춘다 — 로그 `[HOLD] … 횡단 중이라 미룸`. 미루는 동안에도 차량 감시와
양보 정지는 그대로 돈다(속도는 위치 토픽 twist 로 대신한다). 2026-12-22 결정.

비트 정의는 ugv_sdk `agilex_message.h`. 12-17 차량 bag 9개(각 앞 30 s 표본)에서 `error_code` 0, `driver_state` 0x40(enabled),
50 Hz(최대 간격 0.28 s), 26.5~27.9 V 로 기본값에 걸리지 않았다. 시동 직후·자율 모드 전환 때는 확인하지 않았다. 끄려면 `self_diag.enable:=false`.

## 미이식 / 보류

- probe(탐침 전진)의 far_wall 코스트맵 분류 — `probe.enabled` 를 켜도 경고만.
- 후진 — node_type 2/4 를 읽지 않으므로 후진 구간은 없다. 필요하면 별도 조건으로 다시 정의한다.
- 앞사람 추월 동작 — 지금은 판단만 기록한다.
- 횡단보도 밖의 신호등 정지 — 신호는 횡단보도 정지선에서만 본다(`crosswalk.signal.*`).

## 판단 로깅

- `/bt/behavior`(모드 무관): 행동·에스컬레이션·목표 노드가 바뀔 때마다 한 줄. `/bt/situation`: 환경·사람 판단 근거(JSON). `/behavior_status`, `/blocked_assist_request`,
  `/pause_command`, `/mppi_update_params`, `/multiple_waypoints` 와 함께 bag 으로 남기면 결정과 제어기 입력이 전부 남는다.
- 노드 로그: 합류 선택, `advanced to`, `[BEHAVIOR]`, `[BLOCKED]`, `[HOLD]`, `[MODE]`, pause 사유.
- **틱 단위 전이 기록** `bt_log_file`(BT.CPP FileLogger2, `.btlog`): `''` 끔(기본) | `auto` → `~/.ros/btlog/bt_<시각>.btlog` | 경로.
  field_drive 에서는 `behavior_planner:=bt bt_log_file:=auto`. 전이당 9바이트, 결정 트리는 틱마다 전 노드가 리셋되므로 20 Hz 에서 약 4 MB/10 min(Pod 실측 322 s 1.3 MB).
  변환·요약: `test/tools/btlog_to_csv.py run.btlog --summary --ticks` (CSV: t_rel_s, 노드, 유형, 상태, 포트 속성;
  `--ticks` 는 틱마다 SUCCESS 였던 노드 경로). Groot2 앱에서도 그대로 재생된다.

## 실시간 BT 뷰어 (`test/tools/bt_viewer.py`)
`groot2_port` 파라미터를 켜면(`-p groot2_port:=1667`) BT.CPP Groot2Publisher(ZMQ 1667/1668)가 열린다.
`bt_viewer.py --port 1667` 은 Groot2 앱 없이 같은 프로토콜로 트리를 받아 **마지막 완료 틱에서 실제로 거친 노드**를
SUCCESS/FAILURE 색으로 그린다(전이 기록 TOGGLE_RECORDING/GET_TRANSITIONS 사용 — 결정 트리는 틱마다 resetStatus 되므로
STATUS 폴링으로는 이번 틱 경로를 구분할 수 없다). 하단 패널은 최신 bt.log 꼬리(제어 모드·목표 노드·행동·차단 상태)를
읽어 ROS 참여자를 만들지 않는다. 의존성: PyQt5, pyzmq.
`--design <챔버 설계 JSON>` 을 주면 두 번째 창(경로 지도)을 띄운다: 월드의 보도 띠·장애물, 경로 그래프 노드·링크,
지나온 노드·현재 목표 노드, 차량 위치·자세·궤적, 속도·경로 이탈·잔여 거리. 차량 위치는 Gazebo 자체 전송
(`gz topic -e /gazebo/<world>/pose/info -u`)에서 읽어 ROS/DDS 를 거치지 않는다.
