// 횡단보도(crosswalk) 상태기 — ROS 무의존 (단위시험 대상).
//
// 설계 계약: 공통 설계 계약 v1 (2026-11-27) 3·4절.
//
//   NONE ──(경로상 정지선까지 ≤ slow_dist_m)──▶ APPROACH : 감속(speed ≤ approach_speed)
//   APPROACH ──(정지선까지 ≤ stop_tolerance_m 또는 지나침)──▶ STOPPED : 정지 유지(hold)
//   STOPPED ──(물리 정지(|v| < stopped_speed_eps) 후 ≥ min_stop_s AND '출발 가능' clear_hold_s 연속)──▶ CROSSING
//       출발 가능(12-08 개정, 인도 → 횡단보도 → 인도 전제): 차도 양방향에서 접근하는 차량이 없음(watch_vehicles).
//       횡단보도 위 보행자는 출발 조건이 아니다(함께 건넌다 — 회피는 지역 경로계획 몫). wait_pedestrians=true 면
//       종전 규칙(폴리곤 점유·보행자 검출이 비어야 출발)을 함께 건다.
//       신호등(12-08): 신호를 인식했으면(Input.signal) 신호를 따른다 — 빨강·노랑 = 출발하지 않음, 초록 = 출발 가능
//       (접근 차량·보행자 조건을 보지 않는다. 건너는 중 충돌 예상 정지는 그대로). 인식하지 못했으면 위 규칙 그대로.
//       건너는 중 빨강으로 바뀌어도 멈추지 않고 끝까지 건넌다.
//   STOPPED ──(wait_timeout_s 초과)──▶ 계속 정지 + assist 1회(이후 assist_repeat_s 마다). CREEP 없음
//   CROSSING : speed ≤ cross_speed. 접근 차량마다 충돌 예상을 따진다(12-08 세분화, cross_yield_predict):
//       - 차량이 아직 그 차의 차로 앞에 있고(멈출 수 있음), 차량이 차로를 지나는 시간과 차가 경로를 지나는 시간이 겹침 → 정지(yield)
//       - 차량이 이미 그 차의 차로 안(또는 멈춰도 들어감) → 계속 주행(차로를 빨리 비운다)
//       - 시간이 겹치지 않음·차로를 이미 지남 → 계속 주행
//     정지 해제는 정지 대상이 car_resume_hold_s 동안 없을 때. cross_yield_predict=false 면 접근 차량이 있으면 무조건 정지(종전).
//   CROSSING ──(폴리곤을 벗어나 exit_margin_m 지남)──▶ NONE (같은 폴리곤 재트리거 금지, resetPath() 에서 리셋)
//
// 좌표는 전부 map(datum-local) 프레임 미터. 시간은 update(now, ...) 로 주입한다.
// 점유 수(occ_points)는 호스트가 watchPolygon() 의 확장 영역(occupancy_margin_m)으로 세어 넣는다 —
// 코스트맵·점군 어느 쪽이든 inOccupancyArea() 로 판정하면 된다. 검출은 클래스 필터를 거친 map 좌표 목록.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace scv_bt_planner {

namespace xw {

struct Pt {
  double x = 0.0, y = 0.0;
};
using Ring = std::vector<Pt>;   // 닫히지 않은 꼭짓점 목록(마지막→첫 변 암묵)

bool pointInRing(const Pt& p, const Ring& r);                  // 짝홀 규칙, 경계는 어느 쪽이든
double distToRingBoundary(const Pt& p, const Ring& r);          // 변까지 최단 거리 (안/밖 무관)
// 폴리곤을 margin 만큼 키운 영역(Minkowski 합) 안인가: 안이거나 경계까지 ≤ margin.
bool inExpanded(const Pt& p, const Ring& r, double margin);

struct Box {
  double x0, y0, x1, y1;
  bool contains(const Pt& p) const { return p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1; }
};
Box bbox(const Ring& r, double margin = 0.0);

// polyline 위로 점을 투영한 호 길이 s (가장 가까운 점). 빈/한 점 polyline 은 nullopt.
std::optional<double> projectS(const Pt& p, const std::vector<Pt>& line);

// polyline 과 폴리곤의 진입/진출: s 오름차순. 시작점이 폴리곤 안이면 entry=0 이 첫 원소.
struct Crossing {
  double s;      // polyline 호 길이
  bool entry;    // true = 밖→안, false = 안→밖
  Pt p;          // 교차점
  Pt dir;        // 그 지점 polyline 단위 방향
};
std::vector<Crossing> crossings(const std::vector<Pt>& line, const Ring& r);

// OpenPCDet ros2_tracker.py·fake_pcdet·xw_vision_fusion TEXT Marker "<ClassName> <track_id>" 파싱. 형식이 아니면 false.
bool parseDetectionText(const std::string& text, std::string* cls, std::string* id);
bool classMatches(const std::string& cls, const std::vector<std::string>& classes);   // 대소문자 무시
// 파싱된 클래스 문자열이 다른 생산자 형식인가(12-09): 숫자 토큰이 섞임("<cls> <id> <static|track> <score>" 를 마지막
// 공백으로 자르면 "Pedestrian 12 track"), ':' 또는 줄바꿈이 있음(ros2_pvrcnn "<Cls>: <score>", ab3dmot "ID:<n> ...").
bool looksLikeForeignText(const std::string& cls);
// id 가 알려진 생산자 형식인가: 첫 줄이 (g|v|gv)?-?[0-9]+ (ros2_tracker·fake_pcdet 정수, xw_vision_fusion v3/g12/gv3)
bool looksLikeDetectionId(const std::string& id);
// TEXT 하나: "<ClassName> <id>" 형식이면 true(cls·id 채움), 다른 형식이면 false.
bool classifyDetectionText(const std::string& text, std::string* cls, std::string* id);
// 배치: 형식 불일치가 있고 쓸 검출이 0 이면 이 메시지를 버린다(신선한 '빈 검출'로 세지 않음).
inline bool detectionBatchUsable(size_t n_foreign, size_t n_usable) { return !(n_foreign > 0 && n_usable == 0); }

// ---- 트래커 물체 입력(GEN-1826 이음새, 12-09) — 호스트가 프레임 변환을 마친 값 ----
// 클래스: 트래커 라벨 문자열 → 정수(0 = 미상). 결정은 클래스가 아니라 도로 방향 속도로 한다(라벨 전환에 강하게).
enum ObjClass : int { OBJ_UNKNOWN = 0, OBJ_VEHICLE = 1, OBJ_PEDESTRIAN = 2, OBJ_CYCLIST = 3 };
int classOf(const std::string& label);   // Car/Vehicle → VEHICLE, Pedestrian/Person → PEDESTRIAN, Cyclist/Bicycle → CYCLIST
struct TrackedObj {
  unsigned id = 0;        // 트래커 id (0 도 유효한 id)
  int cls = OBJ_UNKNOWN;
  Pt c;                   // 중심 (map) — 차도 좌표용. 호스트가 이 프레임을 받을 때의 최신 map←고정 프레임으로 변환
  Pt cf;                  // 중심 (고정 프레임, 보통 odom) — 속도 이력용. map→odom 은 0.5 s 에 최대 8 m 튄다(12-02 실측)
  double l = 0.0, w = 0.0;   // 길이·폭 [m] (트래커 템플릿일 수 있음). 0 = 미상 → 가정 크기
  // 측정 프레임(v1 measured && time_since_measured_s == 0, 제안서 C7). 거짓 = 생산자 코스팅 —
  // 이력·위험 횟수·수명 어디에도 안 쓴다(jay 코스팅 위치는 이중 적분으로 앞서 있다, D1). 세기만 한다(trk_coast).
  bool measured = true;
};
struct ObjFrame {
  double t = -1.0;        // 근거 시각(스캔 stamp) [s]
  uint64_t session = 0;   // 생산자 세션(v1 session_id). 바뀌면 이력 초기화 — 재기동한 트래커는 id 를 다시 쓴다(C4)
  double fix_yaw = 0.0;   // map←고정 프레임 yaw [rad] — 고정 프레임 속도를 map 의 도로 방향으로 돌릴 때
  std::vector<TrackedObj> objs;
};

struct Pt3 {
  double x = 0.0, y = 0.0, z = 0.0;
};
// 국소 지면 위 높이 구간 필터 (map 프레임 점, z 위쪽). 바닥면을 cell 크기 칸으로 나눠 칸마다 최저 z 를 구하고,
// 각 점의 지면 = 자기 칸 주변 3x3 칸 최저 z. 지면 위 [min_h, max_h] 인 점의 (x, y) 만 돌려준다.
// 연석(~0.2 m)·지면 잡음은 빠지고 보행자(키 ~1 m 이상)는 남는다. 칸 단위라 완만한 경사는 흡수된다.
// cell <= 0 또는 min_h <= 0 이면 필터 없이 전부 돌려준다(종전 동작). 지면 제거된 점군이면 물체 자신의 최저점이 지면이 된다.
std::vector<Pt> aboveLocalGround(const std::vector<Pt3>& pts, double cell, double min_h, double max_h);

// 카메라 시야 부채꼴 안인가 — p 는 센서 프레임(x 전방, y 좌측) 2D 점. rmin <= |p| <= rmax 이고 |atan2(y, x)| <= half_fov.
// 비전이 주 판정일 때 이 안의 라이다 점유는 비전에 맡기고(세지 않음) 밖만 라이다로 센다(11-28 결정).
bool inFov(const Pt& p, double half_fov_rad, double rmin, double rmax);

}  // namespace xw

class CrosswalkMonitor {
public:
  enum class State { NONE, APPROACH, STOPPED, CROSSING };

  struct Params {
    bool enable = true;
    double lookahead_m = 15.0;
    double stop_offset_m = 1.0;
    double slow_dist_m = 6.0;
    double stop_tolerance_m = 0.3;
    double approach_speed = 0.5;
    double cross_speed = 0.5;
    double min_stop_s = 2.0;              // 차량이 물리적으로 멈춘 시점부터 센다(속도 미상이면 정지 명령 시점부터)
    double stopped_speed_eps = 0.05;      // [m/s] |v| 가 이 값 미만이면 멈춘 것으로 본다
    double clear_hold_s = 1.5;
    double wait_timeout_s = 30.0;
    double assist_repeat_s = 15.0;
    double occupancy_margin_m = 0.5;
    int occupancy_min_points = 3;
    double approach_margin_m = 2.0;
    double exit_margin_m = 1.0;
    bool use_detections = true;
    double self_radius_m = 0.8;   // 차량 자신(base_link 기준 원) 안의 점·셀은 점유로 세지 않는다
    // --- 출발 조건(12-08 개정) ---
    bool wait_pedestrians = false;        // true = 폴리곤 점유·보행자 검출이 비어야 출발(종전 규칙)
    bool person_stop_when_unsure = true;  // 차도 위: 확인되지 않은 물체(car_unsure)만 있으면 사람 앞 정지를 유지. false = 그때도 푼다
    double lead_room_m = -1.0;            // 출발 전: 같은 방향으로 걷는 앞사람과 차도 끝에서도 이만큼 떨어질 수 있을 때만 출발(시험값 2.0). < 0 = 끔(기본)
    bool person_limit_on_road = false;    // true = 차도 위에서도 접근 차량이 없으면 사람 앞 감속·정지를 건다. false = 차도 위에서는 걸지 않음(기본)
    bool watch_vehicles = true;           // 차도(폴리곤을 도로 방향으로 늘린 띠)에서 접근하는 물체를 본다
    double car_watch_range_m = 25.0;      // 폴리곤 옆 가장자리에서 도로 방향으로 보는 거리
    double car_edge_margin_m = 0.3;       // 차도 띠를 진입·진출 가장자리에서 이만큼 줄인다(인도 쪽 물체 제외)
    double car_min_speed = 1.5;           // [m/s] 도로 방향 속도가 이 이상이면 차량으로 본다(보행자 제외)
    double car_cluster_cell_m = 0.5;      // 군집 격자
    int car_cluster_min_points = 3;
    double car_track_gate_m = 2.5;        // 연결 허용 거리(예측 위치 기준)
    double car_vel_window_s = 0.5;        // 속도 = 이 구간의 변위 / 시간
    double car_vel_min_window_s = 0.25;   // 이보다 짧으면 속도 미정
    double car_track_timeout_s = 0.5;
    // 확정된 차(위험 확정) 추적은 이 시간까지 안 보여도 유지하고, 그동안 위치를 속도로 민다(12-10: 짧은 가림이 반복되면
    // 확정이 풀려 다가오는 차 앞에서 출발하던 것 — 트래커 경로 trk_track_timeout_s 와 같은 1.0 s). 미확정은 위 값.
    double car_confirmed_timeout_s = 1.0;
    int car_confirm_hits = 2;             // 연속 이 횟수 이상 위험 판정이어야 차량으로 확정
    double car_band_margin_m = 1.0;       // 폴리곤 옆 가장자리 + 이 거리 = 횡단 띠(움직이는 물체가 걸쳐 있으면 위험)
    double car_fresh_s = 0.7;             // 진행 방향 맨 앞 칸이 채워진 지 이 시간 안이어야 움직이는 물체(빈 곳으로 들어감)
    double car_cell_gap_s = 0.5;          // 칸이 이만큼 안 보이면 '비었다'로 되돌린다
    double car_resume_hold_s = 1.5;       // CROSSING 양보 정지 해제: 정지 대상 차량 없음이 이만큼 연속
    // --- 신호등(12-08) ---
    bool use_signal = true;               // 인식된 신호가 있으면 따른다
    double signal_wait_timeout_s = 120.0; // 빨강 대기 중에는 wait_timeout_s 대신 이 시간 뒤에 assist
    // --- 건너는 중 충돌 예상(12-08 세분화) ---
    bool cross_yield_predict = true;      // false = 접근 차량이 있으면 무조건 정지(종전)
    double car_conflict_margin_m = 0.5;   // 차로·경로 띠에 더하는 공간 여유
    double car_time_margin_s = 1.0;       // 두 통과 시간 구간 사이에 두는 시간 여유
    double car_commit_margin_m = 0.2;     // 멈췄을 때 차체 앞끝이 차로에서 이만큼도 못 떨어지면 '이미 차로 안'으로 본다
    // '이미 차로 안'이어도 차가 오기 전에 다 지나가지 못하고(car_escape_margin_s 여유), 지금 서면 차로를 car_intrude_max_m 까지만
    // 침범할 때는 선다. 추적 지연으로 늦게 알아챈 차 앞으로 계속 가던 것(12-23 실제 추적기 시험).
    double car_escape_margin_s = 0.3;
    double car_intrude_max_m = 0.5;       // 0 이하 = 이 규칙 끔(종전)
    double car_assumed_width_m = 2.0;     // 보이는 폭이 이보다 좁으면(옆면만 보임) 이 폭으로 본다
    double car_assumed_length_m = 4.5;    // 보이는 길이가 이보다 짧으면 진행 반대쪽으로 이 길이까지 늘린다
    double ego_react_s = 0.5;             // 정지 거리 = v·react + v²/(2·decel)
    double ego_decel = 1.0;               // [m/s²]
    // --- 트래커 물체 입력(GEN-1826 이음새, 12-09). 판정 규칙(속도·꾸준함·위험·확정)은 점군 경로와 같은 파라미터를 쓴다 ---
    // "perception" = 인지 모듈 물체만 판정. 결과가 없거나 오래되면 미상 → 정지선에서 출발하지 않는다.
    std::string road_source = "cloud";    // "cloud" = 점군 군집만 판정(트래커 차량은 cars_shadow 에 기록만)
                                          // "union" = 점군 ∪ 트래커(노드 기본값, 12-24). 어느 쪽이든 차를 보면 기다리고, 둘 다 신선해야 출발한다
    double trk_track_timeout_s = 1.0;     // 트래커 id 가 이 시간 안 보이면 이력 삭제(같은 id 간격 p99 0.4~0.5 s 실측)
    // 순간이동(id 재사용·연관 오류) 판정: 예측 위치(직전 + 도로 방향 속도·dt) 대비 잔차 > trk_gate_m 이면 이력을 비운다.
    // 속도가 아직 없으면(첫 샘플들) 허용 이동 = max(trk_gate_m, trk_max_speed·dt).
    double trk_gate_m = 2.5;
    double trk_max_speed = 20.0;          // [m/s]
    // 인지가 차를 드문드문 볼 때: 차도에서 본 차가 서 있거나 멀어지는 것으로 확인되지 않은 채 사라지면 이 시간 동안 출발하지 않는다.
    double car_sight_hold_s = 3.0;        // 0 = 끔
    // 처음 본 곳에서 이만큼 옮겨 가야 움직이는 차로 친다(멈춘 물체의 추적 위치 떨림이 속도로 보이는 것 방지).
    double trk_min_travel_m = 1.5;
  };
  // 차도 좌표계: o = 경로의 폴리곤 진입점, dir = 그 지점 경로 방향. u = 경로 방향(차도 폭), v = 왼쪽 + (도로 방향).
  struct RoadFrame {
    xw::Pt o, dir;
    double u0 = 0.0, u1 = 0.0;   // 폴리곤의 u 범위(차도 폭)
    double v0 = 0.0, v1 = 0.0;   // 폴리곤의 v 범위(횡단보도 폭)
    double u(const xw::Pt& p) const { return (p.x - o.x) * dir.x + (p.y - o.y) * dir.y; }
    double v(const xw::Pt& p) const { return -(p.x - o.x) * dir.y + (p.y - o.y) * dir.x; }
  };
  struct Car {
    int id = 0;
    double v = 0.0;       // 경로에서 가까운 쪽 끝의 도로 방향 위치 [m] (왼쪽 +)
    double speed = 0.0;   // 도로 방향 속도 [m/s] (왼쪽으로 +)
    double u0 = 0.0, u1 = 0.0;   // 그 차의 차로(경로 방향 범위, 차도 좌표 u) [m]
    double vmin = 0.0, vmax = 0.0;
    // CROSSING 에서만: 차가 경로 띠를 지나는 시간 구간 [t_in, t_out] [s] 과 판정
    double t_in = 0.0, t_out = 0.0;
    std::string act;      // "stop" 정지 대상 | "go" 이미 차로 안 → 주행 | "clear" 충돌 예상 없음 | "" 미판정
    std::string src = "cloud";   // "cloud" 점군 군집 | "trk" 트래커
  };

  struct Polygon {
    std::string id;
    xw::Ring ring;
  };
  struct Detection {
    std::string id;   // "Pedestrian 12" (TEXT Marker 원문)
    xw::Pt p;         // map
  };
  struct Input {
    std::optional<xw::Pt> pose;           // 차량 map 좌표 (미상이면 STOPPED 는 정지 유지)
    struct Lead { double gap = 0.0, speed = 0.0; };   // 앞끝에서의 거리 [m], 경로 방향 속도 [m/s]
    std::optional<Lead> lead;             // 같은 방향으로 걷는 앞사람(서 있는 사람은 넣지 않는다)
    std::vector<xw::Pt> path;             // 경로 polyline(map): 직전 통과 노드, 현재 목표, 이후 노드 ...
    int occ_points = -1;                  // watchPolygon 확장 영역 안 점·셀 수. -1 = 미상(오래됨·소스 없음) → '비어 있지 않음'
    std::optional<double> speed;          // 차량 속도 [m/s] (신선한 것만). nullopt = 미상 → min_stop 은 명령 시점부터
    std::string occ_unknown;              // occ_points == -1 의 사유(예 "coverage 0.62", "range 23.4>20.0", "stale 1.4s")
    std::vector<Detection> detections;    // 신선한(detection_timeout 안) 클래스 필터 통과 검출(라이다 pcdet + 비전)
    std::string vision;                   // 비전 상태(기록용): "off" | "ok" | "stale"
    // 차도 점(map, 국소 지면 위 높이 필터 통과, roadWatch() 띠 근처). road_t = 그 점군의 시각 [s], < 0 = 미상.
    std::vector<xw::Pt> road_pts;
    double road_t = -1.0;
    std::string road_unknown;
    int signal = 0;                       // 신호등(신선한 것만): 0 = 인식 못함, 1 = 빨강, 2 = 노랑, 3 = 초록
    // 트래커 물체(GEN-1826). obj_frames = 지난 틱 이후 새로 받은 프레임(시각 오름차순).
    // obj_state: "off" = 입력 없음(기본) | "" = 신선 | 그 밖 = 미상 사유("never", "stale 1.2s", "publishers 2" ...) → 이력을 비운다
    std::vector<xw::ObjFrame> obj_frames;
    std::string obj_state = "off";
    std::string depart_block;             // 비어 있지 않으면 정지선에서 출발하지 않는 사유(주행 환경 불안전)
  };
  struct Output {
    State state = State::NONE;
    bool hold = false;                    // 정지 명령 유지
    bool road_open = false;               // 차도 입력이 신선하고 확인된 접근 차량이 없음(미확인 물체는 있을 수 있음) — 사람 앞 정지 조건
    bool lead_blocks = false;             // 앞사람 때문에 차도를 제때 못 벗어날 것 같아 출발을 미루는 중
    bool road_quiet = false;              // 차도 상태를 알고(입력 신선) 접근 차량이 없음 — 차도 위에서 사람 앞에 서도 되는 조건
    bool before_road = false;           // 접근 중이거나, 출발했지만 아직 차도에 들어서지 않음 — 이때는 환경·사람 정지를 그대로 건다
    std::optional<double> speed_cap;      // APPROACH/CROSSING 최고 속도
    bool assist = false;                  // 이번 틱 assist 요청 발행
    std::string assist_msg;
    std::vector<std::string> log;         // 상태 전이 사유(이번 틱)
    std::string poly_id;
    std::optional<double> dist_to_stop;   // 경로상 정지선까지 [m] (지나치면 음수)
    int occ_points = -1;
    std::string occ_unknown;              // 미상 사유(알면 빈 값)
    std::string vision;
    std::vector<std::string> peds;
    double stopped_s = 0.0;               // 정지 명령(STOPPED 진입)부터 [s]
    double still_s = 0.0;                 // 물리 정지(또는 폴백 시 명령)부터 [s] — min_stop_s 판정 기준
    std::vector<Car> cars;                // 접근 중(또는 횡단 띠를 지나는) 차량
    int road_tracks = 0;                  // 차도에서 추적 중인 물체 수
    std::string road;                     // "off" | "ok" | "unknown: <사유>"
    bool yield = false;                   // CROSSING 중 접근 차량 때문에 정지
    double yield_s = 0.0;
    std::string signal = "none";          // "none" | "red" | "yellow" | "green"
    std::string road_src = "cloud";       // 판정에 쓴 차량 소스: "perception" | "cloud" | "union"
    std::string trk = "off";              // 트래커 입력: "off" | "ok" | "unknown: <사유>"
    int trk_tracks = 0;                   // 차도 띠 안에서 추적 중인 트래커 id 수
    bool car_unsure = false;              // 최근 car_sight_hold_s 안에 확인되지 않은 차를 봤다 → 출발 안 함
    int trk_coast = 0;                    // 이번 틱 프레임의 비측정(코스팅) 물체 수 — 띠 판정 전, 판정에 안 씀
    std::vector<Car> cars_shadow;         // road_source=cloud 일 때 트래커가 확정한 차량(판정에 안 씀, 기록용)
  };

  CrosswalkMonitor() = default;
  explicit CrosswalkMonitor(const Params& p) : p_(p) {}

  void setParams(const Params& p) { p_ = p; }
  const Params& params() const { return p_; }

  // semantic layer 의 crosswalk 폴리곤 교체. 추적 중이던 폴리곤이 사라지면 NONE 으로.
  void setPolygons(std::vector<Polygon> polys);
  const std::vector<Polygon>& polygons() const { return polys_; }
  // 폴리곤 기반 로직이 맡는가(enable 이고 폴리곤이 있음). false 면 횡단보도 가지는 동작하지 않는다.
  bool active() const { return p_.enable && !polys_.empty(); }

  // 경로 갱신: 상태·재트리거 금지 목록을 지운다.
  void resetPath();

  const Output& update(double now, const Input& in);
  const Output& output() const { return out_; }
  State state() const { return state_; }

  // 호스트 점유 계수용: 지금 지켜보는 폴리곤(APPROACH/STOPPED/CROSSING 대상). 없으면 nullptr.
  const Polygon* watchPolygon() const;
  bool inOccupancyArea(const xw::Pt& p) const;   // watchPolygon + occupancy_margin_m
  bool inApproachArea(const xw::Pt& p) const;    // watchPolygon + approach_margin_m
  // 점 목록 계수(자기 차량 원 제외). watchPolygon 없으면 0.
  int countOccupancy(const std::vector<xw::Pt>& pts, const std::optional<xw::Pt>& self) const;
  // 점유 소스 커버리지: watch 확장 영역을 step 간격 표본점으로 덮고, covered(p) 가 참인 비율. watch 없으면 1.
  // (격자 밖·미지 셀을 '비어 있음'으로 세지 않기 위해 — 비율이 낮으면 호스트가 occ_points=-1 로 넘긴다)
  double watchCoverage(const std::function<bool(const xw::Pt&)>& covered, double step = 0.2) const;
  // from(센서 위치)에서 watch 확장 영역 최원점까지 거리(꼭짓점 + margin, 보수적). watch 없으면 0.
  double watchMaxRange(const xw::Pt& from) const;
  // 차도 감시 띠(APPROACH 부터). 호스트는 inRoadWatch(p, 여유) 인 점만 모아 Input.road_pts 로 넘긴다.
  std::optional<RoadFrame> roadWatch() const;
  bool inRoadWatch(const xw::Pt& p, double slack = 0.0) const;
  // 축별 여유: slack_u = 차도 폭(경로 방향) 경계, slack_v = 도로 방향 경계
  bool inRoadWatch(const xw::Pt& p, double slack_u, double slack_v) const;

  static const char* stateName(State s);
  // /bt/crosswalk_state JSON (계약 4절 필드)
  std::string toJson() const;

private:
  struct Candidate {
    int idx;
    double s_entry, s_vehicle;
    std::optional<xw::Crossing> exit;
    xw::Crossing entry{};
  };
  struct Track {
    int id = 0;
    double u = 0.0, v = 0.0;            // 중심
    double vmin = 0.0, vmax = 0.0;
    double umin = 0.0, umax = 0.0;
    int mode = 0;                       // +1 = 전부 왼쪽, -1 = 전부 오른쪽, 0 = 경로에 걸침
    struct Sample { double t, vmin, vmax; };
    std::deque<Sample> hist;
    double vel = 0.0;
    bool vel_ok = false;
    double last_t = 0.0;
    int hazard_hits = 0;
  };
  // 트래커 id 별 이력(고정 프레임 위치). 도로 방향 속도 = 고정 프레임 위치를 도로 방향(v)으로 투영한 값의 최소제곱 기울기.
  struct TrkTrack {
    unsigned id = 0;
    int cls = 0;
    double x0 = 0.0, y0 = 0.0, t0 = 0.0; bool born = false, travelled = false;   // 처음 본 자리(고정 프레임)
    struct Sample { double t, xf, yf; };
    std::deque<Sample> hist;
    double u = 0.0, v = 0.0, l = 0.0, w = 0.0;   // 최근 중심의 차도 좌표·크기
    int mode = 0;
    double vel = 0.0;
    bool vel_ok = false;
    double last_t = 0.0;
    int hazard_hits = 0;
  };
  void setRoad(const Candidate& c);
  void clearRoad();
  void updateRoad(const Input& in);
  void updateTrk(const Input& in);    // 트래커 물체 → trk_cars_ (점군 경로와 같은 판정 규칙)
  std::string carsText() const;
  bool leadBlocks(const Input& in) const; // 지금 출발하면 차도 끝 전에 앞사람을 따라잡는가
  bool isWalker(const Car& c) const;      // 차량으로 잡힌 느린 물체가 사실은 추적 중인 보행자인가
  bool assessCars(const Input& in);   // CROSSING: 차마다 act 를 채우고 정지 대상이 있으면 true
  std::optional<Candidate> findCandidate(const Input& in, int only_idx) const;
  void enter(State s, double now, const std::string& why);
  int findPoly(const std::string& id) const;

  Params p_{};
  std::vector<Polygon> polys_;
  std::set<std::string> done_;          // 통과 완료(재트리거 금지)
  State state_ = State::NONE;
  int target_ = -1;                     // polys_ 인덱스
  double stop_t_ = 0.0;
  std::optional<double> still_t_;       // STOPPED 중 |v| < eps 가 처음 된 시각
  bool speed_fallback_logged_ = false;
  std::optional<double> clear_since_;
  double last_update_t_ = -1e9;
  std::optional<double> last_assist_t_;
  bool entered_ = false;
  std::optional<xw::Crossing> exit_;    // CROSSING 진출 기준점
  std::optional<RoadFrame> road_;
  std::vector<Track> tracks_;
  std::map<std::pair<int, int>, std::pair<double, double>> cells_;   // 차도 격자 칸 → (처음 채워진 시각, 마지막으로 본 시각)
  int next_track_id_ = 1;
  double road_last_t_ = -1.0;
  bool road_known_ = false;
  std::map<unsigned, TrkTrack> trk_;
  std::vector<Car> trk_cars_;
  struct Sight { double t; xw::Pt p; unsigned id; bool ok; };   // 차도에서 본 차(고정 프레임). ok = 서 있음·멀어짐 확인
  std::deque<Sight> sights_;
  double trk_last_t_ = -1.0;
  bool trk_known_ = false;
  uint64_t trk_session_ = 0;
  bool yield_ = false;
  double yield_t_ = 0.0;
  std::optional<double> yield_clear_since_;
  std::string go_logged_;
  Output out_;
};

}  // namespace scv_bt_planner
