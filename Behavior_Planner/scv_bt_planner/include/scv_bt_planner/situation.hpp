// 상황 판단 — ROS 무의존 (단위시험 대상). 행동 선택(BehaviorSelector)의 조건 노드가 이 결과만 읽는다.
//
//   EnvironmentMonitor : 주행 환경이 안전한가 — 장애물 센서 수신, 위치 신뢰도(GPS·라이다 위치 추정), 지나갈 폭
//   PersonMonitor      : 인지 모듈이 준 사람(id·위치)으로 마주 오는 사람 / 앞사람 / 추월 가능 여부
//
// 지도의 구역(zone)은 쓰지 않는다. 좌표는 map(datum-local) 미터, 시간은 호스트가 주입한다.
#pragma once

#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "scv_bt_planner/crosswalk_monitor.hpp"

namespace scv_bt_planner {

// 경로 polyline 에서 차량 앞 [from_m, to_m] 구간을 0.25 m 마다 훑어 좌우로 이어서 비어 있는 폭의 최솟값을 돌려준다.
// 폭은 경로에서 ±half_scan_m 안만 센다(완전히 비면 2·half_scan_m). blocked(p) = 그 점이 막혔나. 경로가 모자라면 nullopt.
std::optional<double> freeWidthAhead(const std::vector<xw::Pt>& path, const xw::Pt& ego, double from_m, double to_m,
                                     double half_scan_m, const std::function<bool(const xw::Pt&)>& blocked);
// 경로 앞 [from_m, to_m] 의 한쪽(side=+1 왼쪽, -1 오른쪽)에 폭 width_m 만큼 비어 있는가(경로 중심에서 offset_m 부터).
bool sideFree(const std::vector<xw::Pt>& path, const xw::Pt& ego, double from_m, double to_m, int side, double offset_m,
              double width_m, const std::function<bool(const xw::Pt&)>& blocked);

class EnvironmentMonitor {
public:
  struct Params {
    bool enable = true;
    bool require_sensor = false;          // true = 장애물 센서를 한 번도 못 받은 것도 끊김으로 본다
    double sensor_timeout_s = 1.0;
    double gps_timeout_s = 2.0;
    double lidar_loc_timeout_s = 3.0;
    double gps_sigma_max_m = 0.5;         // 수평 표준편차가 이보다 크면 GPS 약함
    double min_free_width_m = 1.4;
    double slow_speed = 0.5;              // [m/s] 정지 사유가 아닌 불안전에서의 속도 상한
    double enter_hold_s = 0.5;            // 감속 사유는 이만큼 이어져야 켜진다(깜빡임 방지). 센서 끊김은 즉시
    double exit_hold_s = 1.0;             // 사라진 뒤 이만큼 이어져야 풀린다
  };
  struct Input {
    std::optional<double> sensor_age;     // 장애물 센서 마지막 수신부터 [s]. nullopt = 받은 적 없음
    bool gps_seen = false;
    bool gps_fix = false;
    double gps_sigma = -1.0;              // 수평 표준편차 [m], 음수 = 미상
    double gps_age = 0.0;
    bool lidar_loc_seen = false;          // 라이다 위치 추정 상태를 받은 적 있나
    bool lidar_loc_ok = false;
    double lidar_loc_age = 0.0;           // 상태는 스캔마다 온다 — 오래되면 정상으로 치지 않는다
    std::optional<double> free_width;     // nullopt = 판단 불가(장애물 지도 없음)
  };
  struct Output {
    bool sensor_lost = false, gps_weak = false, loc_unreliable = false, narrow = false;
    bool stop() const { return sensor_lost; }
    bool unsafe() const { return sensor_lost || loc_unreliable || narrow; }
    // 정지선에서 출발을 막는 사유(폭은 제외 — 횡단보도 주변 사람·연석이 폭을 줄일 수 있다)
    std::string departBlock() const;
    std::string reason() const;           // "" = 안전
  };
  void setParams(const Params& p) { p_ = p; }
  const Params& params() const { return p_; }
  const Output& update(double now, const Input& in);
  const Output& output() const { return out_; }

private:
  struct Debounce {
    bool state = false;
    std::optional<double> since;
    bool update(double now, bool raw, double on_s, double off_s);
  };
  Params p_;
  Output out_;
  Debounce loc_, narrow_;
};

class PersonMonitor {
public:
  struct Params {
    bool enable = true;
    double timeout_s = 1.0;               // 인지 결과가 이보다 오래되면 미상(사람 가지는 동작하지 않는다)
    double corridor_half_m = 1.0;         // 경로 중심에서 이 안에 있는 사람만 본다
    double corridor_hyst_m = 0.2;         // 한 번 띠 안으로 본 사람은 이만큼 더 벗어나야 뺀다(경계에서 깜빡임 방지)
    double range_m = 10.0;                // 경로를 따라 앞으로 보는 거리
    double front_m = 0.6;                 // 차량 중심에서 앞끝까지
    double vel_window_s = 0.8;
    double vel_min_window_s = 0.35;
    double walk_speed = 0.3;              // [m/s] 경로 방향 속도 크기가 이 이상이면 걷는 중
    double confirm_s = 0.3;               // 마주 옴·앞사람 판정이 이만큼 이어져야 켜진다
    double track_timeout_s = 0.6;
    double teleport_m = 1.5;              // 한 프레임에 이보다 크게 튀면 이력을 버린다
    double oncoming_range_m = 8.0;
    double oncoming_speed = 0.5;          // [m/s] 마주 오는 사람이 있을 때 상한
    double stop_gap_m = 1.5;              // 앞끝에서 이보다 가까우면 정지
    double resume_gap_m = 2.2;
    double stand_wait_s = 3.0;            // 바로 앞까지 온 사람이 멈춰 서면 이만큼 더 서 있다가 최저 속도로 비켜 간다
    double unsure_stop_s = 2.0;           // 정지 거리 안에서 막 잡혀 다가오는지 아직 모르는 사람: 알 때까지, 길어야 이만큼 선다. 0 = 끔
    double pass_clear_m = 1.0;            // 마주 오던 사람이 차량 중심 뒤로 이만큼 지나갈 때까지 정지 유지(뒤끝 0.49 m + 몸 반폭 + 여유). 0 = 끔
    double lost_hold_s = 3.0;             // 마주 오던 사람이 지나가기 전에 사라지면 이만큼 마지막 속도로 위치를 예상한다. 0 = 끔
    double lost_jump_m = 0.8;             // 다가오던 id 가 예상 위치에서 한 번에 이보다 벗어나면 다른 사람에게 옮겨 붙은 것으로 본다
    // 횡단보도를 건너는 중에만 쓰는 판단: 옆에서 경로로 들어오는 사람(SafetyLimit 이 횡단 중에만 적용한다)
    double side_walk_speed = 0.3;         // [m/s] 경로를 가로지르는 속도가 이 이상이면 본다
    double side_half_m = 0.9;             // 차체 반폭 + 몸 반폭 + 여유
    double side_range_m = 5.0;            // 앞끝에서 이 안의 사람
    double side_stop_gap_m = 2.0;         // 겹칠 것 같고 이보다 가까우면 정지(1.0 m/s 정지 거리 1.0 m + 여유)
    double side_time_margin_s = 1.0;
    double side_release_s = 0.6;          // 겹침이 이만큼 이어서 없어야 정지를 푼다
    double follow_range_m = 6.0;
    double follow_gap_m = 2.0;
    double follow_gain = 0.5;
    double follow_start_ratio = 0.9;      // 맞출 속도가 기본 속도의 이 비율보다 낮아지면 따라가기 시작, 기본 속도에 닿으면 끝
    double follow_tau_up_s = 1.0;         // 상한을 부드럽게(추정 속도 잡음). 내릴 때는 더 빨리
    double follow_tau_down_s = 0.3;
    double follow_min_speed = 0.3;        // 서 있는 사람 뒤에 묶이지 않게 남기는 속도(옆으로 비켜 가는 것은 지역 경로계획)
    double overtake_slower_ratio = 0.8;   // 앞사람 속도가 기본 속도의 이 비율보다 느려야 추월을 따진다
    double overtake_oncoming_clear_m = 10.0;
    double overtake_vehicle_clear_m = 10.0;
  };
  struct Person {
    unsigned id = 0;
    double gap = 0.0;      // 차량 앞끝에서 경로를 따라 [m]
    double lateral = 0.0;  // 경로 왼쪽 +
    double v_along = 0.0;  // 경로 방향 속도 [m/s] (앞으로 +)
    bool vel_ok = false;
  };
  struct Input {
    std::vector<xw::ObjFrame> frames;     // 지난 틱 이후 새 프레임
    std::string state = "off";            // "" = 신선, 그 밖 = 미상 사유
    std::optional<xw::Pt> pose;
    std::vector<xw::Pt> path;
    double cruise_speed = 1.0;
    bool side_free = false;               // 좌우 어느 쪽이든 추월 폭이 비어 있나
    bool near_crosswalk = false;
  };
  struct Output {
    std::string state = "off";            // "off" | "ok" | "unknown: ..."
    std::vector<Person> persons;          // 경로 띠 안 앞쪽 사람
    std::vector<xw::Pt> around;           // 추적 중인 모든 사람의 map 위치 — 지나갈 폭을 잴 때 사람은 뺀다
    std::optional<Person> oncoming, ahead;
    bool stop = false;                    // 마주 오는 사람이 아주 가까움(또는 그 사람이 방금 멈춰 섰거나 인지 결과가 막 끊김)
    std::optional<Person> side;           // 옆에서 들어와 차와 겹칠 것 같은 사람(횡단 중에만 적용)
    bool side_stop = false;
    std::optional<double> side_cap;
    int lost = 0;                         // 사라졌지만 아직 앞(또는 옆)에 있을 것으로 보는 사람 수
    std::optional<double> oncoming_cap, follow_cap;
    bool overtake_ok = false;             // 기록용 판단
    std::string overtake_why;             // ahead 가 있을 때만
  };
  void setParams(const Params& p) { p_ = p; }
  const Params& params() const { return p_; }
  const Output& update(double now, const Input& in);
  const Output& output() const { return out_; }
  void reset();

private:
  struct Track {
    struct Sample { double t, x, y; };
    std::deque<Sample> hist;              // 고정 프레임(odom) 위치 — map→odom 보정이 속도로 새지 않게
    double fix_yaw = 0.0;
    int cls = 0;
    xw::Pt c;                             // map
    bool in_way = false;
    bool coming = false;                  // 마지막 갱신 때 확인된 마주 오는 사람
    xw::Pt vf, vm;                        // 마지막 속도(고정 프레임, map)
    double coming_t = -1e9;               // 마지막으로 다가오던 시각(now)
    std::optional<double> oncoming_since, ahead_since;   // 프레임 시각
  };
  struct Lost { xw::Pt c, v; double t = 0.0; };   // 사라진 마주 오던 사람: map 위치·속도, 마지막 프레임 시각
  void remember(const Track& tr);
  Params p_;
  Output out_;
  std::vector<Lost> lost_;
  std::map<unsigned, Track> tracks_;
  double last_t_ = -1.0;
  bool stop_latched_ = false;
  std::optional<double> follow_v_;        // 따라가는 중이면 부드럽게 한 상한
  double follow_t_ = 0.0;
  double stop_t_ = 0.0;                   // 가까이서 다가오는 사람이 마지막으로 있던 시각(now)
  std::optional<double> unsure_since_;    // 모르는 채로 서 있기 시작한 시각(now)
  double unsure_t_ = 0.0;                 // 마지막으로 모르던 시각(now)
  double side_t_ = -1e9;                  // 옆 사람 때문에 서야 했던 마지막 시각(now)
  bool vehicle_near_ = false;             // 마지막 프레임에 가까운 차가 있었나
};

}  // namespace scv_bt_planner
