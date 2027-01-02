// 트리 수준 결정 시험 — 실제 XML(behavior_trees/scv_behavior.xml) 을 로드해 Context 입력 → 틱 → 출력을 확인한다.
// ROS 없이 돈다. 노드 단위 시험(path_manager·blocked_wait·profiles)이 못 보는 것: 노드 순서(안전 가드 → 임무 준비 →
// 횡단보도 > 환경 > 사람 > 기본), 데코레이터 결합.
// 마지막 시험은 틱 비용(µs·heap 할당 수) 벤치마크 — 최적화 회귀 지표.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>

#include "scv_bt_planner/bt_nodes.hpp"

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "."
#endif
#ifndef BT_TREE_DIR
#define BT_TREE_DIR "."
#endif

// ---- heap 할당 계수기(벤치마크용) -------------------------------------------------------------
static std::atomic<size_t> g_allocs{0};
void* operator new(std::size_t n)
{
  ++g_allocs;
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace scv_bt_planner;

namespace {

PathNode node(const std::string& id, double x, double y, double heading = 0.0)
{
  PathNode n; n.id = id; n.x = x; n.y = y; n.heading_deg = heading;
  return n;
}

// 동쪽으로 5 m 간격 직선
std::vector<PathNode> straight(int n)
{
  std::vector<PathNode> v;
  for (int i = 0; i < n; ++i) v.push_back(node("S" + std::to_string(i), 5.0 * i, 0.0));
  return v;
}

// 두 번째 노드에서 꺾임: sign=-1 우회전(남쪽), +1 좌회전(북쇽), deg 는 꺾임 각
std::vector<PathNode> bend(double deg, int sign)
{
  const double r = deg * M_PI / 180.0;
  std::vector<PathNode> v{node("B0", 0.0, 0.0), node("B1", 5.0, 0.0)};
  const double dx = 5.0 * std::cos(r), dy = sign * 5.0 * std::sin(r);
  v.push_back(node("B2", 5.0 + dx, dy));
  v.push_back(node("B3", 5.0 + 2 * dx, 2 * dy));
  return v;
}

bool has(const std::vector<std::string>& v, const std::string& s)
{
  for (const auto& x : v) if (x == s) return true;
  return false;
}

struct Fixture {
  Context ctx;
  Profiles profiles;
  BT::BehaviorTreeFactory factory;
  BT::Tree tree;

  Fixture()
  {
    ctx.profiles = &profiles;
    registerScvNodes(factory, ctx);
    tree = factory.createTreeFromFile(std::string(BT_TREE_DIR) + "/scv_behavior.xml");
  }
  // 임무 중 상태: 경로·위치·자율 모드·목표 거리
  void mission(std::vector<PathNode> nodes, int target_index = 1, double goal_distance = 3.0)
  {
    ctx.path.setPath(std::move(nodes), "p1");
    for (int i = 0; i < target_index; ++i) ctx.path.advanceToNextNode();
    ctx.pose = Pose2D{0.0, 0.0, 0.0};
    ctx.control_mode = 1;
    ctx.goal_distance = goal_distance;
  }
  BT::NodeStatus tick(double now = 100.0)
  {
    ctx.now = now;
    ctx.resetTick();
    ctx.assessSituation();
    return tree.tickOnce();
  }
};

}  // namespace

TEST(Tree, NoPathRootFails)
{
  Fixture f;
  f.ctx.pose = Pose2D{};
  EXPECT_EQ(f.tick(), BT::NodeStatus::FAILURE);
  EXPECT_TRUE(f.ctx.behavior_name.empty());
  EXPECT_FALSE(f.ctx.request_stop);
  EXPECT_TRUE(f.ctx.blocked_actions.empty());
}

TEST(Tree, PendingAlignBlocksMission)
{
  Fixture f;
  f.mission(straight(4));
  f.ctx.pending_align = true;
  EXPECT_EQ(f.tick(), BT::NodeStatus::FAILURE);
  EXPECT_TRUE(f.ctx.behavior_name.empty());
  f.ctx.pending_align = false;
  EXPECT_EQ(f.tick(), BT::NodeStatus::SUCCESS);
}

TEST(Tree, EmergencyStopEndsTick)
{
  Fixture f;
  f.mission(straight(4));
  f.ctx.emergency_stop = true;
  EXPECT_EQ(f.tick(), BT::NodeStatus::FAILURE);
  EXPECT_TRUE(f.ctx.request_stop);
  EXPECT_EQ(f.ctx.stop_reason, "emergency_stop");
  EXPECT_EQ(f.ctx.behavior_name, "STOP:emergency_stop");
  EXPECT_TRUE(f.ctx.overlay.empty()) << "Drive 까지 가지 않는다";
  EXPECT_FALSE(f.ctx.shouldBeMoving());
}

TEST(Tree, StraightFollowsPath)
{
  Fixture f;
  f.mission(straight(4));
  EXPECT_EQ(f.tick(), BT::NodeStatus::SUCCESS);
  EXPECT_EQ(f.ctx.behavior_name, "sidewalk");
  EXPECT_TRUE(f.ctx.overlay.empty()) << "기본 = 오버레이 없음(경로 단순 추종)";
  ASSERT_TRUE(f.ctx.localization_hint.has_value());
  EXPECT_EQ(*f.ctx.localization_hint, "gps");
  EXPECT_TRUE(f.ctx.pause_requests.empty());
  EXPECT_FALSE(f.ctx.need_publish_waypoints);
}

TEST(Tree, TurnsDoNotChangeBehavior)
{
  // 경로가 꺾여도 행동은 바뀌지 않는다 — 회전 프로필은 없고 경로 추종 그대로
  for (int sign : {-1, +1}) {
    Fixture f;
    f.mission(bend(90.0, sign), 1, 3.0);
    EXPECT_EQ(f.tick(), BT::NodeStatus::SUCCESS);
    EXPECT_EQ(f.ctx.behavior_name, "sidewalk");
    EXPECT_TRUE(f.ctx.overlay.empty());
  }
}

TEST(Tree, SelfDiagnosisHoldsOnVehicleFault)
{
  // 차체 상태를 한 번도 못 받았으면(시뮬레이터) 정상 취급
  {
    Fixture f;
    f.mission(straight(4));
    EXPECT_EQ(f.tick(), BT::NodeStatus::SUCCESS);
    EXPECT_FALSE(f.ctx.hold);
    EXPECT_EQ(f.ctx.behavior_name, "sidewalk");
  }
  // 모터 드라이버 고장 비트 → 정지 유지(pause 갱신), 행동 선택·정체 대응은 돌지 않는다. 비상정지는 내지 않는다.
  {
    Fixture f;
    f.mission(straight(4));
    f.ctx.self_diag.onStatus(100.0, SelfDiagnosis::ERR_MOTOR_DRIVER, 26.0, 0);
    EXPECT_EQ(f.tick(100.0), BT::NodeStatus::FAILURE);
    EXPECT_TRUE(f.ctx.hold);
    EXPECT_EQ(f.ctx.behavior_name, "HOLD:self_diagnosis:error_code_0x0100");
    EXPECT_FALSE(f.ctx.request_stop);
    EXPECT_FALSE(f.ctx.shouldBeMoving());
    ASSERT_EQ(f.ctx.pause_requests.size(), 1u);
    EXPECT_EQ(f.ctx.pause_requests[0].node_id, "hold");
    EXPECT_FALSE(f.ctx.pause_requests[0].quiet) << "사유가 바뀐 첫 틱은 기록한다";
    // 갱신 주기(0.2 s) 안에는 다시 내지 않고, 간격은 pause 길이(0.6 s)보다 짧다
    f.ctx.self_diag.onStatus(100.1, SelfDiagnosis::ERR_MOTOR_DRIVER, 26.0, 0);
    f.tick(100.1);
    EXPECT_TRUE(f.ctx.pause_requests.empty());
    f.ctx.self_diag.onStatus(100.2, SelfDiagnosis::ERR_MOTOR_DRIVER, 26.0, 0);
    f.tick(100.2);
    ASSERT_EQ(f.ctx.pause_requests.size(), 1u);
    EXPECT_TRUE(f.ctx.pause_requests[0].quiet);
    for (double t = 100.25; t < 130.0; t += 0.05) {
      f.ctx.self_diag.onStatus(t, SelfDiagnosis::ERR_MOTOR_DRIVER, 26.0, 0);
      f.tick(t);
    }
    EXPECT_EQ(f.ctx.blocked.state(), "NORMAL") << "의도된 정지 — WAIT/CREEP 없음";
    // 고장이 사라지면 바로 주행으로 돌아간다
    f.ctx.self_diag.onStatus(130.0, 0, 26.0, 0);
    EXPECT_EQ(f.tick(130.0), BT::NodeStatus::SUCCESS);
    EXPECT_FALSE(f.ctx.hold);
    EXPECT_EQ(f.ctx.behavior_name, "sidewalk");
  }
  // 받다가 끊기면(1 s) 이상
  {
    Fixture f;
    f.mission(straight(4));
    f.ctx.self_diag.onStatus(100.0, 0, 26.0, 0);
    EXPECT_EQ(f.tick(100.9), BT::NodeStatus::SUCCESS);
    EXPECT_EQ(f.tick(101.1), BT::NodeStatus::FAILURE);
    EXPECT_EQ(f.ctx.behavior_name, "HOLD:self_diagnosis:vehicle_status_stale");
  }
  // 비상정지가 자가 진단보다 먼저다
  {
    Fixture f;
    f.mission(straight(4));
    f.ctx.self_diag.onStatus(100.0, SelfDiagnosis::ERR_MOTOR_DRIVER, 26.0, 0);
    f.ctx.emergency_stop = true;
    f.tick(100.0);
    EXPECT_TRUE(f.ctx.request_stop);
    EXPECT_FALSE(f.ctx.hold);
  }
}

TEST(SelfDiag, CommLossVersusFault)
{
  SelfDiagnosis d;
  d.onStatus(1.0, 0, 26.0, 0);
  EXPECT_FALSE(d.evaluate(1.0).comm_only);
  EXPECT_TRUE(d.evaluate(3.0).comm_only) << "정상이다가 끊김";
  d.onStatus(4.0, SelfDiagnosis::ERR_MOTOR_DRIVER, 26.0, 0);
  EXPECT_FALSE(d.evaluate(4.0).comm_only);
  EXPECT_EQ(d.evaluate(6.0).reason, "vehicle_status_stale");
  EXPECT_FALSE(d.evaluate(6.0).comm_only) << "고장 보고 뒤 끊기면 고장으로 본다";
}

TEST(SelfDiag, RulesAndMasks)
{
  SelfDiagnosis d;
  EXPECT_TRUE(d.evaluate(0.0).ok) << "미수신 + require_status=false";
  SelfDiagnosis::Params p; p.require_status = true;
  d.setParams(p);
  EXPECT_EQ(d.evaluate(0.0).reason, "no_vehicle_status");
  // 배터리 경고·RC 신호 없음은 기본 마스크에서 빠진다
  d.onStatus(1.0, SelfDiagnosis::ERR_BATTERY_WARNING | SelfDiagnosis::ERR_RC_SIGNAL_LOSS, 26.0, 0);
  EXPECT_TRUE(d.evaluate(1.0).ok);
  d.onStatus(1.0, SelfDiagnosis::ERR_BATTERY_FAULT, 26.0, 0);
  EXPECT_EQ(d.evaluate(1.0).reason, "error_code_0x0001");
  d.onStatus(1.0, SelfDiagnosis::ERR_STEER_ENCODER | SelfDiagnosis::ERR_RC_SIGNAL_LOSS, 26.0, 0);
  EXPECT_EQ(d.evaluate(1.0).reason, "error_code_0x0080") << "마스크 밖 비트는 사유에서 뺀다";
  // 모터 드라이버: 과열은 이상, 입력 전압 낮음·enabled 비트(0x40)는 아님
  d.onStatus(1.0, 0, 26.0, SelfDiagnosis::DRV_INPUT_VOLTAGE_LOW | 0x40);
  EXPECT_TRUE(d.evaluate(1.0).ok);
  d.onStatus(1.0, 0, 26.0, SelfDiagnosis::DRV_MOTOR_OVERHEAT | 0x40);
  EXPECT_EQ(d.evaluate(1.0).reason, "motor_driver_0x02");
  // 배터리 하한은 기본 꺼짐, 켜면 검사
  d.onStatus(1.0, 0, 20.0, 0);
  EXPECT_TRUE(d.evaluate(1.0).ok);
  p.min_battery_v = 22.0; d.setParams(p);
  EXPECT_EQ(d.evaluate(1.0).reason, "battery_low_20.0V");
  p.enable = false; d.setParams(p);
  EXPECT_TRUE(d.evaluate(99.0).ok) << "끄면 항상 정상";
}

// ---- 상황 판단 가지 ---------------------------------------------------------------------------------------
namespace {
// 경로(동쪽) 위 사람을 등속으로 0.1 s 마다 넣으며 sec 초 돌린다. 반환 = 마지막 시각
double walk(Fixture& f, double t0, double sec, double px, double vx, double py = 0.0)
{
  f.ctx.map_origin_utm = std::make_pair(0.0, 0.0);
  f.ctx.person_in.pose = xw::Pt{0.0, 0.0};
  f.ctx.person_in.path = f.ctx.mapPath(f.ctx.person_in.pose);
  f.ctx.person_in.state = "";
  double t = t0;
  for (int k = 0; k <= static_cast<int>(sec * 10 + 0.5); ++k) {
    t = t0 + 0.1 * k;
    xw::TrackedObj o; o.id = 7; o.cls = xw::OBJ_PEDESTRIAN;
    o.c = o.cf = {px + vx * 0.1 * k, py};
    xw::ObjFrame fr; fr.t = t; fr.objs = {o};
    f.ctx.person_in.frames = {fr};
    f.tick(t);
  }
  return t;
}
}  // namespace

TEST(Tree, EnvironmentBranchSlowsOrStops)
{
  Fixture f;
  f.mission(straight(7), 1, 3.0);
  // 위치를 믿기 어려움(GPS 약함 + 라이다 위치 추정 비정상) → 감속
  f.ctx.env_in.gps_seen = true; f.ctx.env_in.gps_fix = true; f.ctx.env_in.gps_sigma = 1.5;
  f.ctx.env_in.lidar_loc_seen = true; f.ctx.env_in.lidar_loc_ok = true;
  f.tick(100.0); f.tick(101.0);
  EXPECT_EQ(f.ctx.behavior_name, "sidewalk") << "라이다 위치 추정이 살아 있으면 그대로 주행";
  EXPECT_EQ(*f.ctx.localization_hint, "pcd_hold") << "GPS 약함 힌트";
  f.ctx.env_in.lidar_loc_ok = false;
  f.tick(102.0); f.tick(102.6);
  EXPECT_EQ(f.ctx.behavior_name, "caution");
  EXPECT_DOUBLE_EQ(*f.ctx.speed_cap, 0.5);
  EXPECT_FALSE(f.ctx.situation_hold);
  // 장애물 센서 끊김 → 정지 유지, 정체 대응 없음
  f.ctx.env_in.sensor_age = 1.2;
  f.tick(103.0);
  EXPECT_TRUE(f.ctx.situation_hold);
  ASSERT_EQ(f.ctx.pause_requests.size(), 1u);
  EXPECT_EQ(f.ctx.pause_requests[0].node_id, "situation");
  double last = 103.0;
  for (double t = 103.05; t < 130.0; t += 0.05) {
    f.tick(t);
    if (!f.ctx.pause_requests.empty()) { EXPECT_LT(t - last, 0.6); last = t; }
  }
  EXPECT_EQ(f.ctx.blocked.state(), "NORMAL");
  // 돌아오면 풀린다
  f.ctx.env_in.sensor_age = 0.05; f.ctx.env_in.lidar_loc_ok = true;
  f.tick(130.0); f.tick(131.1);
  EXPECT_EQ(f.ctx.behavior_name, "sidewalk");
  EXPECT_FALSE(f.ctx.speed_cap.has_value());
}

TEST(Tree, PersonBranches)
{
  {
    Fixture f; f.mission(straight(7), 1, 3.0);
    walk(f, 100.0, 1.0, 8.0, -1.0);
    EXPECT_EQ(f.ctx.behavior_name, "yield_person");
    EXPECT_DOUBLE_EQ(*f.ctx.speed_cap, 0.5);
    EXPECT_FALSE(f.ctx.situation_hold);
    walk(f, 101.1, 5.0, 6.9, -1.0);   // 1.9 m 까지(앞끝에서 1.3 m)
    EXPECT_TRUE(f.ctx.situation_hold);
    EXPECT_FALSE(f.ctx.shouldBeMoving());
  }
  {
    Fixture f; f.mission(straight(7), 1, 3.0);
    walk(f, 100.0, 1.0, 2.6, 0.5);
    EXPECT_EQ(f.ctx.behavior_name, "follow_person");
    EXPECT_FALSE(f.ctx.situation_hold);
    EXPECT_NEAR(*f.ctx.speed_cap, 0.70, 0.06);   // 식의 값 0.5 + 0.5·(2.5 − 2.0) = 0.75 를 뒤늦게 따라 오르는 중
  }
  {
    Fixture f; f.mission(straight(7), 1, 3.0);
    walk(f, 100.0, 1.0, 5.0, -1.0, 2.0);
    EXPECT_EQ(f.ctx.behavior_name, "sidewalk") << "경로 밖 사람";
  }
}

TEST(Tree, PersonStopSurvivesEnvironmentBranch)
{
  // 폭이 좁아 환경 가지가 먼저 뽑혀도 마주 오는 사람 앞 정지는 그대로다
  Fixture f; f.mission(straight(7), 1, 3.0);
  f.ctx.env_in.free_width = 1.0;
  walk(f, 100.0, 1.5, 3.4, -1.0);
  EXPECT_EQ(f.ctx.behavior_name, "caution");
  EXPECT_TRUE(f.ctx.situation_hold);
  EXPECT_EQ(f.ctx.limit_reason, "person_close");
}

TEST(Tree, RefreshWaypointsThresholds)
{
  Fixture f;
  f.mission(straight(4));
  f.ctx.waypoints_published = true;
  f.ctx.anchor_moved_m = 0.4; f.ctx.anchor_moved_deg = 4.0;
  f.tick();
  EXPECT_FALSE(f.ctx.need_publish_waypoints);
  f.ctx.anchor_moved_m = 0.6;
  f.tick();
  EXPECT_TRUE(f.ctx.need_publish_waypoints);
  f.ctx.anchor_moved_m = 0.0; f.ctx.anchor_moved_deg = -6.0;
  f.tick();
  EXPECT_TRUE(f.ctx.need_publish_waypoints) << "회전은 절대값";
  f.ctx.waypoints_published = false;   // 아직 발행 전이면 요청하지 않는다(노드가 어차피 발행)
  f.tick();
  EXPECT_FALSE(f.ctx.need_publish_waypoints);
}

TEST(Tree, BlockedEscalationThroughTree)
{
  Fixture f;
  f.mission(straight(4));
  bool announced = false;
  for (double t = 0.0; t < 4.5; t += 0.05) {
    f.tick(t);
    if (has(f.ctx.blocked_actions, "announce:BLOCKED_WAIT")) {
      announced = true;
      EXPECT_GE(t, 4.0 - 1e-9) << "detect_sec 4 s 전엔 발동하지 않는다";
    }
  }
  EXPECT_TRUE(announced);
  EXPECT_EQ(f.ctx.blocked.state(), "BLOCKED_WAIT");
  EXPECT_EQ(f.ctx.behavior_name, "sidewalk") << "에스컬레이션은 행동 선택 위에 얹힌다";
  // 진행하면 복귀
  f.ctx.pose = Pose2D{1.0, 0.0, 0.0};
  f.tick(5.0);
  EXPECT_TRUE(has(f.ctx.blocked_actions, "announce:NORMAL"));
}

TEST(Tree, BlockedHeldWhileNotListening)
{
  Fixture f;
  f.mission(straight(4));
  f.ctx.control_mode = 3;   // RC 수동
  for (double t = 0.0; t < 20.0; t += 0.05) f.tick(t);
  EXPECT_EQ(f.ctx.blocked.state(), "NORMAL");
  // 목표 근접(near_goal_hold_off 0.8) 도 정체 아님
  Fixture g;
  g.mission(straight(4), 1, 0.5);
  for (double t = 0.0; t < 20.0; t += 0.05) g.tick(t);
  EXPECT_EQ(g.ctx.blocked.state(), "NORMAL");
}

// ---- 횡단보도 폴리곤(semantic) — CrosswalkStop / CrosswalkActive ---------------------------------------------
namespace {
// 경로 S0..S6 (동쪽 5 m 간격), 횡단보도 x∈[12,16] × y∈[-3.5,3.5] → 정지선 x=11. datum 0,0 (map = UTM).
void withCrosswalk(Fixture& f, double x)
{
  f.ctx.map_origin_utm = std::make_pair(0.0, 0.0);
  // 트리 연동(정지 유지·속도 상한·행동 덮어쓰기) 시험은 종전 출발 규칙으로 둔다 — 12-08 차량 감시 규칙은 test_crosswalk_monitor 의 XwCar.
  auto cp = f.ctx.crosswalk.params();
  cp.wait_pedestrians = true;
  cp.watch_vehicles = false;
  f.ctx.crosswalk.setParams(cp);
  f.ctx.crosswalk.setPolygons({{"xw1", {{12, -3.5}, {16, -3.5}, {16, 3.5}, {12, 3.5}}}});
  f.ctx.crosswalk_in.pose = xw::Pt{x, 0.0};
  f.ctx.crosswalk_in.occ_points = 0;
  f.ctx.pose = Pose2D{x, 0.0, 0.0};
}
}  // namespace

TEST(Tree, CrosswalkWithoutPolygonDoesNothing)
{
  for (bool enable : {true, false}) {
    Fixture f;
    f.mission(straight(7), 2, 0.5);
    f.ctx.map_origin_utm = std::make_pair(0.0, 0.0);
    CrosswalkMonitor::Params p; p.enable = enable;
    f.ctx.crosswalk.setParams(p);
    if (!enable) withCrosswalk(f, 10.9);   // 끄면 폴리곤이 있어도 동작하지 않는다
    f.tick(101.0);
    EXPECT_TRUE(f.ctx.pause_requests.empty());
    EXPECT_FALSE(f.ctx.speed_cap.has_value());
    EXPECT_EQ(f.ctx.behavior_name, "sidewalk");
  }
}

TEST(Tree, SafetyLimitAppliesWhileApproachingCrosswalk)
{
  Fixture f;
  f.mission(straight(7), 2, 3.0);
  withCrosswalk(f, 7.0);
  f.tick(100.0);
  ASSERT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::APPROACH);
  EXPECT_FALSE(f.ctx.situation_hold);
  f.ctx.env_in.sensor_age = 2.0;
  f.tick(100.05);
  EXPECT_EQ(f.ctx.behavior_name, "crosswalk");
  EXPECT_TRUE(f.ctx.situation_hold) << "접근 중(인도)에 센서가 끊기면 선다";
  // 출발했지만 아직 차도 앞
  Fixture g;
  g.mission(straight(7), 3, 3.0);
  withCrosswalk(g, 10.9);
  g.ctx.crosswalk_in.speed = 0.0;
  double t = 100.0;
  while (g.ctx.crosswalk.state() != CrosswalkMonitor::State::CROSSING && t < 110.0) g.tick(t += 0.05);
  ASSERT_EQ(g.ctx.crosswalk.state(), CrosswalkMonitor::State::CROSSING);
  g.ctx.env_in.sensor_age = 2.0;
  g.tick(t += 0.05);
  EXPECT_TRUE(g.ctx.situation_hold);
  EXPECT_DOUBLE_EQ(*g.ctx.speed_cap, g.ctx.crosswalk.params().cross_speed);
}

TEST(Tree, UnsafeEnvironmentBlocksDepartureButNotCrossing)
{
  Fixture f;
  f.mission(straight(7), 3, 3.0);
  withCrosswalk(f, 10.9);
  f.ctx.crosswalk_in.speed = 0.0;
  f.ctx.env_in.sensor_age = 2.0;
  double t = 100.0;
  for (; t < 110.0; t += 0.05) f.tick(t);
  EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::STOPPED) << "센서가 끊기면 출발하지 않는다";
  f.ctx.env_in.sensor_age = 0.0;
  for (; t < 113.0; t += 0.05) f.tick(t);
  EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::CROSSING);
  f.ctx.crosswalk_in.pose = xw::Pt{13.0, 0.0};
  f.ctx.env_in.sensor_age = 2.0;
  f.tick(t);
  EXPECT_EQ(f.ctx.behavior_name, "crosswalk");
  EXPECT_FALSE(f.ctx.situation_hold) << "차도 위에서는 서지 않고 마저 건넌다";
}

namespace {
// 횡단 중(차량 중심 x=13, 횡단보도 x∈[12,16]) 사람 한 명과 차 한 대(car_v0 = 도로 방향 거리, 없으면 nullopt)를 0.1 s 마다 넣는다
struct RoadRun { bool hold = false; double cap = 9.0; bool quiet = true; std::string reason; };
RoadRun onRoad(Fixture& f, double px, double py, double vx, double vy, std::optional<double> car_y, const std::string& state = "", double sec = 1.5)
{
  auto cp = f.ctx.crosswalk.params();
  cp.watch_vehicles = true; cp.wait_pedestrians = false; cp.road_source = "perception"; cp.cross_speed = 1.0;
  f.ctx.crosswalk.setParams(cp);
  f.ctx.crosswalk_in.speed = 0.0; f.ctx.person_in.state = "";
  double t = 100.0;
  auto step = [&](double x, std::vector<xw::TrackedObj> objs, const std::string& st) {
    f.ctx.pose = Pose2D{x, 0.0, 0.0}; f.ctx.crosswalk_in.pose = f.ctx.person_in.pose = xw::Pt{x, 0.0};
    f.ctx.person_in.path = f.ctx.mapPath(f.ctx.person_in.pose);
    xw::ObjFrame fr; fr.t = t; fr.objs = objs; for (auto& o : fr.objs) o.cf = o.c;
    f.ctx.person_in.frames = {fr};
    f.ctx.crosswalk_in.obj_state = st; f.ctx.crosswalk_in.obj_frames = st.empty() ? std::vector<xw::ObjFrame>{fr} : std::vector<xw::ObjFrame>{};
    f.tick(t); t += 0.1;
  };
  while (f.ctx.crosswalk.state() != CrosswalkMonitor::State::CROSSING && t < 110.0) step(10.9, {}, "");
  EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::CROSSING);
  RoadRun r;
  for (int k = 0; k <= static_cast<int>(sec * 10); ++k) {
    std::vector<xw::TrackedObj> v(1); v[0].id = 7; v[0].cls = xw::OBJ_PEDESTRIAN; v[0].c = {px + vx * 0.1 * k, py + vy * 0.1 * k};
    if (car_y) { xw::TrackedObj c; c.id = 9; c.cls = xw::OBJ_VEHICLE; c.c = {13.0, *car_y - 0.6 * k}; v.push_back(c); }
    step(13.0, v, state);
  }
  r.hold = f.ctx.situation_hold; r.cap = f.ctx.speed_cap.value_or(9.0); r.quiet = f.ctx.crosswalk.output().road_quiet; r.reason = f.ctx.limit_reason;
  return r;
}
void crossingFixture(Fixture& f, bool limit_on_road = true)
{
  f.mission(straight(7), 3, 3.0); withCrosswalk(f, 10.9);
  if (limit_on_road) { auto cp = f.ctx.crosswalk.params(); cp.person_limit_on_road = true; f.ctx.crosswalk.setParams(cp); }
}
}  // namespace

TEST(Tree, PersonStopsVehicleOnRoadOnlyWhenNoCar)
{
  { Fixture f; crossingFixture(f); const auto r = onRoad(f, 16.5, 0.4, -1.0, 0.0, std::nullopt);
    EXPECT_TRUE(r.quiet); EXPECT_TRUE(r.hold); EXPECT_EQ(r.reason, "person_close"); EXPECT_DOUBLE_EQ(r.cap, 0.5); }
  { Fixture f; crossingFixture(f); const auto r = onRoad(f, 16.5, 0.4, -1.0, 0.0, 25.0);
    EXPECT_FALSE(r.quiet); EXPECT_FALSE(r.hold) << "차가 오면 사람 때문에 차도에 서지 않는다"; EXPECT_DOUBLE_EQ(r.cap, 1.0); }
  { Fixture f; crossingFixture(f); const auto r = onRoad(f, 16.5, 0.4, -1.0, 0.0, std::nullopt, "stale 1.2s");
    EXPECT_FALSE(r.quiet); EXPECT_FALSE(r.hold) << "차도 상태를 모르면 종전대로 건넌다"; }
}

// 차도 위 사람 제한과 출발 전 여유 확인은 기본으로 꺼져 있다: 앞에서 오는 사람·옆에서 들어오는 사람 모두 서지 않고 마저 건넌다
TEST(Tree, PersonLimitOnRoadIsOffByDefault)
{
  const CrosswalkMonitor::Params d;
  EXPECT_FALSE(d.person_limit_on_road); EXPECT_LT(d.lead_room_m, 0.0);
  { Fixture f; crossingFixture(f, false); const auto r = onRoad(f, 16.5, 0.4, -1.0, 0.0, std::nullopt);
    EXPECT_FALSE(r.hold); EXPECT_DOUBLE_EQ(r.cap, 1.0); }
  { Fixture f; crossingFixture(f, false); const auto r = onRoad(f, 15.0, 2.6, 0.0, -1.0, std::nullopt, "", 1.0);
    EXPECT_TRUE(f.ctx.person.output().side_stop); EXPECT_FALSE(r.hold); EXPECT_DOUBLE_EQ(r.cap, 1.0); }
}

// 미확인 차: 20 m 밖에 갓 나타난 물체 하나(움직임 미정) → 사람 앞 정지 유지, 끄면 종전처럼 푼다
TEST(Tree, UnsureCarKeepsPersonStop)
{
  for (const bool keep : {true, false}) {
    Fixture f; crossingFixture(f);
    auto cp = f.ctx.crosswalk.params(); cp.person_stop_when_unsure = keep; f.ctx.crosswalk.setParams(cp);
    onRoad(f, 16.5, 0.4, -1.0, 0.0, std::nullopt);
    const double t0 = f.ctx.now;
    for (int k = 1; k <= 3; ++k) {
      xw::TrackedObj a; a.id = 7; a.cls = xw::OBJ_PEDESTRIAN; a.c = a.cf = {15.0 - 0.1 * k, 0.4};
      xw::TrackedObj c; c.id = 9; c.cls = xw::OBJ_VEHICLE; c.c = c.cf = {13.0, 20.0};
      xw::ObjFrame fr; fr.t = t0 + 0.1 * k; fr.objs = {a, c};
      f.ctx.person_in.frames = {fr}; f.ctx.crosswalk_in.obj_frames = {fr};
      f.tick(fr.t);
    }
    EXPECT_TRUE(f.ctx.crosswalk.output().car_unsure);
    EXPECT_FALSE(f.ctx.crosswalk.output().road_quiet);
    EXPECT_EQ(f.ctx.situation_hold, keep);
  }
}

// 같은 방향 앞사람: 차도(x 12~16)를 벗어나기 전에 따라잡으면 출발을 미루고, 충분히 멀거나 끄면 출발한다
TEST(Tree, LeadPersonDelaysDepartureUntilRoom)
{
  auto run = [](double room, double x0, double speed, double sec) {
    Fixture f; crossingFixture(f);
    auto cp = f.ctx.crosswalk.params();
    cp.watch_vehicles = true; cp.wait_pedestrians = false; cp.road_source = "perception"; cp.cross_speed = 1.0; cp.lead_room_m = room;
    f.ctx.crosswalk.setParams(cp);
    f.ctx.crosswalk_in.speed = 0.0; f.ctx.person_in.state = ""; f.ctx.crosswalk_in.obj_state = "";
    f.ctx.pose = Pose2D{10.9, 0.0, 0.0}; f.ctx.crosswalk_in.pose = f.ctx.person_in.pose = xw::Pt{10.9, 0.0};
    f.ctx.person_in.path = f.ctx.mapPath(f.ctx.person_in.pose);
    bool blocked = false;
    for (int k = 0; k <= static_cast<int>(sec * 10); ++k) {
      xw::TrackedObj o; o.id = 7; o.cls = xw::OBJ_PEDESTRIAN; o.c = o.cf = {x0 + speed * 0.1 * k, 0.0};
      xw::ObjFrame fr; fr.t = 100.0 + 0.1 * k; fr.objs = {o};
      f.ctx.person_in.frames = {fr}; f.ctx.crosswalk_in.obj_frames = {fr};
      f.tick(fr.t);
      blocked = blocked || f.ctx.crosswalk.output().lead_blocks;
      if (f.ctx.crosswalk.state() == CrosswalkMonitor::State::CROSSING) return std::make_pair(true, blocked);
    }
    return std::make_pair(false, blocked);
  };
  EXPECT_EQ(run(2.0, 12.5, 0.3, 6.0), std::make_pair(false, true));
  EXPECT_EQ(run(-1.0, 12.5, 0.3, 6.0), std::make_pair(true, false));
  EXPECT_EQ(run(2.0, 12.5, 0.5, 15.0), std::make_pair(true, true)) << "앞사람이 멀어지면 출발";
  EXPECT_TRUE(run(2.0, 12.5, 0.0, 8.0).first) << "서 있는 사람 때문에 영영 묶이지 않는다";
}

TEST(Tree, SideEntryStopsOnRoadButNotOnSidewalk)
{
  Fixture f; crossingFixture(f);
  const auto r = onRoad(f, 15.0, 2.6, 0.0, -1.0, std::nullopt, "", 1.0);
  EXPECT_TRUE(r.hold); EXPECT_EQ(r.reason, "person_crossing");
  // 2 m/s 로 빠르게 건너 '차량' 기준을 넘는 보행자여도 정지가 풀리지 않는다
  Fixture h; crossingFixture(h);
  const auto q = onRoad(h, 15.0, 4.5, 0.0, -2.0, std::nullopt, "", 1.6);
  EXPECT_TRUE(q.quiet); EXPECT_TRUE(q.hold);
  // 인도(횡단보도 없음)에서는 옆 진입 판단을 쓰지 않는다
  Fixture g; g.mission(straight(7), 1, 3.0);
  g.ctx.map_origin_utm = std::make_pair(0.0, 0.0); g.ctx.person_in.state = ""; g.ctx.person_in.pose = xw::Pt{0.0, 0.0};
  g.ctx.person_in.path = g.ctx.mapPath(g.ctx.person_in.pose);
  for (int k = 0; k <= 9; ++k) {
    xw::TrackedObj o; o.id = 7; o.cls = xw::OBJ_PEDESTRIAN; o.c = o.cf = {2.0, 2.6 - 0.1 * k};
    xw::ObjFrame fr; fr.t = 100.0 + 0.1 * k; fr.objs = {o}; g.ctx.person_in.frames = {fr}; g.tick(fr.t);
  }
  EXPECT_TRUE(g.ctx.person.output().side_stop); EXPECT_FALSE(g.ctx.situation_hold);
}

TEST(Tree, CrosswalkPolygonStopsAndHolds)
{
  Fixture f;
  f.mission({node("N0001", 0, 0), node("N0002", 5, 0), node("N0003", 10, 0), node("S3", 15, 0), node("S4", 20, 0)},
            2, 0.5);
  withCrosswalk(f, 7.0);
  f.tick(100.0);
  EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::APPROACH);
  EXPECT_TRUE(f.ctx.pause_requests.empty());
  ASSERT_TRUE(f.ctx.speed_cap.has_value());
  EXPECT_DOUBLE_EQ(*f.ctx.speed_cap, 0.5);
  EXPECT_EQ(f.ctx.behavior_name, "crosswalk");
  EXPECT_EQ(f.ctx.overlay, "crosswalk");
  ASSERT_EQ(f.ctx.crosswalk_log.size(), 1u);
  // 정지선 도달 → STOPPED: pause_command(quiet) + hold
  f.ctx.crosswalk_in.pose = xw::Pt{10.8, 0.0};
  f.tick(101.0);
  EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::STOPPED);
  EXPECT_TRUE(f.ctx.crosswalk_hold);
  ASSERT_EQ(f.ctx.pause_requests.size(), 1u);
  EXPECT_EQ(f.ctx.pause_requests[0].node_id, "crosswalk:xw1");
  EXPECT_DOUBLE_EQ(f.ctx.pause_requests[0].duration, 0.6);
  EXPECT_TRUE(f.ctx.pause_requests[0].quiet);
  EXPECT_FALSE(f.ctx.shouldBeMoving());
  EXPECT_DOUBLE_EQ(*f.ctx.speed_cap, 0.5) << "정지 중에도 출발 속도 상한 유지(파라미터 출렁임 방지)";
  // 재발행은 pause_refresh(0.2 s) 주기
  f.tick(101.1);
  EXPECT_TRUE(f.ctx.pause_requests.empty());
  f.tick(101.2);
  EXPECT_EQ(f.ctx.pause_requests.size(), 1u);
}

TEST(Tree, CrosswalkStoppedSuppressesBlockedEscalation)
{
  // 보행자가 계속 있어 60 s 정지 — BLOCKED_WAIT/CREEP 없이 정지 유지, assist 는 횡단보도 경로로만(30 s, 45 s ...)
  Fixture f;
  f.mission(straight(7), 2, 3.0);
  withCrosswalk(f, 10.9);
  f.ctx.crosswalk_in.occ_points = 25;
  int assists = 0;
  double last_pause = -1.0;
  bool pause_gap = false;
  for (double t = 0.0; t < 60.0; t += 0.05) {
    f.tick(t);
    EXPECT_TRUE(f.ctx.crosswalk_hold);
    for (const auto& a : f.ctx.blocked_actions) {
      EXPECT_NE(a, "creep_on");
      EXPECT_NE(a, "announce:BLOCKED_WAIT");
    }
    if (!f.ctx.crosswalk_assist.empty()) ++assists;
    if (!f.ctx.pause_requests.empty()) {
      if (last_pause >= 0.0 && t - last_pause > 0.6 - 1e-6) pause_gap = true;
      last_pause = t;
    }
  }
  EXPECT_EQ(f.ctx.blocked.state(), "NORMAL");
  EXPECT_EQ(assists, 2) << "wait_timeout 30 s 에 1회 + assist_repeat 15 s (45 s)";
  EXPECT_FALSE(pause_gap) << "pause_command 재발행 간격 < pause_sec — 정지가 끊기지 않는다";
  // 비면 통과: clear_hold 1.5 s 뒤 CROSSING, 정지 해제
  f.ctx.crosswalk_in.occ_points = 0;
  double t = 60.0;
  for (; t < 61.45; t += 0.05) { f.tick(t); EXPECT_TRUE(f.ctx.crosswalk_hold); }
  f.tick(61.6);
  EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::CROSSING);
  EXPECT_FALSE(f.ctx.crosswalk_hold);
  EXPECT_DOUBLE_EQ(*f.ctx.speed_cap, 0.5);
  EXPECT_EQ(f.ctx.behavior_name, "crosswalk");
}

TEST(Tree, CrosswalkOnBentPath)
{
  // 경로가 폴리곤을 지나지 않으면 무동작
  {
    Fixture f;
    f.mission({node("B0", 0, 0), node("B1", 10, 0), node("B2", 10, -10), node("B3", 10, -20)}, 1, 3.0);
    withCrosswalk(f, 6.0);
    f.tick(100.0);
    EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::NONE);
    EXPECT_EQ(f.ctx.behavior_name, "sidewalk");
    EXPECT_FALSE(f.ctx.speed_cap.has_value());
  }
  // 횡단보도 안(x=14)에서 꺾이는 경로: 횡단보도 행동 + 접근 속도 상한
  {
    Fixture f;
    f.mission({node("B0", 0, 0), node("B1", 14, 0), node("B2", 14, -10), node("B3", 14, -20)}, 1, 3.0);
    withCrosswalk(f, 9.0);
    f.tick(100.0);
    EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::APPROACH);
    EXPECT_EQ(f.ctx.behavior_name, "crosswalk");
    ASSERT_TRUE(f.ctx.speed_cap.has_value());
    EXPECT_DOUBLE_EQ(*f.ctx.speed_cap, 0.5);
  }
  // datum 미수신이면 경로 polyline 을 못 만든다 — 새로 트리거하지 않는다
  {
    Fixture f;
    f.mission(straight(7), 2, 3.0);
    withCrosswalk(f, 10.9);
    f.ctx.map_origin_utm.reset();
    f.tick(100.0);
    EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::NONE);
    EXPECT_FALSE(f.ctx.crosswalk_hold);
  }
}

TEST(Tree, CrosswalkPolylineAtPathStart)
{
  // 목표가 첫 노드(S0)인 채 차량이 이미 지나쳐 있어도(목표 미갱신) 경로가 되돌아가지 않는다 — 정지선은 x=11 그대로
  {
    Fixture f;
    f.mission(straight(7), 0, 3.0);
    withCrosswalk(f, 8.0);
    f.tick(100.0);
    EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::APPROACH);
    ASSERT_TRUE(f.ctx.crosswalk.output().dist_to_stop.has_value());
    EXPECT_NEAR(*f.ctx.crosswalk.output().dist_to_stop, 3.0, 1e-9);
  }
  // 차량이 첫 노드보다 뒤(x=-3)면 차량 위치에서 시작 — 거리를 s=0 에 잘라 짧게 잡지 않는다
  {
    Fixture f;
    f.mission({node("S0", 6, 0), node("S1", 11, 0), node("S2", 16, 0), node("S3", 21, 0)}, 0, 3.0);
    withCrosswalk(f, -3.0);
    f.tick(100.0);
    EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::NONE) << "정지선까지 14 m (> slow_dist 6)";
    EXPECT_NEAR(*f.ctx.crosswalk.output().dist_to_stop, 14.0, 1e-9);
  }
}

TEST(Tree, CrosswalkDistanceUnaffectedByGoalAdvance)
{
  // 노드는 1.6 m 앞에서 도달 처리된다 — 목표가 다음 노드로 넘어가도 정지선(x=11)까지 거리는 그대로여야 한다.
  // 노드 위치를 0.1 m 씩 옮겨 가며(간격 2 m) 도달 직후 상황을 모두 본다.
  for (double off = 0.0; off < 2.0; off += 0.1) {
    std::vector<PathNode> v;
    for (int i = 0; i < 14; ++i) v.push_back(node("N" + std::to_string(i), off + 2.0 * i, 0.0));
    for (int cur = 1; cur < 8; ++cur) {
      const double x = v[cur - 1].x - 1.55;   // 직전 노드가 방금 도달 처리됨
      if (x < -1.5 || x > 10.6) continue;
      Fixture f;
      f.mission(v, cur, 3.0);
      withCrosswalk(f, x);
      f.tick(100.0);
      ASSERT_TRUE(f.ctx.crosswalk.output().dist_to_stop.has_value()) << "off=" << off << " cur=" << cur;
      EXPECT_NEAR(*f.ctx.crosswalk.output().dist_to_stop, 11.0 - x, 1e-6) << "off=" << off << " cur=" << cur;
      EXPECT_FALSE(f.ctx.crosswalk_hold) << "정지선 0.4 m 이상 앞에서는 서지 않는다";
    }
  }
}

TEST(Tree, StatusLossWhileCrossingHoldsAfterCrossing)
{
  // 정지선에서 출발(CROSSING)시킨 뒤 상태 수신이 끊기는 경우와 고장이 보고되는 경우
  auto crossing = [](Fixture& f) {
    f.mission(straight(7), 3, 3.0);
    withCrosswalk(f, 10.9);
    double t = 100.0;
    for (; t < 110.0 && f.ctx.crosswalk.state() != CrosswalkMonitor::State::CROSSING; t += 0.05) {
      f.ctx.self_diag.onStatus(t, 0, 26.0, 0);
      f.ctx.crosswalk_in.speed = 0.0;
      f.tick(t);
    }
    EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::CROSSING);
    f.ctx.crosswalk_in.pose = xw::Pt{13.0, 0.0};
    return t;
  };
  {
    Fixture f;
    double t = crossing(f) + 2.0;   // 마지막 상태에서 2 s (> timeout 1 s)
    EXPECT_EQ(f.tick(t), BT::NodeStatus::SUCCESS) << "차도 위에서는 멈추지 않는다";
    EXPECT_FALSE(f.ctx.hold);
    EXPECT_EQ(f.ctx.hold_deferred, "vehicle_status_stale");
    EXPECT_EQ(f.ctx.behavior_name, "crosswalk");
    f.ctx.crosswalk_in.pose = xw::Pt{17.2, 0.0};   // 폴리곤(x=16) 을 1 m 넘게 지남
    f.tick(t + 0.05);
    EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::NONE);
    EXPECT_EQ(f.tick(t + 0.10), BT::NodeStatus::FAILURE) << "건넌 뒤에는 멈춘다";
    EXPECT_TRUE(f.ctx.hold);
    EXPECT_TRUE(f.ctx.hold_deferred.empty());
    EXPECT_EQ(f.ctx.behavior_name, "HOLD:self_diagnosis:vehicle_status_stale");
  }
  {
    Fixture f;
    const double t = crossing(f);
    f.ctx.self_diag.onStatus(t, SelfDiagnosis::ERR_STEER_ENCODER, 26.0, 0);
    EXPECT_EQ(f.tick(t), BT::NodeStatus::FAILURE) << "고장은 차도 위라도 바로 정지";
    EXPECT_TRUE(f.ctx.hold);
    EXPECT_EQ(f.tick(t + 2.0), BT::NodeStatus::FAILURE) << "고장 뒤 끊겨도 정지 유지";
  }
  {
    // 정지선에서 기다리는 중(STOPPED)에 끊기면 출발하지 않는다
    Fixture f;
    f.mission(straight(7), 3, 3.0);
    withCrosswalk(f, 10.9);
    f.ctx.self_diag.onStatus(100.0, 0, 26.0, 0);
    f.tick(100.0);
    EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::STOPPED);
    for (double t = 101.1; t < 110.0; t += 0.05) EXPECT_EQ(f.tick(t), BT::NodeStatus::FAILURE);
    EXPECT_EQ(f.ctx.crosswalk.state(), CrosswalkMonitor::State::STOPPED);
    EXPECT_TRUE(f.ctx.hold);
  }
}

// 틱 비용 벤치마크: 1,000 s 분량(20 Hz × 20,000틱)의 보도 직진 + 회전 혼합. 결과는 ctest 속성과 stdout 으로.
TEST(Tree, TickCostBenchmark)
{
  Fixture f;
  f.mission(bend(90.0, -1), 1, 3.0);
  f.ctx.waypoints_published = true;
  constexpr int N = 20000;
  for (int i = 0; i < 200; ++i) f.tick(i * 0.05);   // 워밍업
  const size_t a0 = g_allocs.load();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N; ++i) {
    f.ctx.pose = Pose2D{0.01 * i, 0.0, 0.0};   // 진행 중 (정체 아님)
    f.tick(10.0 + i * 0.05);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const size_t a1 = g_allocs.load();
  const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N;
  const double allocs = static_cast<double>(a1 - a0) / N;
  std::printf("[BENCH] tick avg %.2f us, heap allocs/tick %.1f (N=%d)\n", us, allocs, N);
  ::testing::Test::RecordProperty("tick_us", std::to_string(us));
  ::testing::Test::RecordProperty("allocs_per_tick", std::to_string(allocs));
  EXPECT_EQ(f.ctx.behavior_name, "sidewalk");
  EXPECT_LT(us, 500.0) << "20 Hz 주기(50 ms)의 1 % 를 넘으면 회귀로 본다";
}

int main(int argc, char** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
