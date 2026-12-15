// 횡단보도 상태기 단위 시험 — 기하 함수, 상태 전이, 시나리오 X0~X3(계약 5절)의 단위 수준 흉내.
//
// 기본 장면: 경로 = 동쪽 직선 y=0 (x 0→30). 횡단보도 폴리곤 x∈[12,16](경로 방향 폭 4 m) × y∈[-3.5,3.5](길이 7 m).
// 진입 교차점 x=12 → 정지선 x=11 (stop_offset 1.0).
#include <gtest/gtest.h>
#include <limits>

#include <cmath>
#include <functional>

#include "scv_bt_planner/crosswalk_monitor.hpp"

using namespace scv_bt_planner;
using xw::Pt;
using S = CrosswalkMonitor::State;

namespace {

xw::Ring rect(double x0, double y0, double x1, double y1) { return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}; }

CrosswalkMonitor::Polygon xwPoly(const std::string& id = "xw1") { return {id, rect(12, -3.5, 16, 3.5)}; }

std::vector<Pt> straightPath() { return {{0, 0}, {10, 0}, {20, 0}, {30, 0}}; }

// 종전 규칙(폴리곤 점유·보행자가 비어야 출발, 차량 감시 없음) — 12-08 이전 시험은 이 설정으로 그대로 둔다.
CrosswalkMonitor::Params legacy()
{
  CrosswalkMonitor::Params p;
  p.wait_pedestrians = true;
  p.watch_vehicles = false;
  return p;
}

// 간이 주행 시뮬: hold 면 정지, 아니면 speed_cap(없으면 1.0 m/s)으로 +x 진행. 20 Hz.
struct Sim {
  CrosswalkMonitor m;
  double x = 0.0, t = 0.0;
  const double dt = 0.05;
  std::function<int(double t)> occ = [](double) { return 0; };
  std::function<std::vector<CrosswalkMonitor::Detection>(double t)> dets = [](double) {
    return std::vector<CrosswalkMonitor::Detection>{};
  };
  // 기록
  std::optional<double> stop_x, stop_t, cross_t, done_t;
  double max_stopped_s = 0.0;
  int assists = 0;
  std::vector<double> assist_t;
  bool inside_while_occupied = false;
  std::vector<S> states;

  explicit Sim(CrosswalkMonitor::Params p = legacy()) : m(p) { m.setPolygons({xwPoly()}); }

  void step()
  {
    CrosswalkMonitor::Input in;
    in.pose = Pt{x, 0.0};
    in.path = straightPath();
    const int o = occ(t);
    in.occ_points = o;
    in.detections = dets(t);
    const auto& out = m.update(t, in);
    if (states.empty() || states.back() != out.state) states.push_back(out.state);
    if (out.state == S::STOPPED && !stop_t) { stop_t = t; stop_x = x; }
    if (out.state == S::CROSSING && !cross_t) cross_t = t;
    if (cross_t && out.state == S::NONE && !done_t) done_t = t;
    if (out.assist) { ++assists; assist_t.push_back(t); }
    max_stopped_s = std::max(max_stopped_s, out.stopped_s);
    if (o > 0 && x >= 12.0 && x <= 16.0) inside_while_occupied = true;
    const double v = out.hold ? 0.0 : (out.speed_cap ? *out.speed_cap : 1.0);
    x += v * dt;
    t += dt;
  }
  void runUntil(double t_end) { while (t < t_end && x < 29.0) step(); }
};

}  // namespace

// ---------------------------------------------------------------- 기하

TEST(XwGeom, PointInRingAndDistance)
{
  const auto r = rect(0, 0, 4, 2);
  EXPECT_TRUE(xw::pointInRing({1, 1}, r));
  EXPECT_FALSE(xw::pointInRing({5, 1}, r));
  EXPECT_FALSE(xw::pointInRing({-0.1, 1}, r));
  EXPECT_NEAR(xw::distToRingBoundary({5, 1}, r), 1.0, 1e-9);
  EXPECT_NEAR(xw::distToRingBoundary({2, 1}, r), 1.0, 1e-9) << "안쪽 점도 변까지 거리";
  EXPECT_NEAR(xw::distToRingBoundary({5, 3}, r), std::hypot(1, 1), 1e-9) << "모서리 쪽은 꼭짓점까지";
  // 오목 폴리곤(L 자)
  const xw::Ring L{{0, 0}, {4, 0}, {4, 1}, {1, 1}, {1, 4}, {0, 4}};
  EXPECT_TRUE(xw::pointInRing({0.5, 3}, L));
  EXPECT_FALSE(xw::pointInRing({2, 2}, L));
}

TEST(XwGeom, ExpandedMargin)
{
  const auto r = rect(12, -3.5, 16, 3.5);
  EXPECT_TRUE(xw::inExpanded({14, 0}, r, 0.5));
  EXPECT_TRUE(xw::inExpanded({14, 3.9}, r, 0.5));
  EXPECT_FALSE(xw::inExpanded({14, 4.1}, r, 0.5));
  EXPECT_TRUE(xw::inExpanded({14, 5.4}, r, 2.0));
  EXPECT_FALSE(xw::inExpanded({14, 5.6}, r, 2.0));
  // 모서리는 둥글게(Minkowski): (16.4,3.9) 는 꼭짓점에서 0.566 m
  EXPECT_FALSE(xw::inExpanded({16.4, 3.9}, r, 0.5));
  EXPECT_TRUE(xw::inExpanded({16.3, 3.8}, r, 0.5));
}

TEST(XwGeom, CrossingsStraightThrough)
{
  const auto cs = xw::crossings(straightPath(), rect(12, -3.5, 16, 3.5));
  ASSERT_EQ(cs.size(), 2u);
  EXPECT_TRUE(cs[0].entry);
  EXPECT_NEAR(cs[0].s, 12.0, 1e-9);
  EXPECT_NEAR(cs[0].p.x, 12.0, 1e-9);
  EXPECT_NEAR(cs[0].dir.x, 1.0, 1e-9);
  EXPECT_FALSE(cs[1].entry);
  EXPECT_NEAR(cs[1].s, 16.0, 1e-9);
}

TEST(XwGeom, CrossingsStartInsideAndVertex)
{
  // 시작점이 안: entry=0 이 첫 원소
  const auto in = xw::crossings({{14, 0}, {20, 0}}, rect(12, -3.5, 16, 3.5));
  ASSERT_EQ(in.size(), 2u);
  EXPECT_TRUE(in[0].entry);
  EXPECT_DOUBLE_EQ(in[0].s, 0.0);
  EXPECT_FALSE(in[1].entry);
  EXPECT_NEAR(in[1].s, 2.0, 1e-9);
  // 경로 꼭짓점이 폴리곤 변 위(x=12)에 있어도 진입 한 번
  const auto v = xw::crossings({{0, 0}, {12, 0}, {20, 0}}, rect(12, -3.5, 16, 3.5));
  ASSERT_EQ(v.size(), 2u);
  EXPECT_TRUE(v[0].entry);
  EXPECT_NEAR(v[0].s, 12.0, 1e-6);
  // 모서리를 스치기만(꼭짓점 접촉) 하면 진입 없음
  const auto g = xw::crossings({{10, -1.5}, {14, -5.5}}, rect(12, -3.5, 16, 3.5));
  bool any_entry = false;
  for (const auto& c : g) any_entry |= c.entry;
  EXPECT_FALSE(any_entry) << "(12,-3.5) 꼭짓점을 지나는 대각선은 바깥";
  // 비스듬한 경로: 다각 폴리라인
  const auto d = xw::crossings({{0, -6}, {14, 0}, {14, 10}}, rect(12, -3.5, 16, 3.5));
  ASSERT_EQ(d.size(), 2u);
  EXPECT_TRUE(d[0].entry);
  EXPECT_FALSE(d[1].entry);
  EXPECT_NEAR(d[1].p.y, 3.5, 1e-9);
}

TEST(XwGeom, ProjectS)
{
  EXPECT_FALSE(xw::projectS({0, 0}, {{1, 1}}).has_value());
  EXPECT_NEAR(*xw::projectS({5, 0.3}, straightPath()), 5.0, 1e-9);
  EXPECT_NEAR(*xw::projectS({-3, 0}, straightPath()), 0.0, 1e-9) << "시작 전은 0 으로 자른다";
  EXPECT_NEAR(*xw::projectS({12, -1}, {{0, 0}, {10, 0}, {10, 10}}), 10.0, 1e-9);
}

TEST(XwGeom, ParseDetectionText)
{
  std::string c, i;
  ASSERT_TRUE(xw::parseDetectionText("Pedestrian 12", &c, &i));
  EXPECT_EQ(c, "Pedestrian");
  EXPECT_EQ(i, "12");
  ASSERT_TRUE(xw::parseDetectionText("Traffic Cone 3 ", &c, &i));
  EXPECT_EQ(c, "Traffic Cone");
  EXPECT_EQ(i, "3");
  EXPECT_FALSE(xw::parseDetectionText("Pedestrian", &c, &i));
  EXPECT_FALSE(xw::parseDetectionText("   ", &c, &i));
  EXPECT_TRUE(xw::classMatches("pedestrian", {"Pedestrian", "Cyclist"}));
  EXPECT_TRUE(xw::classMatches("CYCLIST", {"Pedestrian", "Cyclist"}));
  EXPECT_FALSE(xw::classMatches("Car", {"Pedestrian", "Cyclist"}));
}

// ---------------------------------------------------------------- 상태기

TEST(Xw, InactiveWithoutPolygonsOrDisabled)
{
  CrosswalkMonitor m(legacy());
  EXPECT_FALSE(m.active());
  CrosswalkMonitor::Input in;
  in.pose = Pt{10.8, 0};
  in.path = straightPath();
  EXPECT_EQ(m.update(0.0, in).state, S::NONE);
  EXPECT_FALSE(m.output().hold);
  CrosswalkMonitor::Params p = legacy();
  p.enable = false;
  CrosswalkMonitor d(p);
  d.setPolygons({xwPoly()});
  EXPECT_FALSE(d.active());
  EXPECT_FALSE(d.update(0.0, in).hold);
}

TEST(Xw, X0_NoPedestrianStopsAtLineThenCrosses)
{
  Sim s;
  s.runUntil(60.0);
  ASSERT_TRUE(s.stop_x.has_value());
  EXPECT_NEAR(*s.stop_x, 11.0, 0.5) << "정지선(x=11) ±0.5 m";
  EXPECT_LE(*s.stop_x, 11.0 + 1e-9) << "정지선을 넘기 전에 선다";
  ASSERT_TRUE(s.cross_t.has_value());
  EXPECT_GE(*s.cross_t - *s.stop_t, 2.0 - 1e-9) << "min_stop_s 2.0";
  ASSERT_TRUE(s.done_t.has_value()) << "폴리곤 이탈 후 NONE";
  EXPECT_GE(s.x, 29.0) << "도달";
  EXPECT_EQ(s.assists, 0);
  const std::vector<S> expect{S::NONE, S::APPROACH, S::STOPPED, S::CROSSING, S::NONE};
  EXPECT_EQ(s.states, expect) << "재트리거 없음(같은 폴리곤)";
}

TEST(Xw, ApproachStartsAtSlowDistAndCapsSpeed)
{
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.occ_points = 0;
  in.pose = Pt{4.9, 0};   // 정지선까지 6.1
  EXPECT_EQ(m.update(0.0, in).state, S::NONE);
  EXPECT_NEAR(*m.output().dist_to_stop, 6.1, 1e-9);
  EXPECT_FALSE(m.output().speed_cap.has_value());
  in.pose = Pt{5.1, 0};
  EXPECT_EQ(m.update(0.05, in).state, S::APPROACH);
  EXPECT_DOUBLE_EQ(*m.output().speed_cap, 0.5);
  EXPECT_EQ(m.output().poly_id, "xw1");
  ASSERT_EQ(m.output().log.size(), 1u);
  EXPECT_NE(m.output().log[0].find("NONE -> APPROACH"), std::string::npos);
  in.pose = Pt{10.75, 0};
  EXPECT_EQ(m.update(0.1, in).state, S::STOPPED);
  EXPECT_TRUE(m.output().hold);
  ASSERT_TRUE(m.output().speed_cap.has_value()) << "정지 중에도 출발 속도 상한 유지";
  EXPECT_DOUBLE_EQ(*m.output().speed_cap, 0.5);
}

TEST(Xw, BeyondLookaheadIgnored)
{
  CrosswalkMonitor::Params p = legacy();
  p.slow_dist_m = 100.0;   // 거리 조건은 열고 lookahead 만 본다
  CrosswalkMonitor m(p);
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = {{-20, 0}, {0, 0}, {20, 0}};
  in.pose = Pt{-4, 0};   // 진입(12)까지 16 m > lookahead 15
  EXPECT_EQ(m.update(0.0, in).state, S::NONE);
  in.pose = Pt{-2.9, 0};
  EXPECT_EQ(m.update(0.05, in).state, S::APPROACH);
}

TEST(Xw, PassedStopLineGoesStraightToStopped)
{
  // 정지선(11) 과 진입(12) 사이에서 시작 — 한 틱에 NONE→APPROACH→STOPPED
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{11.6, 0};
  in.occ_points = 0;
  in.speed = 0.0;   // 속도를 알면 폴백 로그 없음
  const auto& o = m.update(0.0, in);
  EXPECT_EQ(o.state, S::STOPPED);
  EXPECT_TRUE(o.hold);
  EXPECT_EQ(o.log.size(), 2u);
  EXPECT_LT(*o.dist_to_stop, 0.0);
}

TEST(Xw, VehicleAlreadyInsideNeverTriggers)
{
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{13.0, 0};
  in.occ_points = 50;
  EXPECT_EQ(m.update(0.0, in).state, S::NONE);
  EXPECT_FALSE(m.output().hold) << "횡단보도 위에서 새로 세우지 않는다";
}

TEST(Xw, X1_PedestrianCrossingDuringApproach)
{
  // 보행자가 t=10..20 s 동안 폴리곤 안(점유 20). 차량은 t≈16.4 s 에 정지선 도달(접근 중 이미 건너는 중).
  Sim s;
  s.occ = [](double t) { return (t >= 10.0 && t < 20.0) ? 20 : 0; };
  s.runUntil(60.0);
  EXPECT_FALSE(s.inside_while_occupied) << "보행자가 안에 있는 동안 차량은 폴리곤 밖";
  ASSERT_TRUE(s.cross_t.has_value());
  EXPECT_GE(*s.cross_t, 20.0 + 1.5 - 1e-9) << "보행자 이탈 후 clear_hold 1.5 s 뒤 출발";
  EXPECT_GE(s.x, 29.0);
}

TEST(Xw, X2_LongOccupancyAssistsButNeverCreeps)
{
  // 보행자가 정지(t≈16.4) 전후로 횡단보도에 머묾(t=10..65, 점유 30). wait_timeout 30 → assist, repeat 15 s.
  Sim s;
  s.occ = [](double t) { return (t >= 10.0 && t < 65.0) ? 30 : 0; };
  s.runUntil(120.0);
  ASSERT_TRUE(s.stop_t.has_value());
  EXPECT_FALSE(s.inside_while_occupied) << "진입 없음";
  ASSERT_GE(s.assists, 2);
  EXPECT_NEAR(s.assist_t[0] - *s.stop_t, 30.0, 0.06) << "wait_timeout 30 s 에 1회";
  EXPECT_NEAR(s.assist_t[1] - s.assist_t[0], 15.0, 0.06) << "이후 assist_repeat 15 s 마다";
  ASSERT_TRUE(s.cross_t.has_value());
  EXPECT_GE(*s.cross_t, 65.0 + 1.5 - 1e-9) << "떠나면 통과";
  EXPECT_GE(s.x, 29.0);
}

TEST(Xw, X3_SidewalkPedestrianDetectionToggle)
{
  // 보행자가 폴리곤 북쪽 변(y=3.5)에서 1.5 m 떨어진 보도에 서 있다: occupancy_margin 0.5 밖, approach_margin 2.0 안.
  const CrosswalkMonitor::Detection ped{"Pedestrian 7", Pt{14.0, 5.0}};
  auto run = [&](bool use_det) {
    CrosswalkMonitor::Params p = legacy();
    p.use_detections = use_det;
    Sim s(p);
    // 점유는 확장 영역 계수로 센다 — 보도 보행자는 세지 않아야 한다
    s.occ = [&](double) { return s.m.watchPolygon() ? s.m.countOccupancy({ped.p}, Pt{s.x, 0}) : 0; };
    s.dets = [&](double t) { return t < 50.0 ? std::vector<CrosswalkMonitor::Detection>{ped}
                                             : std::vector<CrosswalkMonitor::Detection>{}; };
    s.runUntil(80.0);
    return s;
  };
  const Sim on = run(true);
  const Sim off = run(false);
  ASSERT_TRUE(on.cross_t && off.cross_t);
  EXPECT_LT(*off.cross_t - *off.stop_t, 4.0) << "검출 끄면 점유만 보고 통과(2 s 정지 후)";
  EXPECT_GE(*on.cross_t, 50.0 + 1.5 - 1e-9) << "검출 켜면 보행자가 떠날 때까지 대기";
  EXPECT_GE(on.assists, 1) << "정지 30 s 뒤 assist";
  EXPECT_EQ(off.assists, 0);
}

TEST(Xw, DetectionPedsReportedOnlyInsideApproachArea)
{
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{10.8, 0};
  in.occ_points = 0;
  in.detections = {{"Pedestrian 1", Pt{14, 5.0}}, {"Pedestrian 2", Pt{14, 6.0}}, {"Cyclist 3", Pt{18, 0}}};
  const auto& o = m.update(0.0, in);
  ASSERT_EQ(o.state, S::STOPPED);
  ASSERT_EQ(o.peds.size(), 2u);
  EXPECT_EQ(o.peds[0], "Pedestrian 1");
  EXPECT_EQ(o.peds[1], "Cyclist 3");
}

TEST(Xw, UnknownOccupancyIsNotClear)
{
  Sim s;
  s.occ = [](double t) { return t < 30.0 ? -1 : 0; };   // 점유 소스 미상(오래됨) — 비어 있다고 보지 않는다
  s.runUntil(80.0);
  ASSERT_TRUE(s.cross_t.has_value());
  EXPECT_GE(*s.cross_t, 30.0 + 1.5 - 1e-9);
  EXPECT_FALSE(s.inside_while_occupied);
}

TEST(Xw, ClearMustBeContinuous)
{
  // 잠깐씩(1 s) 비는 점유는 clear_hold 1.5 s 를 못 채운다
  Sim s;
  s.occ = [](double t) {
    if (t >= 30.0) return 0;
    return (std::fmod(t, 2.0) < 1.0) ? 0 : 10;
  };
  s.runUntil(80.0);
  ASSERT_TRUE(s.cross_t.has_value());
  EXPECT_GE(*s.cross_t, 30.0);
}

TEST(Xw, MinPointsThreshold)
{
  CrosswalkMonitor::Params p = legacy();
  p.occupancy_min_points = 3;
  Sim s(p);
  s.occ = [](double) { return 2; };   // 잡음 2 점은 비어 있음
  s.runUntil(60.0);
  ASSERT_TRUE(s.cross_t.has_value());
  EXPECT_LT(*s.cross_t - *s.stop_t, 3.0);
}

TEST(Xw, CountOccupancyMarginAndSelf)
{
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  EXPECT_EQ(m.countOccupancy({{14, 0}}, std::nullopt), 0) << "watch 폴리곤 없으면 0";
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{10.9, 0};
  in.occ_points = 0;
  m.update(0.0, in);
  ASSERT_NE(m.watchPolygon(), nullptr);
  const std::vector<Pt> pts{{14, 0}, {14, 3.9}, {14, 4.1}, {11.6, 0}, {20, 0}};
  EXPECT_EQ(m.countOccupancy(pts, std::nullopt), 3) << "안 + 0.5 m 안(3.9) + 차량 앞(11.6, 진입선 0.4 m 앞)";
  EXPECT_EQ(m.countOccupancy(pts, Pt{10.9, 0}), 2) << "차량 반경 0.8 안(11.6) 제외";
  EXPECT_TRUE(m.inOccupancyArea({14, 3.9}));
  EXPECT_FALSE(m.inOccupancyArea({14, 4.1}));
  EXPECT_TRUE(m.inApproachArea({14, 5.4}));
}

TEST(Xw, PathResetAllowsRetrigger)
{
  Sim s;
  s.runUntil(60.0);
  ASSERT_TRUE(s.done_t.has_value());
  // 같은 경로로 되돌아와도(재합류 등) 같은 폴리곤은 다시 세우지 않는다
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{10.8, 0};
  in.occ_points = 0;
  EXPECT_EQ(s.m.update(100.0, in).state, S::NONE) << "재트리거 금지";
  s.m.resetPath();
  EXPECT_EQ(s.m.update(100.05, in).state, S::STOPPED) << "경로 갱신 뒤엔 다시 동작";
}

TEST(Xw, PolygonRemovedWhileStoppedReleases)
{
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{10.9, 0};
  in.occ_points = 99;
  ASSERT_EQ(m.update(0.0, in).state, S::STOPPED);
  m.setPolygons({xwPoly("other")});   // 다른 id 로 교체 — 추적 대상 사라짐
  EXPECT_EQ(m.state(), S::NONE);
  m.setPolygons({});
  EXPECT_FALSE(m.active());
  EXPECT_FALSE(m.update(0.05, in).hold);
}

TEST(Xw, TwoPolygonsNearestFirstEachOnce)
{
  CrosswalkMonitor m(legacy());
  m.setPolygons({{"far", rect(22, -3.5, 24, 3.5)}, {"near", rect(12, -3.5, 16, 3.5)}});
  Sim s;
  s.m = m;
  s.runUntil(120.0);
  // NONE→APPROACH→STOPPED→CROSSING→NONE 가 두 번
  int stops = 0;
  for (auto st : s.states) stops += (st == S::STOPPED);
  EXPECT_EQ(stops, 2);
  EXPECT_GE(s.x, 29.0);
}

TEST(Xw, CrossingExitByPathWhenNeverInside)
{
  // 폴리곤 모서리를 경로가 살짝 지나고 차량 중심은 옆으로 비껴 안에 안 들어가도 진출 기준점으로 NONE 복귀
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.occ_points = 0;
  in.pose = Pt{10.9, 0};
  double t = 0.0;
  ASSERT_EQ(m.update(t, in).state, S::STOPPED);
  for (; t < 4.0; t += 0.05) m.update(t, in);
  ASSERT_EQ(m.state(), S::CROSSING);
  in.pose = Pt{16.5, 4.0};   // 폴리곤 밖(y>3.5), 진출점(16,0) 지나 0.5 m
  m.update(t, in);
  EXPECT_EQ(m.state(), S::CROSSING);
  in.pose = Pt{17.1, 4.0};
  m.update(t + 0.05, in);
  EXPECT_EQ(m.state(), S::NONE);
}

TEST(Xw, CoverageAndRange)
{
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  EXPECT_DOUBLE_EQ(m.watchCoverage([](const Pt&) { return false; }), 1.0) << "watch 없으면 1";
  EXPECT_DOUBLE_EQ(m.watchMaxRange({0, 0}), 0.0);
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{10.9, 0};
  in.occ_points = 0;
  m.update(0.0, in);
  ASSERT_NE(m.watchPolygon(), nullptr);
  EXPECT_DOUBLE_EQ(m.watchCoverage([](const Pt&) { return true; }), 1.0);
  // 격자가 y<=0 만 덮는다(먼 쪽 절반 밖) → 약 0.5
  const double half = m.watchCoverage([](const Pt& p) { return p.y <= 0.0; });
  EXPECT_NEAR(half, 0.5, 0.03);
  // 격자 x<=15 (폴리곤 먼 쪽 1 m + margin 밖) → 0.9 미만
  const double c15 = m.watchCoverage([](const Pt& p) { return p.x <= 15.0; });
  EXPECT_LT(c15, 0.9);
  EXPECT_GT(c15, 0.6);
  // 최원점: (10.9,0) 에서 꼭짓점 (16,±3.5) 까지 + margin 0.5
  EXPECT_NEAR(m.watchMaxRange({10.9, 0}), std::hypot(5.1, 3.5) + 0.5, 1e-9);
}

TEST(Xw, UnknownReasonInJsonAndAssist)
{
  CrosswalkMonitor::Params p = legacy();
  p.wait_timeout_s = 5.0;
  CrosswalkMonitor m(p);
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{10.9, 0};
  in.occ_points = -1;
  in.occ_unknown = "coverage 0.62";
  bool assisted = false;
  for (double t = 0.0; t < 6.0; t += 0.05) {
    const auto& o = m.update(t, in);
    EXPECT_TRUE(o.hold) << "미상은 비어 있지 않음 — 출발 안 함";
    if (o.assist) {
      assisted = true;
      EXPECT_NE(o.assist_msg.find("occ=unknown: coverage 0.62"), std::string::npos) << o.assist_msg;
    }
  }
  EXPECT_TRUE(assisted) << "무한 대기 대신 assist 로 사유를 알린다";
  EXPECT_NE(m.toJson().find("\"occ_unknown\":\"coverage 0.62\""), std::string::npos) << m.toJson();
  in.occ_points = 0;
  in.occ_unknown.clear();
  m.update(6.0, in);
  EXPECT_NE(m.toJson().find("\"occ_unknown\":null"), std::string::npos) << m.toJson();
}

TEST(Xw, MinStopCountsFromPhysicalStandstill)
{
  // 정지 명령 뒤 1 s 동안 감속(0.3 m/s) — min_stop 2 s 는 |v|<0.05 가 된 t=1.0 부터
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{10.9, 0};
  in.occ_points = 0;
  std::optional<double> cross_t;
  for (double t = 0.0; t < 6.0 && !cross_t; t += 0.05) {
    in.speed = t < 1.0 - 1e-9 ? 0.3 : 0.01;
    const auto& o = m.update(t, in);
    if (o.state == S::CROSSING) cross_t = t;
  }
  ASSERT_TRUE(cross_t.has_value());
  EXPECT_NEAR(*cross_t, 3.0, 0.051) << "물리 정지(t=1) + min_stop 2 s";
  EXPECT_NE(m.output().log.back().find("still 2.0 s"), std::string::npos) << m.output().log.back();
}

TEST(Xw, MinStopFallsBackToCommandTimeWithoutSpeed)
{
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{10.9, 0};
  in.occ_points = 0;   // speed 미설정 = 미상
  const auto& o0 = m.update(0.0, in);
  ASSERT_EQ(o0.state, S::STOPPED);
  bool logged = false;
  for (const auto& l : o0.log) logged |= l.find("speed unknown") != std::string::npos;
  EXPECT_TRUE(logged) << "폴백은 로그로 남긴다";
  std::optional<double> cross_t;
  for (double t = 0.05; t < 6.0 && !cross_t; t += 0.05) {
    const auto& o = m.update(t, in);
    EXPECT_TRUE(o.log.empty() || o.state == S::CROSSING) << "폴백 로그는 1회";
    if (o.state == S::CROSSING) cross_t = t;
  }
  ASSERT_TRUE(cross_t.has_value());
  EXPECT_NEAR(*cross_t, 2.0, 0.051) << "명령 시점부터 2 s";
  // 계속 움직이면(정지 안 됨) 출발하지 않는다
  CrosswalkMonitor k(legacy());
  k.setPolygons({xwPoly()});
  in.speed = 0.2;
  for (double t = 0.0; t < 10.0; t += 0.05) EXPECT_NE(k.update(t, in).state, S::CROSSING);
}

TEST(Xw, JsonFields)
{
  CrosswalkMonitor m(legacy());
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.path = straightPath();
  in.pose = Pt{10.9, 0};
  in.occ_points = 4;
  in.detections = {{"Pedestrian 5", Pt{14, 0}}};
  m.update(0.0, in);
  m.update(1.25, in);
  const std::string j = m.toJson();
  EXPECT_NE(j.find("\"state\":\"STOPPED\""), std::string::npos) << j;
  EXPECT_NE(j.find("\"poly_id\":\"xw1\""), std::string::npos) << j;
  EXPECT_NE(j.find("\"occ_points\":4"), std::string::npos) << j;
  EXPECT_NE(j.find("\"peds\":[\"Pedestrian 5\"]"), std::string::npos) << j;
  EXPECT_NE(j.find("\"stopped_s\":1.25"), std::string::npos) << j;
  EXPECT_NE(j.find("\"dist_to_stop\":0.1"), std::string::npos) << j;
}

// 국소 지면 높이 필터: 연석(0.17 m 단차)·지면 잡음은 빠지고, 보행자 기둥은 남는다. 경사 지면도 칸 단위로 흡수.
TEST(XwGeom, AboveLocalGroundDropsCurbKeepsPedestrian)
{
  using scv_bt_planner::xw::Pt3;
  std::vector<Pt3> pts;
  for (double x = 0.0; x <= 6.0; x += 0.1) {
    for (double y = -3.0; y <= 3.0; y += 0.1) {
      const double ground = (std::fabs(y) > 2.0) ? -0.17 : 0.0;   // 횡단보도(고원식) 옆 차도는 0.17 m 낮다
      pts.push_back({x, y, ground + 0.005 * std::sin(13 * x + 7 * y)});   // 잡음 ±5 mm
    }
  }
  const size_t n_ground = pts.size();
  for (int k = 1; k <= 17; ++k) pts.push_back({3.0, 0.0, 0.1 * k});   // 보행자 기둥 0.1..1.7 m
  auto out = scv_bt_planner::xw::aboveLocalGround(pts, 0.5, 0.3, 2.2);
  ASSERT_FALSE(out.empty());
  for (const auto& p : out) {
    EXPECT_NEAR(p.x, 3.0, 1e-9);
    EXPECT_NEAR(p.y, 0.0, 1e-9);
  }
  EXPECT_EQ(out.size(), 15u);   // 0.3..1.7
  // 10 % 경사 지면만 있으면 아무것도 남지 않는다
  std::vector<Pt3> slope;
  for (double x = 0.0; x <= 8.0; x += 0.1) slope.push_back({x, 0.0, 0.1 * x});
  EXPECT_TRUE(scv_bt_planner::xw::aboveLocalGround(slope, 0.5, 0.3, 2.2).empty());
  // 필터 끔: 그대로
  EXPECT_EQ(scv_bt_planner::xw::aboveLocalGround(pts, 0.5, 0.0, 2.2).size(), pts.size());
  (void)n_ground;
}

// 11-28: 비전 주 판정 — 카메라 시야 부채꼴(센서 프레임 x 전방) 안 라이다 점유는 세지 않는다
TEST(XwGeom, InFovWedge)
{
  using scv_bt_planner::xw::Pt;
  using scv_bt_planner::xw::inFov;
  const double hf = 40.0 * M_PI / 180.0;   // 전체 80°
  EXPECT_TRUE(inFov(Pt{5.0, 0.0}, hf, 0.5, 15.0));
  EXPECT_TRUE(inFov(Pt{5.0, 4.0}, hf, 0.5, 15.0));     // 38.7°
  EXPECT_FALSE(inFov(Pt{5.0, 4.5}, hf, 0.5, 15.0));    // 42.0° — 시야 밖 → 라이다 백업
  EXPECT_FALSE(inFov(Pt{-3.0, 0.0}, hf, 0.5, 15.0));   // 뒤
  EXPECT_FALSE(inFov(Pt{0.3, 0.0}, hf, 0.5, 15.0));    // 너무 가까움
  EXPECT_FALSE(inFov(Pt{16.0, 0.0}, hf, 0.5, 15.0));   // 너무 멂
  EXPECT_FALSE(inFov(Pt{0.0, 0.0}, hf, 0.0, 15.0));    // 원점
}

// ---------------------------------------------------------------- 차량 감시(12-08: 인도 → 횡단보도 → 인도)
// 차도 = 폴리곤 x∈[12,16] 을 y 방향으로 늘린 띠. 차는 x=14 차로를 y 방향으로 달린다(길이 4.4, 폭 1.8).
namespace {

struct Obj {
  std::function<std::optional<Pt>(double t)> center;   // nullopt = 없음
  double len_x = 1.8, len_y = 4.4;
  std::function<double(double t)> len_y_fn;   // 있으면 len_y 대신(보이는 범위가 변하는 물체)
};

std::vector<Pt> footprint(const Pt& c, double lx, double ly)
{
  std::vector<Pt> v;
  for (double x = -lx / 2; x <= lx / 2 + 1e-9; x += 0.2) {
    for (double y = -ly / 2; y <= ly / 2 + 1e-9; y += 0.2) v.push_back({c.x + x, c.y + y});
  }
  return v;
}

// 기본 설정(차량 감시 켬, 보행자는 출발 조건 아님)으로 도는 주행 시뮬. 점군 10 Hz.
struct RoadSim {
  CrosswalkMonitor m;
  double x = 0.0, t = 0.0;
  const double dt = 0.05;
  std::vector<Obj> objs;
  bool road_known = true;
  std::function<int(double)> signal;
  int occ = 0;
  std::vector<CrosswalkMonitor::Detection> dets;
  CrosswalkMonitor::Input in;
  std::optional<double> stop_t, cross_t, done_t, yield_t, resume_t;
  double yield_x0 = 0.0, yield_x1 = 0.0;
  int assists = 0, step_n = 0;
  bool was_yield = false;

  explicit RoadSim(CrosswalkMonitor::Params p = {}) : m(p) { m.setPolygons({xwPoly()}); }

  void step()
  {
    in.pose = Pt{x, 0.0};
    in.path = straightPath();
    in.occ_points = occ;
    in.detections = dets;
    in.signal = signal ? signal(t) : 0;
    if (!road_known) {
      in.road_t = -1.0;
      in.road_unknown = "test";
    } else if (step_n % 2 == 0) {
      in.road_pts.clear();
      for (const auto& o : objs) {
        if (const auto c = o.center(t)) {
          const auto f = footprint(*c, o.len_x, o.len_y_fn ? o.len_y_fn(t) : o.len_y);
          in.road_pts.insert(in.road_pts.end(), f.begin(), f.end());
        }
      }
      in.road_t = t;
    }
    const auto& out = m.update(t, in);
    if (out.state == S::STOPPED && !stop_t) stop_t = t;
    if (out.state == S::CROSSING && !cross_t) cross_t = t;
    if (cross_t && out.state == S::NONE && !done_t) done_t = t;
    if (out.yield && !yield_t) { yield_t = t; yield_x0 = x; }
    if (out.yield) { yield_x1 = x; EXPECT_TRUE(out.hold); }
    if (was_yield && !out.yield && !resume_t) resume_t = t;
    was_yield = out.yield;
    if (out.assist) ++assists;
    const double v = out.hold ? 0.0 : (out.speed_cap ? *out.speed_cap : 1.0);
    in.speed = v;
    x += v * dt;
    t += dt;
    ++step_n;
  }
  void runUntil(double t_end) { while (t < t_end && x < 29.0) step(); }
  // 차량이 x_at 에 닿는 순간 (cx, y0) 에서 -y 로 speed 로 달리는 차를 넣는다
  void addCarWhenAt(double x_at, double cx, double y0, double speed)
  {
    while (x < x_at && t < 200.0) step();
    const double t0 = t;
    objs.push_back({[=](double tt) { return std::optional<Pt>(Pt{cx, y0 - speed * (tt - t0)}); }});
  }
};

}  // namespace

TEST(XwCar, EmptyRoadStopsMinTimeThenCrosses)
{
  RoadSim s;
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  EXPECT_FALSE(s.yield_t.has_value());
  EXPECT_GE(s.x, 29.0);
}

TEST(XwCar, PedestriansOnCrosswalkDoNotGateDeparture)
{
  RoadSim s;
  s.occ = 60;                                              // 폴리곤 점유 가득
  s.dets = {{"Pedestrian 1", Pt{14, 1.0}}, {"Pedestrian 2", Pt{13, -1.0}}};
  // 보행자 둘: 횡단보도를 따라(x 방향) 걷는다 — 도로 방향(y) 속도는 0
  s.objs.push_back({[](double t) { return std::optional<Pt>(Pt{12.5 + std::fmod(0.3 * t, 3.0), 1.0}); }, 0.4, 0.4});
  s.objs.push_back({[](double t) { return std::optional<Pt>(Pt{15.5 - std::fmod(0.3 * t, 3.0), -1.0}); }, 0.4, 0.4});
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2) << "보행자는 출발을 막지 않는다";
  EXPECT_FALSE(s.yield_t.has_value()) << "걷는 보행자는 차량이 아니다";
}

TEST(XwCar, ApproachingCarHoldsAtStopLineUntilPassed)
{
  RoadSim s;
  // 정지선 도착은 t≈17. 차는 t=15 부터 y=-24 에서 +y 로 2 m/s — 횡단보도(y∈[-3.5,3.5])를 t≈25~31 에 지난다
  s.objs.push_back({[](double t) { return t >= 15.0 ? std::optional<Pt>(Pt{14, -24.0 + 2.0 * (t - 15.0)}) : std::nullopt; }});
  s.runUntil(120.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  const double t_rear_clear = 15.0 + (24.0 + 3.5 + 1.0 + 2.2) / 2.0;   // 뒷면이 횡단 띠(±4.5)를 벗어나는 시각
  EXPECT_GE(*s.cross_t, t_rear_clear) << "차가 다 지나간 뒤 출발";
  EXPECT_LE(*s.cross_t, t_rear_clear + 3.0) << "지나가면 곧 출발(clear_hold 1.5 s)";
}

TEST(XwCar, CarThatStopsToYieldReleasesDeparture)
{
  RoadSim s;
  // 접근하다가 y=-8 에서 멈추는 차(양보) — 멈춘 뒤에는 출발을 막지 않는다
  s.objs.push_back({[](double t) {
    if (t < 15.0) return std::optional<Pt>();
    return std::optional<Pt>(Pt{14, std::min(-8.0, -24.0 + 4.0 * (t - 15.0))});
  }});
  s.runUntil(120.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_GE(*s.cross_t, 19.0) << "차가 멈춘(t=19) 뒤";
  EXPECT_LE(*s.cross_t, 19.0 + 3.5);
}

TEST(XwCar, ParkedCarNeverBlocks)
{
  RoadSim s;
  s.objs.push_back({[](double) { return std::optional<Pt>(Pt{14, -8.0}); }});
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  EXPECT_FALSE(s.yield_t.has_value());
}

TEST(XwCar, CarAppearingWhileCrossingMakesVehicleStopAndResume)
{
  CrosswalkMonitor::Params p0;
  p0.cross_yield_predict = false;   // 종전 규칙(접근 차량이면 무조건 정지) — 충돌 예상 판정은 XwCarPredict
  RoadSim s(p0);
  // 건너기 시작(t≈19) 뒤 t=22 에 y=+27 에서 -y 로 6 m/s 접근 — 반대 방향 차로
  s.objs.push_back({[](double t) { return t >= 22.0 ? std::optional<Pt>(Pt{15, 27.0 - 6.0 * (t - 22.0)}) : std::nullopt; }});
  s.runUntil(120.0);
  ASSERT_TRUE(s.cross_t && s.done_t);
  ASSERT_TRUE(s.yield_t.has_value()) << "건너는 중 정지";
  EXPECT_LE(*s.yield_t, 22.0 + 0.8) << "차가 보인 뒤 0.8 s 안에 정지 명령";
  EXPECT_DOUBLE_EQ(s.yield_x0, s.yield_x1) << "양보 중에는 움직이지 않는다";
  ASSERT_TRUE(s.resume_t.has_value());
  const double t_rear_clear = 22.0 + (27.0 + 3.5 + 1.0 + 2.2) / 6.0;
  EXPECT_GE(*s.resume_t, t_rear_clear);
  EXPECT_LE(*s.resume_t, t_rear_clear + 3.0);
  EXPECT_GE(s.x, 29.0);
}

TEST(XwCar, UnknownRoadHoldsAtLineAndAssists)
{
  RoadSim s;
  s.road_known = false;
  s.runUntil(70.0);
  ASSERT_TRUE(s.stop_t.has_value());
  EXPECT_FALSE(s.cross_t.has_value()) << "차도 입력 미상이면 출발하지 않는다";
  EXPECT_GE(s.assists, 1);
  EXPECT_NE(s.m.toJson().find("\"road\":\"unknown: test\""), std::string::npos) << s.m.toJson();
}

TEST(XwCar, JsonCarsAndYield)
{
  CrosswalkMonitor::Params p0;
  p0.cross_yield_predict = false;   // 종전 규칙(접근 차량이면 무조건 정지) — 충돌 예상 판정은 XwCarPredict
  RoadSim s(p0);
  s.objs.push_back({[](double t) { return t >= 22.0 ? std::optional<Pt>(Pt{15, 27.0 - 6.0 * (t - 22.0)}) : std::nullopt; }});
  s.runUntil(23.5);
  const std::string j = s.m.toJson();
  EXPECT_NE(j.find("\"yield\":true"), std::string::npos) << j;
  EXPECT_NE(j.find("\"speed\":-6.0"), std::string::npos) << j;
  EXPECT_NE(j.find("\"road\":\"ok\""), std::string::npos) << j;
}

TEST(XwCar, ParkedCarWithChangingVisibleExtentIsNotMotion)
{
  RoadSim s;
  // 서 있는 차(y∈[-9.2,-4.8])의 보이는 범위가 변한다: 먼 끝은 고정, 가까운 끝이 -7.2 ↔ -4.8 로 1초 주기 왕복(4.8 m/s)
  auto near_edge = [](double t) { const double ph = std::fmod(t, 1.0); return -7.2 + 2.4 * (ph < 0.5 ? ph * 2.0 : 2.0 - ph * 2.0); };
  Obj o;
  o.center = [near_edge](double t) { return std::optional<Pt>(Pt{14, 0.5 * (near_edge(t) - 9.2)}); };
  o.len_y_fn = [near_edge](double t) { return near_edge(t) + 9.2; };
  s.objs.push_back(o);
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  EXPECT_FALSE(s.yield_t.has_value());
}

// ---------------------------------------------------------------- 건너는 중 충돌 예상(12-08 세분화)
// 차도 u = x - 12. 차량 반경 0.8, 차 폭 1.8(가정 폭 2.0).
TEST(XwCarPredict, CarAheadInFarLaneWithTimeConflictStopsBeforeLane)
{
  RoadSim s;
  s.addCarWhenAt(12.0, 15.5, 27.0, 6.0);   // 차로 x∈[14.5,16.5], 4 s 뒤 도착 — 차량은 그 차로까지 3 s, 벗어나는 데 11 s
  const double t0 = s.t;
  s.runUntil(120.0);
  ASSERT_TRUE(s.yield_t.has_value());
  EXPECT_LE(*s.yield_t, t0 + 0.8);
  EXPECT_LE(s.yield_x1 + 0.8, 14.5 - 0.2) << "차체 앞끝이 차로에 닿기 전에 선다";
  EXPECT_DOUBLE_EQ(s.yield_x0, s.yield_x1);
  ASSERT_TRUE(s.resume_t.has_value());
  EXPECT_GE(*s.resume_t, t0 + (27.0 - 2.2) / 6.0) << "차 앞면이 경로를 지난 뒤";
  EXPECT_LE(*s.resume_t, t0 + (27.0 + 2.2 + 1.3) / 6.0 + 3.0);
  EXPECT_GE(s.x, 29.0);
}

TEST(XwCarPredict, EgoAlreadyInCarLaneKeepsDriving)
{
  RoadSim s;
  s.addCarWhenAt(14.0, 14.0, 27.0, 6.0);   // 차량이 그 차의 차로(x∈[13,15]) 한가운데
  bool saw_go = false;
  double x_prev = s.x;
  while (s.t < 120.0 && s.x < 29.0) {
    s.step();
    if (s.m.toJson().find("\"act\":\"go\"") != std::string::npos) saw_go = true;
    if (s.m.state() == S::CROSSING) EXPECT_GT(s.x, x_prev) << "멈추지 않는다";
    x_prev = s.x;
  }
  EXPECT_TRUE(saw_go);
  EXPECT_FALSE(s.yield_t.has_value()) << "이미 차로 안이면 주행 우선";
  EXPECT_GE(s.x, 29.0);
}

TEST(XwCarPredict, CarInLaneAlreadyPassedDoesNotStop)
{
  RoadSim s;
  s.addCarWhenAt(15.6, 13.0, 27.0, 6.0);   // 차로 x∈[12,14] — 차체 뒤끝(14.8)이 여유(0.5)까지 벗어남
  s.runUntil(120.0);
  EXPECT_FALSE(s.yield_t.has_value());
  EXPECT_GE(s.x, 29.0);
}

TEST(XwCarPredict, SlowCarArrivingAfterEgoClearsLaneDoesNotStop)
{
  CrosswalkMonitor::Params p;
  p.cross_speed = 1.0;
  RoadSim s(p);
  s.addCarWhenAt(12.0, 15.5, 27.0, 2.0);   // 차 도착 11.7 s 뒤, 차량은 5.8 s 면 차로를 벗어난다
  s.runUntil(120.0);
  EXPECT_FALSE(s.yield_t.has_value());
  EXPECT_GE(s.x, 29.0);
}

TEST(XwCarPredict, LegacyAlwaysStopOption)
{
  CrosswalkMonitor::Params p;
  p.cross_yield_predict = false;
  RoadSim s(p);
  s.addCarWhenAt(14.0, 14.0, 27.0, 6.0);
  s.runUntil(120.0);
  EXPECT_TRUE(s.yield_t.has_value()) << "종전 규칙: 차로 안이어도 선다";
}

// ---------------------------------------------------------------- 신호등(12-08): 인식했으면 따른다
TEST(XwSignal, RedHoldsOnEmptyRoadAndGreenReleases)
{
  RoadSim s;
  s.signal = [](double t) { return t < 40.0 ? 1 : 3; };
  s.runUntil(120.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_GE(*s.cross_t, 40.0 + 1.5 - 0.1) << "빨강 동안은 차도가 비어도 출발하지 않는다";
  EXPECT_LE(*s.cross_t, 40.0 + 1.5 + 0.2);
  EXPECT_EQ(s.assists, 0) << "빨강 대기는 signal_wait_timeout_s 까지 도움 요청 없음";
}

TEST(XwSignal, GreenDepartsEvenWithApproachingCarButPredictionStillStops)
{
  RoadSim s;
  s.signal = [](double) { return 3; };
  // 반대 차로(x=15.5)로 계속 다가오는 차들 — 신호가 없으면 정지선에서 기다릴 상황
  for (int k = 0; k < 3; ++k) {
    s.objs.push_back({[k](double t) { const double y = 60.0 + 30.0 * k - 6.0 * (t - 12.0); return std::optional<Pt>(Pt{15.5, y}); }});
  }
  s.runUntil(120.0);
  ASSERT_TRUE(s.stop_t && s.cross_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.3) << "초록이면 최소 정지 뒤 출발";
  EXPECT_TRUE(s.yield_t.has_value()) << "신호를 무시하고 오는 차에는 차로 앞에서 선다";
  EXPECT_GE(s.x, 29.0);
}

TEST(XwSignal, NoSignalKeepsVehicleRule_AndRedWhileCrossingDoesNotStop)
{
  RoadSim s;
  s.signal = [&s](double) { return s.cross_t ? 1 : 0; };   // 건너기 시작하자 빨강
  s.runUntil(120.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  EXPECT_FALSE(s.yield_t.has_value());
  EXPECT_NE(s.m.toJson().find("\"signal\""), std::string::npos);
}

TEST(XwSignal, RedAssistsAfterSignalTimeout)
{
  RoadSim s;
  s.signal = [](double) { return 1; };
  s.runUntil(100.0);
  EXPECT_EQ(s.assists, 0);
  s.runUntil(150.0);
  EXPECT_GE(s.assists, 1);
  EXPECT_FALSE(s.cross_t.has_value());
}

// 12-10 점군 경로 가림(검토 재현): 확정된 차의 군집이 몇 프레임 사라졌다 나타나도 차는 계속 out.cars 에 있고,
// 안 보이는 동안 위치를 속도로 민다. 짧은 가림이 반복돼도 차가 지나가기 전에는 출발하지 않는다.
TEST(XwCar, CloudGapKeepsConfirmedCarAndExtrapolates)
{
  for (int n : {1, 2, 3, 4, 8}) {
    CrosswalkMonitor m;
    m.setPolygons({xwPoly()});
    CrosswalkMonitor::Input in;
    in.pose = Pt{10.0, 0.0};
    in.path = straightPath();
    for (int k = 0; k <= 8 + n + 8; ++k) {
      const double t = 0.1 * k;
      in.road_t = t;
      in.road_pts.clear();
      const bool hid = k > 8 && k <= 8 + n;
      if (!hid) in.road_pts = footprint(Pt{14, -20.0 + 6.0 * t}, 1.8, 4.4);
      const auto& o = m.update(t, in);
      if (k < 4) continue;
      ASSERT_EQ(o.cars.size(), 1u) << "n=" << n << " k=" << k;
      EXPECT_NEAR(o.cars[0].vmax, -20.0 + 6.0 * t + 2.2, 0.25) << "n=" << n << " k=" << k << " (안 보이는 동안 멈춤?)";
    }
  }
}

TEST(XwCar, CloudShortDropoutsDoNotReleaseDeparture)
{
  for (auto pr : std::vector<std::pair<int, int>>{{1, 2}, {3, 3}, {4, 6}}) {
    RoadSim s;
    while (!s.stop_t && s.t < 60.0) s.step();
    ASSERT_TRUE(s.stop_t.has_value());
    const double t0 = s.t;
    int frame = 0;
    s.objs.push_back({[t0, &frame, pr](double t) {
      const int k = frame++;
      if (k >= 10 && (k - 10) % (pr.first + pr.second) >= pr.first) return std::optional<Pt>();
      return std::optional<Pt>(Pt{14, -26.0 + 3.0 * (t - t0)});
    }});
    while (s.t < t0 + 30.0 && !s.cross_t) s.step();
    ASSERT_TRUE(s.cross_t.has_value());
    const double t_rear_clear = t0 + (26.0 + 4.5 + 2.2) / 3.0;
    EXPECT_GE(*s.cross_t, t_rear_clear) << pr.first << "on/" << pr.second << "off: t0+" << *s.cross_t - t0
                                        << " 에 출발 — 차가 아직 다가오는 중";
  }
}

// 12-10 검토: 먼 차로 차의 먼 쪽이 감시 띠 가장자리(u1 - car_edge_margin_m)에 잘리면 assessCars 의 대칭 확장이 차로를
// 차량 쪽으로 당겨, cross_speed 1.0(설정값)에서 'go'(이미 차로 안)가 일찍 켜져 차 앞으로 주행했다.
TEST(XwCarPredict, FarLaneCarClippedByStripEdgeKeepsNearEdge)
{
  for (const double cs : {0.5, 1.0}) {
    CrosswalkMonitor::Params p;
    p.cross_speed = cs;
    RoadSim s(p);
    // 차 x∈[14.6,16.4] — 감시 띠는 x ≤ 15.7(폴리곤 16 - edge 0.3)까지라 먼 쪽 0.7 m 가 잘린다. 보이는 폭 1.0 m.
    s.addCarWhenAt(12.0, 15.5, 27.0, 6.0);
    bool saw_go = false;
    double lane0 = std::numeric_limits<double>::quiet_NaN();
    while (s.t < 120.0 && s.x < 29.0) {
      s.step();
      for (const auto& c : s.m.output().cars) {
        if (c.act == "go") saw_go = true;
        if (!c.act.empty() && std::isnan(lane0)) lane0 = c.u0;
      }
    }
    EXPECT_FALSE(saw_go) << "cs=" << cs << ": 차로가 당겨져 '이미 차로 안'으로 오판";
    EXPECT_NEAR(lane0, 14.6 - 12.0, 0.05) << "cs=" << cs << ": 차로 가까운 끝 = 보이는 면(실측)";
    ASSERT_TRUE(s.yield_t.has_value()) << "cs=" << cs;
    EXPECT_LE(s.yield_x1 + 0.8, 14.6 - 0.2) << "cs=" << cs;
    EXPECT_GE(s.x, 29.0);
  }
}

TEST(XwCar, CloudSparseCarSeenEveryThirdFrameIsConfirmed)
{
  // 3 프레임에 1번만 보이는 다가오는 차도 확정된다(창 밖 샘플 3개 유지 — 되돌리면 이 시험이 깨진다, 12-10 검토)
  CrosswalkMonitor m;
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.pose = Pt{10.0, 0.0};
  in.path = straightPath();
  bool confirmed = false;
  for (int k = 0; k <= 40 && !confirmed; ++k) {
    const double t = 0.1 * k;
    in.road_t = t;
    in.road_pts.clear();
    if (k % 3 == 0) in.road_pts = footprint(Pt{14, -26.0 + 6.0 * t}, 1.8, 4.4);
    confirmed = !m.update(t, in).cars.empty();
  }
  EXPECT_TRUE(confirmed);
}
