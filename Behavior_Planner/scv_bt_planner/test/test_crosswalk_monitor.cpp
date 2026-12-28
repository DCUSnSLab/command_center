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
  // 트래커 모드(GEN-1826): 차는 트래커 물체로만 들어온다. 점군은 비어 있지만 '앎'(road_t 갱신) — 출발 하한은 점군.
  bool trk = false;
  std::string obj_state;                                   // trk 모드의 Input.obj_state ("" = 신선)
  double fix_yaw = 0.0;                                    // 고정 프레임 = map 을 -fix_yaw 돌린 프레임(map = R(fix_yaw)·fixed)
  std::function<Pt(double)> map_shift;                     // map 위치에만 더하는 이동(map→odom 보정 점프 흉내)
  std::vector<Obj> cloud_objs;                             // trk 모드에서 점군에만 보이는 물체(추적기가 놓친 차)
  std::function<std::vector<xw::TrackedObj>(double)> objs_fn;   // 있으면 objs 대신(id·좌표를 직접)

  explicit RoadSim(CrosswalkMonitor::Params p = {}) : m(p) { m.setPolygons({xwPoly()}); }

  static CrosswalkMonitor::Params unionParams(CrosswalkMonitor::Params p = {})
  {
    p.road_source = "union";
    return p;
  }
  xw::TrackedObj makeObj(unsigned id, const Pt& c, double l, double w) const
  {
    xw::TrackedObj q;
    q.id = id;
    q.cls = xw::OBJ_VEHICLE;
    const Pt sh = map_shift ? map_shift(t) : Pt{0, 0};
    q.c = {c.x + sh.x, c.y + sh.y};
    const double cy = std::cos(fix_yaw), sy = std::sin(fix_yaw);
    q.cf = {cy * c.x + sy * c.y, -sy * c.x + cy * c.y};   // R(-fix_yaw)·c
    q.l = l;
    q.w = w;
    return q;
  }

  void step()
  {
    in.pose = Pt{x, 0.0};
    in.path = straightPath();
    in.occ_points = occ;
    in.detections = dets;
    in.signal = signal ? signal(t) : 0;
    in.obj_frames.clear();
    if (trk) {
      in.obj_state = obj_state;
      if (!road_known) {
        in.road_t = -1.0;
        in.road_unknown = "test";
      } else if (step_n % 2 == 0) {
        in.road_pts.clear();
        for (const auto& o : cloud_objs) {
          if (const auto c = o.center(t)) {
            const auto f = footprint(*c, o.len_x, o.len_y);
            in.road_pts.insert(in.road_pts.end(), f.begin(), f.end());
          }
        }
        in.road_t = t;
      }
      if (step_n % 2 == 0 && obj_state.empty()) {
        xw::ObjFrame fr;
        fr.t = t;
        fr.fix_yaw = fix_yaw;
        if (objs_fn) {
          fr.objs = objs_fn(t);
        } else {
          for (size_t i = 0; i < objs.size(); ++i) {
            const auto& o = objs[i];
            if (const auto c = o.center(t)) {
              fr.objs.push_back(makeObj(static_cast<unsigned>(i), *c, o.len_y_fn ? o.len_y_fn(t) : o.len_y, o.len_x));
            }
          }
        }
        in.obj_frames.push_back(fr);
      }
    } else if (!road_known) {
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

// ---------------------------------------------------------------- 트래커 물체 입력(GEN-1826 이음새, 12-09)
// 형식이 다른 TEXT 감지와 라벨 → 클래스
TEST(XwGeom, ForeignTextAndLabelClass)
{
  std::string c, i;
  ASSERT_TRUE(xw::parseDetectionText("Pedestrian 12 track 0.81", &c, &i));   // 마지막 공백으로 자르면
  EXPECT_EQ(c, "Pedestrian 12 track");
  EXPECT_TRUE(xw::looksLikeForeignText(c)) << "jay_tracker 4토큰 형식";
  EXPECT_FALSE(xw::looksLikeForeignText("Pedestrian"));
  EXPECT_FALSE(xw::looksLikeForeignText("Traffic Cone"));
  EXPECT_EQ(xw::classOf("Car"), xw::OBJ_VEHICLE);
  EXPECT_EQ(xw::classOf("Vehicle"), xw::OBJ_VEHICLE);
  EXPECT_EQ(xw::classOf("pedestrian"), xw::OBJ_PEDESTRIAN);
  EXPECT_EQ(xw::classOf("Cyclist"), xw::OBJ_CYCLIST);
  EXPECT_EQ(xw::classOf("Truck"), xw::OBJ_UNKNOWN);
  EXPECT_EQ(xw::classOf(""), xw::OBJ_UNKNOWN);
}

// 동등성: 점군 시나리오(XwCar·XwCarPredict)를 트래커 물체로만 넣고(union, 점군은 비어 있지만 앎) 같은 기대값.
// 가시 범위가 변하는 서 있는 차(ParkedCarWithChangingVisibleExtent)는 점군 조각 문제라 트래커에는 해당 없음 — 제외.
TEST(XwTrkParity, EmptyRoadStopsMinTimeThenCrosses)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  EXPECT_FALSE(s.yield_t.has_value());
}

TEST(XwTrkParity, PedestriansWalkingAlongCrosswalkAreNotCars)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.objs.push_back({[](double t) { return std::optional<Pt>(Pt{12.5 + std::fmod(0.3 * t, 3.0), 1.0}); }, 0.4, 0.4});
  s.objs.push_back({[](double t) { return std::optional<Pt>(Pt{15.5 - std::fmod(0.3 * t, 3.0), -1.0}); }, 0.4, 0.4});
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  EXPECT_FALSE(s.yield_t.has_value());
}

TEST(XwTrkParity, ApproachingCarHoldsAtStopLineUntilPassed)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.objs.push_back({[](double t) { return t >= 15.0 ? std::optional<Pt>(Pt{14, -24.0 + 2.0 * (t - 15.0)}) : std::nullopt; }});
  s.runUntil(120.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  const double t_rear_clear = 15.0 + (24.0 + 3.5 + 1.0 + 2.2) / 2.0;
  EXPECT_GE(*s.cross_t, t_rear_clear);
  EXPECT_LE(*s.cross_t, t_rear_clear + 3.0);
}

TEST(XwTrkParity, CarThatStopsToYieldReleasesDeparture)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.objs.push_back({[](double t) {
    if (t < 15.0) return std::optional<Pt>();
    return std::optional<Pt>(Pt{14, std::min(-8.0, -24.0 + 4.0 * (t - 15.0))});
  }});
  s.runUntil(120.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_GE(*s.cross_t, 19.0);
  EXPECT_LE(*s.cross_t, 19.0 + 3.5);
}

TEST(XwTrkParity, ParkedCarNeverBlocks)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.objs.push_back({[](double) { return std::optional<Pt>(Pt{14, -8.0}); }});
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  EXPECT_FALSE(s.yield_t.has_value());
}

TEST(XwTrkParity, CarAppearingWhileCrossingMakesVehicleStopAndResume)
{
  CrosswalkMonitor::Params p0 = RoadSim::unionParams();
  p0.cross_yield_predict = false;
  RoadSim s(p0);
  s.trk = true;
  s.objs.push_back({[](double t) { return t >= 22.0 ? std::optional<Pt>(Pt{15, 27.0 - 6.0 * (t - 22.0)}) : std::nullopt; }});
  s.runUntil(120.0);
  ASSERT_TRUE(s.cross_t && s.done_t);
  ASSERT_TRUE(s.yield_t.has_value());
  EXPECT_LE(*s.yield_t, 22.0 + 0.8);
  EXPECT_DOUBLE_EQ(s.yield_x0, s.yield_x1);
  ASSERT_TRUE(s.resume_t.has_value());
  const double t_rear_clear = 22.0 + (27.0 + 3.5 + 1.0 + 2.2) / 6.0;
  EXPECT_GE(*s.resume_t, t_rear_clear);
  EXPECT_LE(*s.resume_t, t_rear_clear + 3.0);
  EXPECT_GE(s.x, 29.0);
}

TEST(XwTrkParity, UnknownCloudHoldsEvenIfTrackerSeesNothing)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.road_known = false;   // 점군 미상 — 트래커가 '없음'이라 해도 출발하지 않는다(트래커 단독 판단 금지)
  s.runUntil(70.0);
  ASSERT_TRUE(s.stop_t.has_value());
  EXPECT_FALSE(s.cross_t.has_value());
  EXPECT_GE(s.assists, 1);
}

TEST(XwTrkParity, JsonCarsAndYield)
{
  CrosswalkMonitor::Params p0 = RoadSim::unionParams();
  p0.cross_yield_predict = false;
  RoadSim s(p0);
  s.trk = true;
  s.objs.push_back({[](double t) { return t >= 22.0 ? std::optional<Pt>(Pt{15, 27.0 - 6.0 * (t - 22.0)}) : std::nullopt; }});
  s.runUntil(23.5);
  const std::string j = s.m.toJson();
  EXPECT_NE(j.find("\"yield\":true"), std::string::npos) << j;
  EXPECT_NE(j.find("\"speed\":-6.0"), std::string::npos) << j;
  EXPECT_NE(j.find("\"src\":\"trk\""), std::string::npos) << j;
  EXPECT_NE(j.find("\"road_src\":\"union\""), std::string::npos) << j;
  EXPECT_NE(j.find("\"trk\":\"ok\""), std::string::npos) << j;
}

TEST(XwTrkParity, PredictCarAheadInFarLaneWithTimeConflictStopsBeforeLane)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.addCarWhenAt(12.0, 15.5, 27.0, 6.0);
  const double t0 = s.t;
  s.runUntil(120.0);
  ASSERT_TRUE(s.yield_t.has_value());
  EXPECT_LE(*s.yield_t, t0 + 0.8);
  EXPECT_LE(s.yield_x1 + 0.8, 14.5 - 0.2);
  EXPECT_DOUBLE_EQ(s.yield_x0, s.yield_x1);
  ASSERT_TRUE(s.resume_t.has_value());
  EXPECT_GE(*s.resume_t, t0 + (27.0 - 2.2) / 6.0);
  EXPECT_LE(*s.resume_t, t0 + (27.0 + 2.2 + 1.3) / 6.0 + 3.0);
  EXPECT_GE(s.x, 29.0);
}

TEST(XwTrkParity, PredictEgoAlreadyInCarLaneKeepsDriving)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.addCarWhenAt(14.0, 14.0, 27.0, 6.0);
  bool saw_go = false;
  double x_prev = s.x;
  while (s.t < 120.0 && s.x < 29.0) {
    s.step();
    if (s.m.toJson().find("\"act\":\"go\"") != std::string::npos) saw_go = true;
    if (s.m.state() == S::CROSSING) {
      EXPECT_GT(s.x, x_prev);
    }
    x_prev = s.x;
  }
  EXPECT_TRUE(saw_go);
  EXPECT_FALSE(s.yield_t.has_value());
  EXPECT_GE(s.x, 29.0);
}

TEST(XwTrkParity, PredictCarInLaneAlreadyPassedDoesNotStop)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.addCarWhenAt(15.6, 13.0, 27.0, 6.0);
  s.runUntil(120.0);
  EXPECT_FALSE(s.yield_t.has_value());
  EXPECT_GE(s.x, 29.0);
}

TEST(XwTrkParity, PredictSlowCarArrivingAfterEgoClearsLaneDoesNotStop)
{
  CrosswalkMonitor::Params p = RoadSim::unionParams();
  p.cross_speed = 1.0;
  RoadSim s(p);
  s.trk = true;
  s.addCarWhenAt(12.0, 15.5, 27.0, 2.0);
  s.runUntil(120.0);
  EXPECT_FALSE(s.yield_t.has_value());
  EXPECT_GE(s.x, 29.0);
}

TEST(XwTrkParity, PredictLegacyAlwaysStopOption)
{
  CrosswalkMonitor::Params p = RoadSim::unionParams();
  p.cross_yield_predict = false;
  RoadSim s(p);
  s.trk = true;
  s.addCarWhenAt(14.0, 14.0, 27.0, 6.0);
  s.runUntil(120.0);
  EXPECT_TRUE(s.yield_t.has_value());
}

// ---- 트래커 경로 고유 규칙
TEST(XwTrk, ShadowModeRecordsButNeverGates)
{
  RoadSim s;   // road_source = cloud (기본)
  s.trk = true;
  s.objs.push_back({[](double t) { return t >= 15.0 ? std::optional<Pt>(Pt{14, -24.0 + 2.0 * (t - 15.0)}) : std::nullopt; }});
  bool saw_shadow = false;
  while (s.t < 80.0 && s.x < 29.0) {
    s.step();
    if (!s.m.output().cars_shadow.empty()) {
      saw_shadow = true;
      EXPECT_TRUE(s.m.output().cars.empty()) << "cloud 모드: 트래커 차량은 판정에 넣지 않는다";
    }
  }
  ASSERT_TRUE(s.stop_t && s.cross_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2) << "점군이 비어 있으면 그대로 출발";
  EXPECT_TRUE(saw_shadow) << "트래커가 확정한 차량은 cars_shadow 에 남는다";
}

TEST(XwTrk, StaleTrackerFallsBackToCloudAndClearsHistory)
{
  // 정지선 대기 중 다가오는 차가 트래커로 확정된다 → 트래커가 stale 이 되면 트래커 차가 바로 빠지고(union = 점군 단독,
  // 점군은 빈 도로) → 다시 신선해진 첫 틱에는 빈 이력에서 시작해 차가 아직 없다(옛 이력을 이어 쓰지 않음, 12-10 강화).
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  while (!s.stop_t && s.t < 60.0) s.step();
  ASSERT_TRUE(s.stop_t.has_value());
  const double t0 = s.t;
  s.objs.push_back({[t0](double t) { return std::optional<Pt>(Pt{14, -24.0 + 3.0 * (t - t0)}); }});
  while (s.t < t0 + 1.2) s.step();
  ASSERT_FALSE(s.m.output().cars.empty()) << "신선한 트래커로 확정";
  s.obj_state = "stale 2.0s";
  s.step();
  s.step();
  EXPECT_TRUE(s.m.output().cars.empty()) << "stale → 트래커 차 없음";
  EXPECT_EQ(s.m.output().trk.rfind("unknown: stale", 0), 0u) << s.m.output().trk;
  while (s.t < t0 + 1.7) s.step();
  s.obj_state.clear();
  s.step();
  s.step();   // 신선한 프레임 1개 — 빈 이력이면 아직 확정 못 함
  EXPECT_TRUE(s.m.output().cars.empty()) << "옛 이력을 이어 쓰면 바로 확정된다";
  EXPECT_EQ(s.m.output().trk, "ok");
}

TEST(XwTrk, IdTeleportDoesNotBecomeMotion)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  // 서 있는 물체 id 7 이 1 초마다 y=-8 ↔ y=-14 로 순간이동(같은 id 재사용·연관 오류) — 매 샘플 사이 60 m/s
  s.objs_fn = [&s](double t) {
    const double y = (static_cast<int>(t) % 2 == 0) ? -8.0 : -14.0;
    return std::vector<xw::TrackedObj>{s.makeObj(7, Pt{14, y}, 4.4, 1.8)};
  };
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  EXPECT_FALSE(s.yield_t.has_value());
}

TEST(XwTrk, MapCorrectionJumpIsNotMotion)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  // 주차된 차. map 위치만 2 초마다 3 m 씩 도로 방향으로 튄다(위치추정 보정). 고정 프레임(odom) 위치는 그대로.
  s.map_shift = [](double t) { return Pt{0.0, (static_cast<int>(t / 2.0) % 2) ? 3.0 : 0.0}; };
  s.objs.push_back({[](double) { return std::optional<Pt>(Pt{14, -9.0}); }});
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2) << "속도는 고정 프레임 이력으로 — map 점프는 속도가 아니다";
  EXPECT_FALSE(s.yield_t.has_value());
}

TEST(XwTrk, RotatedFixedFrameGivesSameDecision)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.fix_yaw = 30.0 * M_PI / 180.0;   // odom 이 map 에 대해 30° 돌아 있음
  s.objs.push_back({[](double t) { return t >= 15.0 ? std::optional<Pt>(Pt{14, -24.0 + 2.0 * (t - 15.0)}) : std::nullopt; }});
  s.runUntil(120.0);
  ASSERT_TRUE(s.stop_t && s.cross_t);
  const double t_rear_clear = 15.0 + (24.0 + 3.5 + 1.0 + 2.2) / 2.0;
  EXPECT_GE(*s.cross_t, t_rear_clear);
  EXPECT_LE(*s.cross_t, t_rear_clear + 3.0);
}

TEST(XwTrk, SlowPedestrianAlongRoadIsNotCar)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  // 도로를 따라 1.2 m/s 로 걷는 사람(차량 문턱 1.5 m/s 미만) — 차로에 있어도 차량이 아니다
  s.objs.push_back({[](double t) { return std::optional<Pt>(Pt{14, -20.0 + 1.2 * t}); }, 0.8, 1.0});
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
}

TEST(XwTrk, StampRegressionAndDuplicatesAreSafe)
{
  CrosswalkMonitor::Params p = RoadSim::unionParams();
  CrosswalkMonitor m(p);
  m.setPolygons({xwPoly()});
  CrosswalkMonitor::Input in;
  in.pose = Pt{10.0, 0.0};
  in.path = straightPath();
  in.road_t = 0.0;
  in.obj_state = "";
  auto frame = [](double t, double y) {
    xw::ObjFrame f;
    f.t = t;
    xw::TrackedObj q;
    q.id = 0;   // id 0 도 유효
    q.c = q.cf = Pt{14, y};
    q.l = 4.4; q.w = 1.8;
    f.objs.push_back(q);
    return f;
  };
  // 6 m/s 로 다가오는 차 — 0.6 s 면 확정
  for (int k = 0; k <= 8; ++k) {
    in.road_t = 0.1 * k;
    in.obj_frames = {frame(0.1 * k, -20.0 + 6.0 * 0.1 * k)};
    m.update(0.1 * k, in);
  }
  ASSERT_EQ(m.output().cars.size(), 1u) << m.toJson();
  EXPECT_EQ(m.output().cars[0].src, "trk");
  EXPECT_NEAR(m.output().cars[0].speed, 6.0, 1e-6);
  // 같은 stamp 다시 → 무시(상태 유지)
  in.obj_frames = {frame(0.8, -15.2)};
  m.update(0.85, in);
  EXPECT_EQ(m.output().cars.size(), 1u);
  // 시각 역행(재생 반복) → 이력 초기화, 곧바로 차량 아님
  in.road_t = 0.9;
  in.obj_frames = {frame(0.05, -19.7)};
  m.update(0.9, in);
  EXPECT_TRUE(m.output().cars.empty()) << m.toJson();
  EXPECT_EQ(m.output().trk_tracks, 1);
}

// ---- 12-09 독립 검토 반영: 변이(mutation)로 확인된 빈틈을 잡는 직접 입력 시험
TEST(XwGeom, DetectionTextClassification)
{
  std::string c, i;
  EXPECT_TRUE(xw::classifyDetectionText("Pedestrian 12", &c, &i));
  EXPECT_TRUE(xw::classifyDetectionText("Traffic Cone 3", &c, &i));
  EXPECT_TRUE(xw::classifyDetectionText("Pedestrian v3", &c, &i)) << "xw_vision_fusion 인덱스 id";
  EXPECT_TRUE(xw::classifyDetectionText("Pedestrian gv3", &c, &i));
  EXPECT_TRUE(xw::classifyDetectionText("Pedestrian g12", &c, &i));
  EXPECT_FALSE(xw::classifyDetectionText("Pedestrian 12 track 0.81", &c, &i)) << "jay_tracker·observation_tracker";
  EXPECT_FALSE(xw::classifyDetectionText("Pedestrian: 0.85", &c, &i)) << "ros2_pvrcnn";
  EXPECT_FALSE(xw::classifyDetectionText("ID:3 track\nPedestrian", &c, &i)) << "ab3dmot";
  EXPECT_FALSE(xw::classifyDetectionText("Pedestrian", &c, &i));
  EXPECT_TRUE(xw::detectionBatchUsable(0, 0)) << "빈 배열(생존 신호)은 신선한 빈 검출";
  EXPECT_FALSE(xw::detectionBatchUsable(3, 0)) << "형식 불일치만 → 버림";
  EXPECT_TRUE(xw::detectionBatchUsable(1, 2));
}

namespace {

// 모니터를 직접 몬다: 차량은 (10,0) 에 서 있음(APPROACH, 차도 띠 설정됨), 점군은 '앎·비어 있음'.
struct TrkDirect {
  CrosswalkMonitor m;
  CrosswalkMonitor::Input in;
  explicit TrkDirect(CrosswalkMonitor::Params p = RoadSim::unionParams()) : m(p)
  {
    m.setPolygons({xwPoly()});
    in.pose = Pt{10.0, 0.0};
    in.path = straightPath();
    in.obj_state = "";
  }
  static xw::TrackedObj obj(unsigned id, const Pt& c, const Pt& cf, double l = 4.4, double w = 1.8)
  {
    xw::TrackedObj q;
    q.id = id;
    q.cls = xw::OBJ_VEHICLE;
    q.c = c;
    q.cf = cf;
    q.l = l;
    q.w = w;
    return q;
  }
  static xw::TrackedObj obj(unsigned id, const Pt& c, double l = 4.4, double w = 1.8) { return obj(id, c, c, l, w); }
  static xw::ObjFrame frame(double t, std::vector<xw::TrackedObj> objs, double yaw = 0.0)
  {
    xw::ObjFrame f;
    f.t = t;
    f.fix_yaw = yaw;
    f.objs = std::move(objs);
    return f;
  }
  const CrosswalkMonitor::Output& tick(double t, std::vector<xw::ObjFrame> frames)
  {
    in.road_t = t;
    in.obj_frames = std::move(frames);
    return m.update(t, in);
  }
  // 6 m/s 로 다가오는 차 id 를 t=0..0.8 동안 넣어 확정까지 몰기(확정은 t=0.4 프레임)
  void confirmCar(unsigned id = 0)
  {
    for (int k = 0; k <= 8; ++k) {
      const double t = 0.1 * k;
      tick(t, {frame(t, {obj(id, Pt{14, -20.0 + 6.0 * t})})});
    }
  }
};

Pt rot(double yaw, const Pt& p) { return {std::cos(yaw) * p.x - std::sin(yaw) * p.y, std::sin(yaw) * p.x + std::cos(yaw) * p.y}; }

}  // namespace

TEST(XwTrk, ConfirmTakesFourFrameGapsAndExactSpeed)
{
  TrkDirect d;
  for (int k = 0; k <= 8; ++k) {
    const double t = 0.1 * k;
    const auto& o = d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, -20.0 + 6.0 * t})})});
    EXPECT_EQ(o.cars.size(), k >= 4 ? 1u : 0u) << "k=" << k << " " << d.m.toJson();
  }
  ASSERT_EQ(d.m.output().cars.size(), 1u);
  EXPECT_EQ(d.m.output().cars[0].src, "trk");
  EXPECT_NEAR(d.m.output().cars[0].speed, 6.0, 1e-6);
}

TEST(XwTrk, HistoryIsInFixedFrameNotMap)
{
  // (a) map 위치만 3 m/s 로 움직이고 고정 프레임 위치는 그대로 — 속도 0, 차량 아님
  TrkDirect a;
  for (int k = 0; k <= 20; ++k) {
    const double t = 0.1 * k;
    const auto& o = a.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, -9.0 + 3.0 * t}, Pt{14, -9.0})})});
    EXPECT_TRUE(o.cars.empty()) << "t=" << t;
  }
  // (b) map 위치는 그대로, 고정 프레임 위치만 3 m/s — 속도 3.0 으로 확정
  TrkDirect b;
  for (int k = 0; k <= 8; ++k) {
    const double t = 0.1 * k;
    b.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, -9.0}, Pt{14, -9.0 + 3.0 * t})})});
  }
  ASSERT_EQ(b.m.output().cars.size(), 1u) << b.m.toJson();
  EXPECT_NEAR(b.m.output().cars[0].speed, 3.0, 1e-6);
}

TEST(XwTrk, FixYawRotationGivesExactSpeed)
{
  for (double deg : {30.0, 90.0, -120.0}) {
    const double yaw = deg * M_PI / 180.0;
    TrkDirect d;
    for (int k = 0; k <= 8; ++k) {
      const double t = 0.1 * k;
      const Pt c{14, -20.0 + 6.0 * t};
      d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(0, c, rot(-yaw, c))}, yaw)});
    }
    ASSERT_EQ(d.m.output().cars.size(), 1u) << deg << " " << d.m.toJson();
    EXPECT_NEAR(d.m.output().cars[0].speed, 6.0, 1e-6) << deg;
  }
}

TEST(XwTrk, DriftingFixYawFarFromOriginIsNotMotion)
{
  // 고정 프레임 원점에서 500 m 떨어진 서 있는 물체. map←odom 회전이 천천히 변해도(보정) 속도로 새지 않는다 —
  // 이력은 좌표로 두고 매 프레임 현재 회전으로 다시 투영하므로.
  for (double rate_deg : {0.5, -0.5, 0.2}) {
    TrkDirect d;
    for (int k = 0; k <= 40; ++k) {
      const double t = 0.1 * k;
      const double yaw = rate_deg * M_PI / 180.0 * t;
      const auto& o = d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, -8.0}, Pt{500.0, 0.0})}, yaw)});
      EXPECT_TRUE(o.cars.empty()) << "rate=" << rate_deg << " t=" << t;
    }
  }
}

TEST(XwTrk, TeleportGuardIsTheOnlyBarrier)
{
  // 1 m/s 로 다가오는 물체가 t=1.0 에 +3 m 튄다. 앞뒤 반구간 모두 ≥0.75 m/s 라 꾸준함 게이트로는 못 거른다 — 가드만이 막는다.
  TrkDirect d;
  for (int k = 0; k <= 30; ++k) {
    const double t = 0.1 * k;
    const double y = -20.0 + 1.0 * t + (t >= 1.0 - 1e-9 ? 3.0 : 0.0);
    const auto& o = d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(4, Pt{14, y})})});
    EXPECT_TRUE(o.cars.empty()) << "t=" << t << " " << d.m.toJson();
  }
}

TEST(XwTrk, FastCarsAreConfirmedDespiteCentroidNoise)
{
  // 14·20 m/s(캠퍼스 도로 상한 근처) + 중심 잡음 σ 0.15 m — 순간이동 가드가 이력을 지우지 않고 횡단 띠 전에 확정한다.
  for (double v : {14.0, 20.0}) {
    TrkDirect d;
    unsigned seed = 12345u;
    auto noise = [&seed]() {   // 결정적 의사난수(합 12개 균등 → 근사 정규, σ 1)
      double s = 0.0;
      for (int i = 0; i < 12; ++i) { seed = seed * 1664525u + 1013904223u; s += (seed >> 8) / 16777216.0; }
      return s - 6.0;
    };
    std::optional<double> confirmed_y;
    for (int k = 0; k <= 20 && !confirmed_y; ++k) {
      const double t = 0.1 * k;
      const double y = -28.0 + v * t;
      const Pt c{14.0 + 0.15 * noise(), y + 0.15 * noise()};
      const auto& o = d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(1, c)})});
      if (!o.cars.empty()) confirmed_y = y;
    }
    ASSERT_TRUE(confirmed_y.has_value()) << "v=" << v;
    EXPECT_LT(*confirmed_y, -4.5) << "횡단 띠(v0-1) 에 닿기 전 확정, v=" << v;
  }
}

TEST(XwTrk, DuplicateStampIgnoredAndRegressionClears)
{
  TrkDirect d;
  d.confirmCar();
  ASSERT_EQ(d.m.output().cars.size(), 1u);
  // (D) 같은 stamp 를 다른 위치로 다시 — 무시되어 속도 6.0 유지
  d.tick(0.85, {TrkDirect::frame(0.8, {TrkDirect::obj(0, Pt{14, -15.0})})});
  ASSERT_EQ(d.m.output().cars.size(), 1u);
  EXPECT_NEAR(d.m.output().cars[0].speed, 6.0, 1e-6);
  // (E) 시각 역행(물체 없음) — 이력 전부 비움
  d.tick(0.9, {TrkDirect::frame(0.05, {})});
  EXPECT_TRUE(d.m.output().cars.empty()) << d.m.toJson();
  EXPECT_EQ(d.m.output().trk_tracks, 0);
}

TEST(XwTrk, TimeoutReleasesConfirmedTrack)
{
  TrkDirect d;
  d.confirmCar();
  ASSERT_EQ(d.m.output().cars.size(), 1u);
  d.tick(1.7, {TrkDirect::frame(1.7, {})});   // 마지막 관측(0.8) 뒤 0.9 s — 유지
  EXPECT_EQ(d.m.output().cars.size(), 1u);
  d.tick(1.9, {TrkDirect::frame(1.9, {})});   // 1.1 s — 해제
  EXPECT_TRUE(d.m.output().cars.empty());
  EXPECT_EQ(d.m.output().trk_tracks, 0);
}

TEST(XwTrk, StaleThenFreshStartsFromEmptyHistory)
{
  TrkDirect d;
  d.confirmCar();
  ASSERT_EQ(d.m.output().cars.size(), 1u);
  d.in.obj_state = "stale 1.2s";
  d.tick(0.9, {});
  EXPECT_EQ(d.m.output().trk.rfind("unknown: stale", 0), 0u) << d.m.output().trk;
  EXPECT_TRUE(d.m.output().cars.empty());
  d.in.obj_state = "";
  d.tick(1.0, {TrkDirect::frame(1.0, {TrkDirect::obj(0, Pt{14, -14.0})})});
  EXPECT_TRUE(d.m.output().cars.empty()) << "이력이 비었으니 곧바로 차량이 아니다";
}

TEST(XwTrk, DuplicateIdInFrameKeepsFirst)
{
  TrkDirect d;
  for (int k = 0; k <= 8; ++k) {
    const double t = 0.1 * k;
    d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(5, Pt{14, -20.0 + 6.0 * t}), TrkDirect::obj(5, Pt{13, 10.0})})});
  }
  ASSERT_EQ(d.m.output().cars.size(), 1u) << d.m.toJson();
  EXPECT_NEAR(d.m.output().cars[0].speed, 6.0, 1e-6);
}

TEST(XwTrk, MultipleFramesPerTickSameAsOnePerTick)
{
  TrkDirect d;
  std::optional<double> first;
  for (int k = 0; k <= 12; k += 2) {
    std::vector<xw::ObjFrame> batch;
    for (int j = k; j <= k + 1; ++j) {
      const double t = 0.1 * j;
      batch.push_back(TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, -20.0 + 6.0 * t})}));
    }
    const double now = 0.1 * (k + 1);
    if (!d.tick(now, std::move(batch)).cars.empty() && !first) first = now;
  }
  ASSERT_TRUE(first.has_value());
  EXPECT_NEAR(*first, 0.5, 1e-9) << "0.4 프레임을 담은 첫 틱에서 확정";
  EXPECT_NEAR(d.m.output().cars[0].speed, 6.0, 1e-6);
}

TEST(XwTrk, WatchStripUsesCenterAcrossRoadAndHalfLengthAlongRoad)
{
  // 차도 u 범위 [0,4](x 12~16), edge 0.3 → 중심 x ∈ [12.3, 15.7]. 도로 방향 범위 v ±(3.5+25) + 반길이.
  auto fast = [](unsigned id, double x, double l, double w) {
    TrkDirect d;
    for (int k = 0; k <= 10; ++k) {
      const double t = 0.1 * k;
      d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(id, Pt{x, -20.0 + 4.0 * t}, l, w)})});
    }
    return d.m.output().cars.size();
  };
  EXPECT_EQ(fast(1, 14.0, 0.0, 0.0), 1u) << "차로 안, 크기 미상(가정 크기)";
  EXPECT_EQ(fast(2, 17.6, 0.0, 0.0), 0u) << "연석 밖 1.6 m 인도의 조깅 — 크기 여유로 끌어들이지 않는다";
  EXPECT_EQ(fast(3, 21.5, 12.0, 2.5), 0u) << "옆 도로의 버스(측정 길이 12 m)";
  EXPECT_EQ(fast(4, 15.9, 4.4, 1.8), 1u) << "가장자리 차로(실측 폭 여유 ≤ edge_margin)";
  // 도로 방향: 중심이 띠(v ≥ -28.5) 밖이어도 반길이가 걸치면 본다
  // 첫 프레임에서 바로 본다(12-10 강화: 중심만으로 판정하게 되돌리면 깨진다). 반길이 2.25(가정 길이 4.5)
  for (const auto& cs : std::vector<std::pair<double, int>>{{-30.0, 1}, {-30.6, 1}, {-31.0, 0}}) {
    TrkDirect d;
    d.tick(0.0, {TrkDirect::frame(0.0, {TrkDirect::obj(7, Pt{14, cs.first}, 4.4, 1.8)})});
    EXPECT_EQ(d.m.output().trk_tracks, cs.second) << "중심 y=" << cs.first << " (띠 끝 -28.5, 앞끝 " << cs.first + 2.25 << ")";
  }
}

TEST(XwTrk, SizeZeroMeansAssumedSize)
{
  for (double l : {0.0, 10.0}) {
    TrkDirect d;
    for (int k = 0; k <= 8; ++k) {
      const double t = 0.1 * k;
      d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, -20.0 + 6.0 * t}, l, 0.0)})});
    }
    ASSERT_EQ(d.m.output().cars.size(), 1u);
    const auto& c = d.m.output().cars[0];
    EXPECT_NEAR(c.vmax - c.vmin, l > 0.0 ? l : 4.5, 1e-9);
    EXPECT_NEAR(c.u1 - c.u0, 2.0, 1e-9) << "폭 미상 → 가정 폭 2.0";
  }
}

TEST(XwTrk, MeasuredSizeIsNeverBelowAssumedSize)
{
  // C6: 측정 크기(3.0×1.2)를 받아도 가정 크기(4.5×2.0)보다 작게 쓰지 않는다 — 템플릿(가정 크기)을 쓰던 지금보다 덜 보수적이 되지 않게
  TrkDirect d;
  for (int k = 0; k <= 8; ++k) {
    const double t = 0.1 * k;
    d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, -20.0 + 6.0 * t}, 3.0, 1.2)})});
  }
  ASSERT_EQ(d.m.output().cars.size(), 1u);
  const auto& c = d.m.output().cars[0];
  EXPECT_NEAR(c.vmax - c.vmin, 4.5, 1e-9);
  EXPECT_NEAR(c.u1 - c.u0, 2.0, 1e-9);
}

// C7(제안서 7절): 측정이 없는 동안(코스팅 물체·안 보임) 확정 차는 마지막 측정 + BT 속도·경과로 민다.
// 코스팅 위치는 이력·순간이동 판정·위험 횟수·수명 어디에도 안 쓴다 — 수명은 마지막 '측정'에서 trk_track_timeout_s.
TEST(XwTrk, UnmeasuredGapExtrapolatesConfirmedCarAndKeepsLifetimeFromLastMeasurement)
{
  for (const bool coast : {true, false}) {
    TrkDirect d;
    d.confirmCar(0);   // t=0..0.8, y = -20 + 6t(6 m/s 로 다가옴), 마지막 측정 y=-15.2
    ASSERT_EQ(d.m.output().cars.size(), 1u);
    for (int k = 9; k <= 20; ++k) {
      const double t = 0.1 * k;
      std::vector<xw::TrackedObj> objs;
      if (coast) {
        // jay D1 흉내: 코스팅 위치가 크게 앞서 있다(+5 m). 순간이동 판정에 쓰였다면 이력이 지워져 확정이 풀린다
        auto q = TrkDirect::obj(0, Pt{14, -20.0 + 6.0 * t + 5.0});
        q.measured = false;
        objs.push_back(q);
      }
      const auto& o = d.tick(t, {TrkDirect::frame(t, objs)});
      EXPECT_EQ(o.trk_coast, coast ? 1 : 0) << t;
      if (t < 1.75) {
        ASSERT_EQ(o.cars.size(), 1u) << "coast=" << coast << " t=" << t;
        const auto& c = o.cars[0];
        EXPECT_NEAR(0.5 * (c.vmin + c.vmax), -15.2 + 6.0 * (t - 0.8), 1e-6) << "coast=" << coast << " t=" << t;
        EXPECT_NEAR(c.speed, 6.0, 1e-6);
      } else if (t > 1.85) {
        EXPECT_TRUE(o.cars.empty()) << "마지막 측정(t=0.8) 뒤 1.0 s 넘음 — coast=" << coast << " t=" << t;
        EXPECT_EQ(o.trk_tracks, 0) << t;
      }
    }
    EXPECT_NE(d.m.toJson().find(coast ? "\"trk_coast\":1" : "\"trk_coast\":0"), std::string::npos) << d.m.toJson();
  }
}

// 12-10 검토: 측정 프레임만 쌓으면 듬성한 검출에서 창이 판정 불가가 되어 확정이 풀렸다(재측정 순간 0.2–0.4 s 사라짐,
// 3 스캔에 1번 측정이면 영영 사라져 union 에서 출발). 창 밖 측정 샘플 3개 유지 + 판정 불가 창은 확정을 풀지 않음.
TEST(XwTrk, RemeasureAfterGapKeepsConfirmedCar)
{
  for (int n_coast : {3, 4, 5}) {
    for (bool absent : {false, true}) {
      TrkDirect d;
      d.confirmCar(0);   // t=0..0.8
      for (int k = 9; k <= 22; ++k) {
        const double t = 0.1 * k;
        std::vector<xw::TrackedObj> objs;
        auto q = TrkDirect::obj(0, Pt{14, -20.0 + 6.0 * t});
        if (k <= 8 + n_coast) {
          q.measured = false;
          if (!absent) objs.push_back(q);
        } else {
          objs.push_back(q);
        }
        const auto& o = d.tick(t, {TrkDirect::frame(t, objs)});
        EXPECT_EQ(o.cars.size(), 1u) << "n_coast=" << n_coast << " absent=" << absent << " t=" << t;
      }
    }
  }
}

TEST(XwTrk, ShortRemeasureBurstKeepsExtrapolating)
{
  // 확정 → 측정 없음 3–6 프레임 → 측정 3 프레임(창 0.2 s, 속도 판정 불가) → 다시 측정 없음.
  // 판정 불가 창에서 속도를 지우면 그 뒤 외삽이 멈춰 차가 마지막 측정 자리에 얼어붙었다(최대 5.4 m 뒤처짐, 12-10 2차 검토).
  for (int gap : {3, 4, 5, 6}) {
    TrkDirect d;
    d.confirmCar(0);   // t=0..0.8, y = -20 + 6t
    for (int k = 9; k <= 8 + gap + 3 + 8; ++k) {
      const double t = 0.1 * k;
      const bool meas = k > 8 + gap && k <= 8 + gap + 3;
      std::vector<xw::TrackedObj> objs;
      if (meas) objs.push_back(TrkDirect::obj(0, Pt{14, -20.0 + 6.0 * t}));
      const auto& o = d.tick(t, {TrkDirect::frame(t, objs)});
      ASSERT_EQ(o.cars.size(), 1u) << "gap=" << gap << " t=" << t;
      EXPECT_NEAR(0.5 * (o.cars[0].vmin + o.cars[0].vmax), -20.0 + 6.0 * t, 1e-6) << "gap=" << gap << " t=" << t;
    }
  }
}

TEST(XwTrk, SparseMeasurementStillConfirms)
{
  for (int period : {1, 2, 3, 4}) {
    TrkDirect d;
    std::optional<double> conf;
    for (int k = 0; k <= 35 && !conf; ++k) {
      const double t = 0.1 * k;
      auto q = TrkDirect::obj(0, Pt{14, -25.0 + 6.0 * t});
      q.measured = (k % period == 0);
      if (!d.tick(t, {TrkDirect::frame(t, {q})}).cars.empty()) conf = t;
    }
    ASSERT_TRUE(conf.has_value()) << "period=" << period;
    EXPECT_LE(*conf, 0.4 + 0.3 * period) << "period=" << period;
  }
}

TEST(XwTrk, SparseDetectionDoesNotReleaseDeparture)
{
  // union, 점군은 '앎·비어 있음'(차를 놓침). 정지선에 선 뒤 3 m/s 차가 v=-25 에서 다가온다. 1.0 s 촘촘히 측정한 뒤
  // 3 스캔에 1번만 측정(사이는 jay 코스팅 — D1 로 앞서 감, BT 는 쓰면 안 됨). 차 뒤끝이 횡단 띠를 지나기 전 출발 금지.
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  while (!s.stop_t && s.t < 60.0) s.step();
  ASSERT_TRUE(s.stop_t.has_value());
  const double t0 = s.t;
  double last_pub = 0.0;
  s.objs_fn = [&s, t0, &last_pub](double t) {
    const double tt = t - t0;
    const int k = static_cast<int>(std::lround(tt / 0.1));
    const double truth = -25.0 + 3.0 * tt;
    const bool meas = tt < 1.0 + 1e-9 || (k % 3 == 0);
    last_pub = meas ? truth : last_pub + 2.0 * 3.0 * 0.1;
    auto q = s.makeObj(0, Pt{14, last_pub}, 0.0, 0.0);
    q.measured = meas;
    return std::vector<xw::TrackedObj>{q};
  };
  while (s.t < t0 + 20.0 && !s.cross_t) s.step();
  ASSERT_TRUE(s.cross_t.has_value());
  const double t_rear_clear_band = t0 + (25.0 + 3.5 + 1.0 + 2.25) / 3.0;   // ~ t0 + 10.6
  EXPECT_GE(*s.cross_t, t_rear_clear_band - 1.0) << "차가 아직 다가오는데 출발(t0+" << *s.cross_t - t0 << ")";
}

TEST(XwTrk, CoastingOnlyTrackIsNeverTrackedOrConfirmed)
{
  TrkDirect d;
  for (int k = 0; k <= 20; ++k) {
    const double t = 0.1 * k;
    auto q = TrkDirect::obj(3, Pt{14, -20.0 + 6.0 * t});
    q.measured = false;
    const auto& o = d.tick(t, {TrkDirect::frame(t, {q})});
    EXPECT_TRUE(o.cars.empty()) << t;
    EXPECT_EQ(o.trk_tracks, 0) << t;
    EXPECT_EQ(o.trk_coast, 1) << t;
    EXPECT_EQ(o.trk, "ok") << "빈 측정도 '평가했음'(C9) — 판정은 점군이 하한";
  }
}

TEST(XwTrk, SessionChangeClearsHistoryEvenWithForwardStamps)
{
  // 트래커 재기동(session_id 바뀜)은 stamp 가 계속 앞으로 가도 이력을 버린다 — 새 세션은 id 0 부터 다시 쓴다(C4)
  TrkDirect d;
  d.confirmCar(0);   // session 0
  ASSERT_EQ(d.m.output().cars.size(), 1u);
  for (int k = 9; k <= 12; ++k) {
    const double t = 0.1 * k;
    auto fr = TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, -20.0 + 6.0 * t})});
    fr.session = 42;
    const auto& o = d.tick(t, {fr});
    EXPECT_TRUE(o.cars.empty()) << "새 세션 — 다시 확정해야 한다 t=" << t;
    EXPECT_EQ(o.trk_tracks, 1) << t;
  }
}

TEST(XwTrk, ExtrapolationIsToLatestFrameStampNotTickTime)
{
  // 외삽은 근거 시각(최신 프레임 stamp)까지만 — 틱 시각(지연 포함)까지 밀지 않는다(점군 경로와 같은 기준).
  TrkDirect d;
  d.confirmCar(0);
  const auto& o = d.tick(3.3, {TrkDirect::frame(1.75, {})});   // 마지막 측정 0.8 → 프레임 기준 0.95 s
  ASSERT_EQ(o.cars.size(), 1u);
  EXPECT_NEAR(0.5 * (o.cars[0].vmin + o.cars[0].vmax), -15.2 + 6.0 * 0.95, 1e-6);
}

TEST(XwTrk, NonFiniteSizeMeansAssumedSize)
{
  // 생산자가 size_is_measured 인데 NaN·Inf 크기를 내도 차가 사라지지 않는다(가정 크기)
  for (double bad : {std::nan(""), std::numeric_limits<double>::infinity()}) {
    TrkDirect d;
    for (int k = 0; k <= 8; ++k) {
      const double t = 0.1 * k;
      d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, -20.0 + 6.0 * t}, bad, bad)})});
    }
    ASSERT_EQ(d.m.output().cars.size(), 1u) << bad;
    EXPECT_NEAR(d.m.output().cars[0].vmax - d.m.output().cars[0].vmin, 4.5, 1e-9);
  }
}

TEST(XwTrkParity, SingleStepOfParkedBoxIsNotMotion)
{
  // 서 있는 차의 트래커 박스가 한 번 1 m 계단(박스 재적합) — 꾸준함 게이트가 거른다
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  s.objs.push_back({[](double t) { return std::optional<Pt>(Pt{14, t >= 17.5 ? -8.0 : -9.0}); }});
  while (s.t < 80.0 && s.x < 29.0) {
    s.step();
    EXPECT_TRUE(s.m.output().cars.empty()) << s.t;
  }
  ASSERT_TRUE(s.stop_t && s.cross_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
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

// ---- 차량 판정 소스 = 인지 모듈(12-22 기본값). 점군은 전혀 들어오지 않는다(road_known=false) -----------------------------
namespace {
CrosswalkMonitor::Params perceptionParams() { CrosswalkMonitor::Params p; p.road_source = "perception"; return p; }
}  // namespace

TEST(XwPerception, EmptyRoadCrossesWithoutCloud)
{
  RoadSim s(perceptionParams());
  s.trk = true; s.road_known = false;
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  EXPECT_NE(s.m.toJson().find("\"road_src\":\"perception\""), std::string::npos);
}

TEST(XwPerception, ApproachingCarHoldsAndStopsWhileCrossing)
{
  {
    RoadSim s(perceptionParams());
    s.trk = true; s.road_known = false;
    s.objs.push_back({[](double t) { return t >= 15.0 ? std::optional<Pt>(Pt{14, -24.0 + 2.0 * (t - 15.0)}) : std::nullopt; }});
    s.runUntil(120.0);
    ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
    EXPECT_GT(*s.cross_t, 28.0) << "차가 지나갈 때까지 기다린다";
  }
  {
    CrosswalkMonitor::Params p = perceptionParams();
    p.cross_yield_predict = false;   // 접근 차가 있으면 정지 — 차가 판정에 들어오는지만 본다
    RoadSim s(p);
    s.trk = true; s.road_known = false;
    s.addCarWhenAt(11.8, 15.0, 22.0, 3.0);
    s.runUntil(120.0);
    EXPECT_TRUE(s.yield_t && s.resume_t && s.done_t);
  }
}

TEST(XwPerception, NoOrStaleResultHoldsAtLineButNotOnRoad)
{
  for (const char* st : {"off", "never", "stale 1.2s"}) {
    RoadSim s(perceptionParams());
    s.trk = true; s.obj_state = st;   // 점군은 '앎'이어도 쓰지 않는다
    s.runUntil(60.0);
    EXPECT_FALSE(s.cross_t.has_value()) << st;
    EXPECT_GT(s.assists, 0) << "도움 요청";
  }
  RoadSim s(perceptionParams());
  s.trk = true;
  while (!s.cross_t && s.t < 60.0) s.step();
  s.obj_state = "stale 1.2s";
  s.runUntil(80.0);
  EXPECT_TRUE(s.done_t.has_value()) << "건너는 중 끊기면 차도 위에 서지 않는다";
  EXPECT_FALSE(s.yield_t.has_value());
}

TEST(XwPerception, GapInUpdatesRestartsClearTimer)
{
  // 정지선에서 자가 진단 정지로 상태기가 한동안 불리지 않다가 돌아온 첫 틱에 바로 출발하지 않는다
  RoadSim s(perceptionParams());
  s.trk = true;
  while (!s.stop_t) s.step();
  for (int k = 0; k < 10; ++k) s.step();
  ASSERT_FALSE(s.cross_t.has_value());
  s.t += 60.0;
  const double t0 = s.t;
  while (!s.cross_t && s.t < t0 + 10.0) s.step();
  ASSERT_TRUE(s.cross_t.has_value());
  EXPECT_GE(*s.cross_t - t0, 1.4);
}

TEST(XwPerception, GreenSignalDepartsWithoutPerception)
{
  // 사용자 결정(12-22): 초록불을 인식했으면 인지 결과가 끊겨 있어도 출발한다
  for (const char* st : {"never", "stale 1.2s"}) {
    RoadSim s(perceptionParams());
    s.trk = true; s.obj_state = st;
    s.signal = [](double) { return 3; };
    s.runUntil(80.0);
    ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t) << st;
    EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2) << st;
  }
}

// ---- 실제 추적기 폐루프 시험(12-23)에서 나온 규칙. 끈 설정으로 종전 동작이 재현되는지 함께 본다 -------------------------
TEST(XwCarPredict, InLaneButCannotEscapeStopsWhenIntrusionIsSmall)
{
  // 차로 가까운 끝 x=13. 앞끝이 차로 경계에 막 닿을 무렵 빠른 차를 늦게 알아챈다: 다 지나가려면 8 s 넘게, 차는 약 4 s 뒤 도착.
  for (const bool rule : {true, false}) {
    CrosswalkMonitor::Params p;
    p.cross_speed = 0.5;
    if (!rule) p.car_intrude_max_m = 0.0;
    RoadSim s(p);
    s.addCarWhenAt(11.6, 14.0, 24.0, 5.0);
    bool saw_go = false;
    while (s.t < 120.0 && s.x < 29.0) {
      s.step();
      for (const auto& c : s.m.output().cars) saw_go = saw_go || c.act == "go";
    }
    EXPECT_EQ(s.yield_t.has_value(), rule);
    EXPECT_EQ(saw_go, !rule) << "종전: 이미 차로 안 → 차 앞으로 계속 주행";
    if (rule) EXPECT_LE(s.yield_x1 + 0.8, 13.0 + 0.5) << "침범은 car_intrude_max_m 이하";
    EXPECT_GE(s.x, 29.0) << "차가 지나가면 다시 간다";
  }
}

TEST(XwCarPredict, DeepInLaneKeepsDrivingEvenIfCannotEscape)
{
  CrosswalkMonitor::Params p;
  p.cross_speed = 0.5;
  RoadSim s(p);
  s.addCarWhenAt(13.0, 14.0, 20.0, 5.0);   // 앞끝이 이미 차로 한가운데 — 서면 차로를 막는다
  s.runUntil(120.0);
  EXPECT_FALSE(s.yield_t.has_value());
  EXPECT_GE(s.x, 29.0);
}

TEST(XwPerception, CarSeenBrieflyThenLostHoldsDeparture)
{
  // 정지선에 선 직후 다가오는 차가 두 프레임만 보이고 사라진다(확정 전). 3 s 동안 출발하지 않는다.
  for (const double hold : {3.0, 0.0}) {
    CrosswalkMonitor::Params p = perceptionParams();
    p.car_sight_hold_s = hold;
    RoadSim s(p);
    s.trk = true; s.road_known = false;
    while (!s.stop_t && s.t < 60.0) s.step();
    ASSERT_TRUE(s.stop_t.has_value());
    const double t0 = s.t + 0.5;
    s.objs.push_back({[t0](double t) { return t >= t0 && t < t0 + 0.2 ? std::optional<Pt>(Pt{14, -20.0 + 5.0 * (t - t0)}) : std::nullopt; }});
    s.runUntil(t0 + 30.0);
    ASSERT_TRUE(s.cross_t.has_value());
    if (hold > 0.0) {
      EXPECT_GE(*s.cross_t - t0, 3.0 + 1.5 - 0.1);
      EXPECT_LE(*s.cross_t - t0, 3.0 + 1.5 + 0.5) << "무한정 막지 않는다";
    } else {
      EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2) << "종전: 사라진 차를 '없음'으로 봄";
    }
  }
}

TEST(XwPerception, ParkedCarThatFlickersDoesNotHoldDeparture)
{
  // 접근할 때부터 서 있던 차가 1 s 마다 0.5 s 씩 사라진다 — 서 있음이 확인된 차라 출발을 막지 않는다
  RoadSim s(perceptionParams());
  s.trk = true; s.road_known = false;
  s.objs.push_back({[](double t) { return std::fmod(t, 1.0) < 0.5 ? std::optional<Pt>(Pt{14, -9.0}) : std::nullopt; }});
  s.runUntil(80.0);
  ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
  EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.3);
}

TEST(XwTrk, PositionWobbleIsNotAMovingCar)
{
  // 멈춘 물체의 추적 위치가 2 m/s 로 0.6 s 갔다가 되돌아온다(왕복 1.2 m). 처음 자리에서 1.5 m 를 못 벗어나므로 차가 아니다.
  for (const double travel : {1.5, 0.0}) {
    CrosswalkMonitor::Params p = RoadSim::unionParams();
    p.trk_min_travel_m = travel;
    TrkDirect d(p);
    bool car = false;
    for (int k = 0; k <= 100; ++k) {
      const double t = 0.1 * k;
      const int q = k % 12;
      const double y = -9.0 + 0.2 * (q <= 6 ? q : 12 - q);
      car = car || !d.tick(t, {TrkDirect::frame(t, {TrkDirect::obj(0, Pt{14, y})})}).cars.empty();
    }
    EXPECT_EQ(car, travel == 0.0);
  }
}

TEST(XwUnion, CloudSeesCarTheTrackerMissed)
{
  // 추적기는 계속 '물체 없음'을 내고 점군에만 다가오는 차가 있다 → 정지선에서 기다린다. perception 만 쓰면 바로 출발한다.
  for (const bool uni : {true, false}) {
    RoadSim s(uni ? RoadSim::unionParams() : perceptionParams());
    s.trk = true;
    s.cloud_objs.push_back({[](double t) { return t >= 15.0 ? std::optional<Pt>(Pt{14, -24.0 + 2.0 * (t - 15.0)}) : std::nullopt; }});
    s.runUntil(120.0);
    ASSERT_TRUE(s.stop_t && s.cross_t && s.done_t);
    if (uni) EXPECT_GE(*s.cross_t, 15.0 + (24.0 + 3.5 + 1.0 + 2.2) / 2.0);
    else EXPECT_NEAR(*s.cross_t - *s.stop_t, 2.0, 0.2);
  }
}

TEST(XwUnion, EitherInputLostHoldsAtLine)
{
  for (const char* st : {"off", "never", "stale 1.2s"}) {   // 인지 결과 끊김, 점군은 '앎·비어 있음'
    RoadSim s(RoadSim::unionParams());
    s.trk = true; s.obj_state = st;
    s.runUntil(60.0);
    EXPECT_FALSE(s.cross_t.has_value()) << st;
    EXPECT_GT(s.assists, 0) << st;
    EXPECT_EQ(s.m.output().road.rfind("perception unknown", 0), 0u) << s.m.output().road;
  }
  RoadSim c(RoadSim::unionParams());                        // 점군 끊김, 인지는 신선
  c.trk = true; c.road_known = false;
  c.runUntil(60.0);
  EXPECT_FALSE(c.cross_t.has_value());
  EXPECT_GT(c.assists, 0);
}

TEST(XwUnion, PerceptionLostWhileCrossingKeepsGoingAndGreenDeparts)
{
  RoadSim s(RoadSim::unionParams());
  s.trk = true;
  while (!s.cross_t && s.t < 60.0) s.step();
  s.obj_state = "stale 1.2s";
  s.runUntil(80.0);
  EXPECT_TRUE(s.done_t.has_value());
  EXPECT_FALSE(s.yield_t.has_value());
  RoadSim g(RoadSim::unionParams());
  g.trk = true; g.obj_state = "stale 1.2s";
  g.signal = [](double) { return 3; };
  g.runUntil(80.0);
  ASSERT_TRUE(g.stop_t && g.cross_t && g.done_t);
  EXPECT_NEAR(*g.cross_t - *g.stop_t, 2.0, 0.2) << "초록불은 종전대로 출발";
}
