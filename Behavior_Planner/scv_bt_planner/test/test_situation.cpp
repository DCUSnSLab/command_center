#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "scv_bt_planner/situation.hpp"

using namespace scv_bt_planner;

namespace {
const std::vector<xw::Pt> kPath{{-5, 0}, {0, 0}, {10, 0}, {40, 0}};

struct Sim {
  PersonMonitor m;
  PersonMonitor::Input in;
  double t = 10.0;
  Sim() { in.pose = xw::Pt{0, 0}; in.path = kPath; in.state = ""; }
  // 물체 목록을 한 프레임 넣는다(고정 프레임 = map 을 yaw 만큼 돌린 것)
  const PersonMonitor::Output& step(std::vector<xw::TrackedObj> objs, double fix_yaw = 0.0, double dt = 0.1)
  {
    t += dt;
    const double c = std::cos(-fix_yaw), s = std::sin(-fix_yaw);
    for (auto& o : objs) o.cf = {c * o.c.x - s * o.c.y, s * o.c.x + c * o.c.y};
    xw::ObjFrame f; f.t = t; f.fix_yaw = fix_yaw; f.objs = std::move(objs);
    in.frames = {f};
    return m.update(t, in);
  }
};
xw::TrackedObj ped(unsigned id, double x, double y) { xw::TrackedObj o; o.id = id; o.cls = xw::OBJ_PEDESTRIAN; o.c = {x, y}; return o; }
}  // namespace

TEST(Width, FreeWidthAndSide)
{
  auto wall = [](const xw::Pt& p) { return p.x > 2.0 && p.x < 3.0 && std::fabs(p.y) > 0.5; };   // 폭 1.0 m 틈
  EXPECT_NEAR(*freeWidthAhead(kPath, {0, 0}, 1.0, 4.0, 1.5, wall), 1.0, 0.11);
  EXPECT_NEAR(*freeWidthAhead(kPath, {4, 0}, 1.0, 4.0, 1.5, wall), 3.0, 0.11) << "지나온 틈은 세지 않는다";
  EXPECT_FALSE(freeWidthAhead({}, {0, 0}, 1.0, 4.0, 1.5, wall).has_value());
  EXPECT_FALSE(freeWidthAhead(kPath, {40, 0}, 1.0, 4.0, 1.5, wall).has_value()) << "경로 끝";
  auto right = [](const xw::Pt& p) { return p.y < -0.8; };
  EXPECT_TRUE(sideFree(kPath, {0, 0}, 0.5, 5.0, 1, 0.6, 1.5, right));
  EXPECT_FALSE(sideFree(kPath, {0, 0}, 0.5, 5.0, -1, 0.6, 1.5, right));
}

TEST(Env, SensorGpsAndWidthRules)
{
  EnvironmentMonitor m;
  EnvironmentMonitor::Input in;
  EXPECT_FALSE(m.update(0.0, in).unsafe()) << "아무 입력도 없으면(시뮬레이터) 판단하지 않는다";
  in.sensor_age = 1.0;
  EXPECT_FALSE(m.update(1.0, in).sensor_lost);
  in.sensor_age = 1.01;
  EXPECT_TRUE(m.update(1.05, in).stop());
  EXPECT_EQ(m.output().departBlock(), "obstacle_sensor_lost");
  in.sensor_age = 0.1;
  // GPS 만 약함 → 힌트용 표시만, 라이다 위치 추정까지 나빠야 불안전. 라이다 상태를 받은 적 없으면 나쁜 것으로 본다
  in.gps_seen = true; in.gps_fix = true; in.gps_sigma = 0.3;
  m.update(2.0, in); EXPECT_FALSE(m.update(3.0, in).loc_unreliable);
  in.gps_sigma = 0.76;
  EXPECT_TRUE(m.update(4.0, in).gps_weak);
  EXPECT_FALSE(m.output().loc_unreliable) << "0.5 s 이어져야 켜진다";
  EXPECT_TRUE(m.update(4.5, in).loc_unreliable);
  in.lidar_loc_seen = in.lidar_loc_ok = true;
  EXPECT_TRUE(m.update(4.6, in).loc_unreliable);
  EXPECT_FALSE(m.update(5.6, in).loc_unreliable);
  in.gps_sigma = 0.76; in.lidar_loc_age = 4.0;   // 위치 추정 노드가 죽음: 마지막 '정상'을 믿지 않는다
  m.update(5.7, in); EXPECT_TRUE(m.update(6.25, in).loc_unreliable);
  in.lidar_loc_age = 0.1; m.update(6.3, in); EXPECT_FALSE(m.update(7.3, in).loc_unreliable);
  in.gps_sigma = -1.0; EXPECT_TRUE(m.update(7.4, in).gps_weak) << "오차 미상";
  in.gps_sigma = 0.1; in.gps_age = 3.0; EXPECT_TRUE(m.update(7.5, in).gps_weak) << "오래됨";
  in.gps_age = 0.1; in.gps_fix = false; EXPECT_TRUE(m.update(7.6, in).gps_weak);
  // 폭: 깜빡임은 무시
  in.gps_fix = true; in.free_width = 1.0;
  m.update(8.0, in); in.free_width = 2.0; m.update(8.3, in); in.free_width = 1.0;
  EXPECT_FALSE(m.update(8.6, in).narrow);
  EXPECT_TRUE(m.update(9.1, in).narrow);
  EXPECT_EQ(m.output().departBlock(), "") << "폭은 출발을 막지 않는다";
  EXPECT_FALSE(m.output().stop());
}

TEST(Person, OncomingSlowsStopsAndReleases)
{
  Sim s;
  bool stopped = false;
  double stop_gap = 0.0;
  for (int k = 0; k < 120; ++k) {
    const double x = 9.0 - 0.1 * k;   // 1 m/s 로 다가와 옆을 지나간다
    const auto& o = s.step({ped(1, x, 0.4)});
    if (o.oncoming && !stopped && o.stop) { stopped = true; stop_gap = o.oncoming->gap; }
    if (o.oncoming) { EXPECT_DOUBLE_EQ(*o.oncoming_cap, 0.5); }
    if (x < 0.0) { EXPECT_FALSE(o.oncoming); EXPECT_EQ(o.stop, x > -0.95) << "뒤끝까지 지나가면 풀린다 x=" << x; }
  }
  EXPECT_TRUE(stopped);
  EXPECT_NEAR(stop_gap, 1.45, 0.1);
}

TEST(Person, StopReleasesWhenPersonStandsStill)
{
  // 바로 앞까지 와서 선 사람: 마주 옴이 아니게 되고, 최저 속도로 비켜 갈 수 있게 된다(영영 묶이지 않는다)
  Sim s;
  for (int k = 0; k < 40; ++k) s.step({ped(1, 5.0 - 0.1 * k, 0.0)});
  EXPECT_TRUE(s.m.output().stop);
  for (int k = 0; k < 15; ++k) s.step({ped(1, 1.1, 0.0)});
  EXPECT_TRUE(s.m.output().stop) << "멈춰 서자마자 다시 다가가지 않는다";
  Sim side = s;   // 옆으로 비키면 바로 풀린다
  for (int k = 0; k < 3; ++k) side.step({ped(1, 1.1, 1.3)});
  EXPECT_FALSE(side.m.output().stop);
  for (int k = 0; k < 25; ++k) s.step({ped(1, 1.1, 0.0)});
  EXPECT_FALSE(s.m.output().stop);
  ASSERT_TRUE(s.m.output().follow_cap.has_value());
  EXPECT_NEAR(*s.m.output().follow_cap, 0.3, 0.02);
}

TEST(Person, StandingJustOutsideStopGapStillStopsAndCapNeverOpens)
{
  // 앞끝 1.6 m 에서 멈춘 사람에게 차가 0.5 m/s 로 다가간다: 1.5 m 에서 서고, 그 전까지 상한이 풀리는 틱이 없다
  Sim s;
  double x = 0.0;
  bool stopped = false;
  for (int k = 0; k < 60 && !stopped; ++k) {
    s.in.pose = xw::Pt{x, 0};
    const double px = std::max(4.6, 7.0 - 0.1 * k);
    const auto& o = s.step({ped(1, px, 0.0)});
    if (k > 8) { EXPECT_TRUE(o.oncoming_cap || o.follow_cap) << k; }
    stopped = o.stop;
    if (px - x - 0.6 > 1.0) x += 0.05;
  }
  EXPECT_TRUE(stopped);
  EXPECT_NEAR(s.m.output().persons.at(0).gap, 1.45, 0.1);
}

TEST(Person, StopHoldsAcrossSecondPersonIdSwitchAndDropout)
{
  auto stopped = [] {   // 1번이 앞끝 1.0 m 까지 와서 멈춘 직후
    Sim s;
    for (int k = 0; k < 40; ++k) s.step({ped(1, std::max(1.6, 5.0 - 0.1 * k), 0.0)});
    EXPECT_TRUE(s.m.output().stop);
    return s;
  };
  Sim a = stopped();   // 뒤에서 2번이 계속 걸어온다
  for (int k = 0; k < 15; ++k) EXPECT_TRUE(a.step({ped(1, 1.6, 0.0), ped(2, 7.0 - 0.1 * k, 0.0)}).stop) << k;
  Sim b = stopped();   // 추적 id 가 바뀐다
  for (int k = 0; k < 15; ++k) EXPECT_TRUE(b.step({ped(9, 1.6, 0.0)}).stop) << k;
  Sim c = stopped();   // 인지 결과가 끊긴다
  c.in.frames.clear(); c.in.state = "stale 1.1s";
  EXPECT_TRUE(c.m.update(c.t + 1.0, c.in).stop);
  EXPECT_FALSE(c.m.update(c.t + 4.0, c.in).stop);
}

TEST(Person, ReacquiredCloseStopsBeforeSpeedIsKnown)
{
  // 놓쳤던 사람이 앞끝 1.2 m 에서 새 번호로 다시 잡힌다: 속도를 알기 전 첫 프레임부터 서고, 확인된 뒤에도 끊김 없이 선다
  for (const double on : {2.0, 0.0}) {
    Sim s;
    auto p = s.m.params(); p.unsure_stop_s = on; s.m.setParams(p);
    for (int k = 0; k < 10; ++k) s.step({});
    for (int k = 0; k < 12; ++k) {
      const bool stop = s.step({ped(7, 1.8 - 0.1 * k, 0.6)}).stop;
      if (on > 0.0) EXPECT_TRUE(stop) << k;
      else if (k < 6) EXPECT_FALSE(stop) << "종전: 확인하는 동안 계속 간다 " << k;
    }
  }
}

TEST(Person, OncomingPersonLostBeforePassingIsPredicted)
{
  // 앞사람(1번)과 엇갈리는 순간 마주 오던 2번이 (a) 사라지거나 (b) 번호가 앞사람 쪽으로 옮겨 붙는다. 예상 위치가 가까워지면 선다.
  for (const bool swap : {false, true}) {
    for (const double hold : {3.0, 0.0}) {
      Sim s;
      auto p = s.m.params(); p.lost_hold_s = hold; s.m.setParams(p);
      for (int k = 0; k < 30; ++k) s.step({ped(1, 4.5, -0.4), ped(2, 6.0 - 0.1 * k, 0.6)});   // 마지막 3.1 m
      EXPECT_FALSE(s.m.output().stop);
      bool stop = false, end = true;
      for (int k = 0; k < 45; ++k) {
        std::vector<xw::TrackedObj> o{ped(1, 4.5, -0.4)};
        if (swap) o.push_back(ped(2, 4.5, -0.3));
        end = s.step(o).stop;
        stop = stop || end;
      }
      EXPECT_EQ(stop, hold > 0.0) << "swap=" << swap;
      EXPECT_FALSE(end) << "3 s 뒤에는 풀린다";
    }
  }
}

TEST(Person, LostPersonIsDroppedWhenSeenAgainOrLeavingSideways)
{
  Sim s;   // 새 번호로 다시 마주 오는 것이 확인되면 예상은 버리고 실제 사람을 따른다
  for (int k = 0; k < 20; ++k) s.step({ped(1, 6.0 - 0.1 * k, 0.0)});
  for (int k = 0; k < 8; ++k) s.step({});
  EXPECT_EQ(s.m.output().lost, 1);
  for (int k = 0; k < 10; ++k) s.step({ped(5, 3.2 - 0.1 * k, 0.0)});
  EXPECT_EQ(s.m.output().lost, 0);
  EXPECT_TRUE(s.m.output().oncoming.has_value());
  Sim a;   // 예상 위치 바로 옆(0.5 m)에 원래 있던 앞사람이 있어도 다시 찾은 것으로 치지 않는다
  for (int k = 0; k < 30; ++k) a.step({ped(1, 2.9, -0.2), ped(2, 6.0 - 0.1 * k, 0.3)});
  bool stop = false;
  for (int k = 0; k < 15; ++k) stop = a.step({ped(1, 2.9, -0.2)}).stop || stop;
  EXPECT_TRUE(stop);
  Sim q;   // 옆으로 빠져나가던 사람이 사라지면 서지 않는다
  for (int k = 0; k < 20; ++k) q.step({ped(1, 5.0 - 0.06 * k, 0.05 * k)});
  for (int k = 0; k < 30; ++k) EXPECT_FALSE(q.step({}).stop) << k;
}

TEST(Person, StandingPersonFoundCloseOnlyPausesBriefly)
{
  Sim s;   // 원래 서 있던 사람이 가까이서 처음 잡힘: 속도를 알면 바로 풀린다
  int n = 0;
  for (int k = 0; k < 30; ++k) n += s.step({ped(1, 1.6, 0.0)}).stop;
  EXPECT_GE(n, 1); EXPECT_LE(n, 5);
  Sim f;   // 번호가 0.2 s 마다 바뀌어 영영 모르는 경우: 2 s 뒤에는 풀린다
  for (int k = 0; k < 40; ++k) {
    const bool stop = f.step({ped(100 + k / 2, 1.6, 0.0)}).stop;
    if (k < 18) EXPECT_TRUE(stop) << k;
    if (k > 21) EXPECT_FALSE(stop) << k;
  }
}

TEST(Person, PersonWhoStopsBesideDoesNotHoldForever)
{
  Sim s;
  for (int k = 0; k < 65; ++k) s.step({ped(1, std::max(-0.5, 5.0 - 0.1 * k), 0.8)});
  EXPECT_TRUE(s.m.output().stop);
  for (int k = 0; k < 30; ++k) s.step({ped(1, -0.5, 0.8)});
  EXPECT_FALSE(s.m.output().stop);
}

TEST(Person, FollowMatchesSpeedAndIgnoresOutsiders)
{
  Sim s;
  for (int k = 0; k < 20; ++k) s.step({ped(1, 2.6 + 0.05 * k, 0.0), ped(2, 4.0, 1.6), ped(3, -2.0, 0.0)});
  const auto& o = s.m.output();
  ASSERT_TRUE(o.ahead.has_value());
  EXPECT_EQ(o.ahead->id, 1u);
  EXPECT_NEAR(o.ahead->v_along, 0.5, 1e-6);
  EXPECT_EQ(o.persons.size(), 1u);
  const double raw = 0.5 + 0.5 * (o.ahead->gap - 2.0);   // 간격이 벌어지는 중: 상한은 뒤늦게(1 s) 따라 오른다
  EXPECT_LE(*o.follow_cap, raw);
  EXPECT_GT(*o.follow_cap, raw - 0.25);
  // 나보다 빠르면 상한 없음
  Sim f;
  for (int k = 0; k < 20; ++k) f.step({ped(1, 2.6 + 0.12 * k, 0.0)});
  EXPECT_FALSE(f.m.output().follow_cap.has_value());
}

TEST(Person, FollowCapIsSteadyUnderNoise)
{
  // 0.6 m/s 로 걷는 사람을 2.0 m 뒤에서 같은 속도로 따라간다(위치 잡음 0.05 m): 0.1 단위 상한이 잘게 바뀌지 않는다
  std::mt19937 g(5); std::normal_distribution<double> n(0.0, 0.05);
  Sim s;
  s.in.path = {{0, 0}, {60, 0}};
  int changes = 0; double last = -1;
  for (int k = 0; k < 400; ++k) {
    const double x = 0.06 * k;
    s.in.pose = xw::Pt{x, 0};
    const auto& o = s.step({ped(1, x + 2.6 + n(g), 0.95 + n(g))});
    if (k < 20) continue;
    ASSERT_TRUE(o.follow_cap.has_value()) << k;
    EXPECT_NEAR(*o.follow_cap, 0.6, 0.15);
    double q = std::floor(*o.follow_cap * 10 + 1e-6) / 10;
    if (last > 0 && q > last && *o.follow_cap < last + 0.17) q = last;   // 호스트 applyBehavior 와 같은 규칙
    if (q != last) ++changes;
    last = q;
  }
  EXPECT_LE(changes, 12) << "40초 동안";
}

// 지역 경로계획이 앞사람을 비켜 차가 경로에서 1.2 m 왼쪽에 있을 때: 정면의 마주 오는 사람은 경로에서 멀어도 본다
TEST(Person, OncomingInFrontOfOffsetVehicleStops)
{
  Sim s; s.in.pose = xw::Pt{0, 1.2};
  bool capped = false;
  for (int i = 0; i < 60; ++i) {
    const double x = 6.0 - 0.1 * i;
    const auto& o = s.step({ped(1, x, 1.3)});
    if (o.oncoming_cap) capped = true;
    if (x > 0.2 && x < 1.9) EXPECT_TRUE(o.stop) << "x=" << x;
  }
  EXPECT_TRUE(capped);
  Sim c;   // 차가 경로 위에 있으면 같은 사람은 띠 밖이다
  for (int i = 0; i < 50; ++i) { const auto& o = c.step({ped(1, 6.0 - 0.1 * i, 1.3)}); EXPECT_FALSE(o.stop); EXPECT_FALSE(o.oncoming_cap); }
}

// 경로로 돌아가는 쪽(경로와 차 사이)도 본다. 반대쪽 바깥은 넓어지지 않는다
TEST(Person, OffsetVehicleBandCoversReturnToPathOnly)
{
  Sim a; a.in.pose = xw::Pt{0, 2.4};
  for (int i = 0; i < 48; ++i) a.step({ped(1, 6.0 - 0.1 * i, 1.2)});
  EXPECT_TRUE(a.m.output().stop);
  Sim b; b.in.pose = xw::Pt{0, 1.2};
  for (int i = 0; i < 48; ++i) b.step({ped(1, 6.0 - 0.1 * i, -1.3)});
  EXPECT_FALSE(b.m.output().stop); EXPECT_TRUE(b.m.output().persons.empty());
}

TEST(Person, SpeedIsInMapDirectionAndIgnoresMapJumps)
{
  Sim s;   // 고정 프레임이 90° 돌아가 있어도 같은 판정
  for (int k = 0; k < 15; ++k) s.step({ped(1, 8.0 - 0.1 * k, 0.0)}, M_PI / 2);
  ASSERT_TRUE(s.m.output().oncoming.has_value());
  EXPECT_NEAR(s.m.output().oncoming->v_along, -1.0, 1e-6);
  // map 보정으로 map 위치만 0.8 m 튐(고정 프레임 위치는 그대로) → 서 있는 사람이 걷는 것으로 보이지 않는다
  Sim j;
  for (int k = 0; k < 20; ++k) {
    j.t += 0.1;
    xw::TrackedObj o = ped(1, k < 10 ? 5.0 : 4.2, 0.0); o.cf = {5.0, 0.0};
    xw::ObjFrame f; f.t = j.t; f.objs = {o}; j.in.frames = {f};
    EXPECT_FALSE(j.m.update(j.t, j.in).oncoming);
  }
}

TEST(Person, StandingPersonWithNoiseIsNotOncoming)
{
  std::mt19937 g(3); std::normal_distribution<double> n(0.0, 0.05);
  Sim s;
  int hits = 0;
  for (int k = 0; k < 2000; ++k) if (s.step({ped(1, 3.0 + n(g), n(g))}).oncoming) ++hits;
  EXPECT_EQ(hits, 0);
}

TEST(Person, StaleOrIdJumpClears)
{
  Sim s;
  for (int k = 0; k < 15; ++k) s.step({ped(1, 6.0 - 0.1 * k, 0.0)});
  EXPECT_TRUE(s.m.output().oncoming.has_value());
  s.in.frames.clear(); s.in.state = "stale 1.2s";
  EXPECT_FALSE(s.m.update(20.0, s.in).oncoming.has_value());
  EXPECT_EQ(s.m.output().state, "unknown: stale 1.2s");
  Sim j;   // 같은 id 가 먼 곳으로 튀면 속도로 잡지 않는다
  for (int k = 0; k < 10; ++k) j.step({ped(1, 8.0, 0.0)});
  EXPECT_FALSE(j.step({ped(1, 4.0, 0.0)}).oncoming.has_value());
  EXPECT_FALSE(j.step({ped(1, 4.0, 0.0)}).oncoming.has_value());
}

TEST(Person, OvertakeIsJudgedWithReasons)
{
  auto run = [](bool side, bool xw, std::vector<xw::TrackedObj> extra, double v) {
    Sim s; s.in.side_free = side; s.in.near_crosswalk = xw;
    for (int k = 0; k < 15; ++k) {
      auto o = extra; o.push_back(ped(1, 3.0 + 0.1 * v * k, 0.0));
      for (auto& e : o) if (e.id == 2) e.c.x = 9.0 - 0.1 * k;   // 마주 오는 사람
      s.step(o);
    }
    return s.m.output();
  };
  EXPECT_TRUE(run(true, false, {}, 0.4).overtake_ok);
  EXPECT_EQ(run(false, false, {}, 0.4).overtake_why, "no free side");
  EXPECT_EQ(run(true, true, {}, 0.4).overtake_why, "near crosswalk");
  EXPECT_EQ(run(true, false, {ped(2, 9, 0.5)}, 0.4).overtake_why, "oncoming person");
  auto car = ped(3, 6.0, 3.0); car.cls = xw::OBJ_VEHICLE;
  EXPECT_EQ(run(true, false, {car}, 0.4).overtake_why, "vehicle near");
  EXPECT_FALSE(run(true, false, {}, 0.95).overtake_ok);
}

int main(int argc, char** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

// ---- 횡단 중 옆에서 들어오는 사람 ----
TEST(Person, SideEntryStopsWhenPathsOverlap)
{
  Sim s; bool slow = false, stop = false;
  // 2.0 m 앞(앞끝에서 1.4 m), 왼쪽 2.5 m 에서 1 m/s 로 경로를 향해 걷는다
  for (int k = 0; k < 15; ++k) { const auto& o = s.step({ped(1, 2.0, 2.5 - 0.1 * k)}); slow |= o.side_cap.has_value(); stop |= o.side_stop; EXPECT_FALSE(o.oncoming); }
  EXPECT_TRUE(slow); EXPECT_TRUE(stop);
  // 반대쪽으로 빠져나가면 풀린다
  bool last = true;
  for (int k = 15; k < 60; ++k) last = s.step({ped(1, 2.0, 2.5 - 0.1 * k)}).side_stop;
  EXPECT_FALSE(last);
}

TEST(Person, SideEntryIgnoresLeavingFarOrStanding)
{
  { Sim s; for (int k = 0; k < 20; ++k) EXPECT_FALSE(s.step({ped(1, 2.0, 1.2 + 0.1 * k)}).side); }   // 멀어짐
  { Sim s; for (int k = 0; k < 10; ++k) EXPECT_FALSE(s.step({ped(1, 1.0, 9.0 - 0.1 * k)}).side); }    // 차가 먼저 지나감
  { Sim s; for (int k = 0; k < 20; ++k) EXPECT_FALSE(s.step({ped(1, 2.0, 1.5)}).side); }              // 서 있음
  { Sim s; for (int k = 0; k < 20; ++k) EXPECT_FALSE(s.step({ped(1, 8.0 - 0.1 * k, 0.5)}).side); }    // 마주 옴(다른 가지가 맡음)
}

TEST(Person, SideEntryFarAheadOnlySlows)
{
  Sim s; bool slow = false;
  for (int k = 0; k < 10; ++k) { const auto& o = s.step({ped(1, 4.5, 3.0 - 0.1 * k)}); slow |= o.side_cap.has_value(); EXPECT_FALSE(o.side_stop); }
  EXPECT_TRUE(slow);
}
