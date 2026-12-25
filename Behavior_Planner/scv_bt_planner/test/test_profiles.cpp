#include <gtest/gtest.h>

#include "scv_bt_planner/profiles.hpp"

using scv_bt_planner::Profiles;

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "."
#endif

static const std::string DATA = TEST_DATA_DIR;
// 패키지 config 는 test/data 의 한 단계 위 상위에 있다
static const std::string PKG = DATA + "/../..";

TEST(Profiles, BaselineFromSmppiYaml)
{
  Profiles p;
  std::string err;
  ASSERT_TRUE(p.loadBaseline(DATA + "/smppi_baseline_test.yaml", &err)) << err;
  EXPECT_DOUBLE_EQ(p.baseline().at("max_linear_velocity"), 1.0);
  EXPECT_DOUBLE_EQ(p.baseline().at("min_linear_velocity"), -0.5);
  EXPECT_DOUBLE_EQ(p.baseline().at("lookahead_base_distance"), 10.0);
  EXPECT_DOUBLE_EQ(p.baseline().at("goal_reached_threshold"), 3.0);
  EXPECT_DOUBLE_EQ(p.baseline().at("control_frequency"), 10.0);
  EXPECT_EQ(p.baseline().count("xy_goal_tolerance"), 0u) << "원본과 같이 파일 경로에서는 뽑지 않는다";
}

TEST(Profiles, BaseIgnoresNodeType)
{
  Profiles p;
  std::string err;
  ASSERT_TRUE(p.loadProfiles(PKG + "/config/behavior_profiles.yaml", &err)) << err;
  ASSERT_TRUE(p.loadBaseline(DATA + "/smppi_baseline_test.yaml", &err)) << err;
  std::string desc; int code = 0;
  // 기본 프로필: baseline 그대로. 그래프 노드 유형별 프로필은 없다.
  auto b = p.compute("", &desc, &code);
  EXPECT_DOUBLE_EQ(b.at("max_linear_velocity"), 1.0);
  EXPECT_DOUBLE_EQ(b.at("min_linear_velocity"), p.baseline().at("min_linear_velocity"));
  EXPECT_EQ(b.count("respect_reverse_heading"), 0u) << "후진 프로필 없음";
  EXPECT_EQ(code, 1);
  EXPECT_EQ(desc, "Path following");
  EXPECT_TRUE(Profiles::validate(b));
  EXPECT_EQ(p.overlay("reverse"), nullptr);
  EXPECT_EQ(p.overlay("turn_left"), nullptr);
}

TEST(Profiles, OverlayLayersOnTop)
{
  Profiles p;
  ASSERT_TRUE(p.loadProfiles(PKG + "/config/behavior_profiles.yaml"));
  ASSERT_TRUE(p.loadBaseline(DATA + "/smppi_baseline_test.yaml"));
  std::string desc; int code = 0;
  auto s = p.compute("sidewalk", &desc, &code);
  EXPECT_DOUBLE_EQ(s.at("max_linear_velocity"), 1.0);
  EXPECT_EQ(code, 20);
  auto cw = p.compute("crosswalk", &desc, &code);
  EXPECT_DOUBLE_EQ(cw.at("max_linear_velocity"), 1.0) << "횡단 속도는 상한으로만 정한다";
  EXPECT_EQ(code, 22);
  EXPECT_NE(desc.find("crosswalk"), std::string::npos);
  auto y = p.compute("yield_person");
  EXPECT_DOUBLE_EQ(y.at("obstacle_weight"), 150.0);
  EXPECT_DOUBLE_EQ(y.at("max_linear_velocity"), 1.0);
  for (const char* gone : {"road", "shared_road", "gps_denied"}) EXPECT_EQ(p.overlay(gone), nullptr);
  // 미지 오버레이 → 무시
  auto un = p.compute("moon", &desc, &code);
  EXPECT_DOUBLE_EQ(un.at("max_linear_velocity"), 1.0);
  EXPECT_EQ(code, 1);
}

int main(int argc, char** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
