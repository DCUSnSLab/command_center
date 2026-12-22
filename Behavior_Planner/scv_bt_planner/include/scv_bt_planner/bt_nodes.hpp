// BT 노드와 공유 Context.
//
// 설계 원칙 (2026-09-28): 모든 노드는 즉시 SUCCESS/FAILURE 를 돌려주는 결정 트리다.
// 상태(에스컬레이션 타이머, pause 발동 이력, 발행 이력)는 Context 에 두고 ROS 노드가
// 매 틱 입력을 채운 뒤 트리를 한 번 돌리고 출력을 소비한다. RUNNING 은 쓰지 않는다.
#pragma once

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <behaviortree_cpp/bt_factory.h>

#include "scv_bt_planner/blocked_wait_monitor.hpp"
#include "scv_bt_planner/crosswalk_monitor.hpp"
#include "scv_bt_planner/path_manager.hpp"
#include "scv_bt_planner/profiles.hpp"
#include "scv_bt_planner/self_diagnosis.hpp"
#include "scv_bt_planner/situation.hpp"

namespace scv_bt_planner {

struct Pose2D {
  double x = 0.0, y = 0.0, yaw = 0.0;   // map 프레임 (/odometry/global)
};

struct PauseRequest {
  double duration = 0.0;
  std::string node_id;
  std::string reason;
  bool quiet = false;   // 주기 갱신(정지 유지) — 호스트가 매번 INFO 로그를 남기지 않는다
};

struct Context {
  // ---------- 입력 (ROS 노드가 채움) ----------
  std::optional<Pose2D> pose;
  PathManager path;
  bool pending_align = false;
  int control_mode = -1;             // /hunter_status.control_mode, -1 = 미상(청취 중으로 간주)
  bool emergency_stop = false;
  SelfDiagnosis self_diag;           // 차량 자가 진단 (VehicleHealthy 노드). 차체 상태는 노드가 onStatus 로 넣는다
  std::optional<double> goal_distance;   // /goal_status.distance_to_goal (현재 목표 일치 시)
  double now = 0.0;                  // steady 초
  double pause_until = 0.0;
  double anchor_moved_m = 0.0;       // 마지막 웨이포인트 발행 이후 map→odom 병진 이동량
  double anchor_moved_deg = 0.0;     // 동 회전량
  bool waypoints_published = false;
  const Profiles* profiles = nullptr;
  double near_goal_hold_off = 0.8;
  bool probe_far_wall = false;
  BlockedWaitMonitor blocked;
  // 상황 판단: 호스트가 입력(env_in·person_in)을 채우고 assessSituation() 을 부른 뒤 트리를 돌린다. 조건 노드는 결과만 읽는다.
  EnvironmentMonitor env;
  EnvironmentMonitor::Input env_in;
  PersonMonitor person;
  PersonMonitor::Input person_in;
  void assessSituation();
  // 경로 polyline(map): 이미 지난 노드 몇 개 → 현재 목표 → 이후. 노드 좌표는 절대 UTM 이라 datum 을 뺀다. 못 만들면 빈 목록.
  std::vector<xw::Pt> mapPath(const std::optional<xw::Pt>& vehicle) const;
  // 횡단보도 상태기 (CrosswalkStop 노드). 폴리곤·점유·검출·map 자세는 노드가 채우고, 경로 polyline 은
  // CrosswalkStop 이 path + map_origin_utm 으로 만든다(노드 좌표는 절대 UTM).
  CrosswalkMonitor crosswalk;
  CrosswalkMonitor::Input crosswalk_in;
  std::optional<std::pair<double, double>> map_origin_utm;   // datum (UTM easting, northing)
  double crosswalk_pause_sec = 0.6;       // 정지 유지 pause_command 한 번의 길이 [s]
  double crosswalk_pause_refresh = 0.2;   // 그 재발행 주기 [s] (pause_sec 보다 짧아야 끊기지 않는다)

  // ---------- 출력 (트리가 채우고 ROS 노드가 소비) ----------
  bool request_stop = false;
  std::string stop_reason;
  std::string overlay;               // "" = 기본 프로필만 (경로 단순 추종)
  std::string behavior_name;         // 로그·A/B 비교용
  bool need_publish_waypoints = false;
  bool hold = false;                 // Hold 노드가 정지 유지 중(자가 진단 이상 등) — 정체 에스컬레이션 대상 아님
  std::string hold_reason;
  std::string hold_deferred;         // 횡단 중이라 미룬 정지 사유(상태 수신 끊김). 비어 있으면 없음
  std::vector<std::string> blocked_actions;
  std::vector<PauseRequest> pause_requests;
  std::optional<std::string> localization_hint;
  bool situation_hold = false;       // SafetyLimit 이 정지 유지 중(센서 끊김·마주 오는 사람) — 정체 에스컬레이션 대상 아님
  std::string limit_reason;          // 이번 틱 속도 상한·정지의 사유(로그용)
  bool behavior_selected = false;    // 이번 틱에 행동을 골랐다(Drive). 거짓이면 호스트는 주행 설정을 새로 보내지 않는다
  // 횡단보도 출력 (CrosswalkStop): 정지 유지 중이면 정체 에스컬레이션을 멈춘다(의도된 정지).
  bool crosswalk_hold = false;
  std::optional<double> speed_cap;        // 최고 속도 상한(횡단보도·환경·사람). nullopt = 없음
  std::string crosswalk_assist;           // 비어 있지 않으면 이번 틱 assist 요청 문구
  std::vector<std::string> crosswalk_log; // 이번 틱 상태 전이 사유

  // 틱마다 초기화되는 출력만 지운다 (이력·상태기계는 유지)
  void resetTick();

  // ---------- 파생 조회 ----------
  const PathNode* target() const { return path.currentTarget(); }
  double distToTarget() const;              // pose 기준, 미상이면 +inf
  bool baseListening() const { return control_mode < 0 || control_mode == 1; }
  bool shouldBeMoving() const;
};

// 포트는 XML 리터럴(정적)이라 첫 틱에 한 번만 읽는다 — getInput 은 호출마다 포트 표 탐색 + 문자열 파싱을 한다.
// 블랙보드 재매핑({var})을 쓰면 첫 틱 값만 반영되므로, 틱마다 바뀌는 값은 Context 로 넣을 것.
template <class T>
T readPortOnce(const BT::TreeNode& n, const char* key, T dflt)
{
  T v = dflt;
  n.getInput(key, v);
  return v;
}

// ---- 조건 ----
class IsEmergencyStop : public BT::ConditionNode {
public:
  IsEmergencyStop(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::ConditionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private: Context& ctx_;
};

class MissionReady : public BT::ConditionNode {
public:
  MissionReady(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::ConditionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private: Context& ctx_;
};

// 차량 자가 진단: 차체 상태(/hunter_status)에 이상이 없으면 SUCCESS. 이상이면 FAILURE + ctx.hold_reason 에 사유.
// 예외: 상태 수신만 끊겼고 횡단 중(CROSSING)이면 차도 위에 서지 않도록 SUCCESS — 횡단을 마치면 그때 FAILURE.
// 고장이 보고된 경우(모터·조향·배터리)는 횡단 중이라도 바로 FAILURE.
class VehicleHealthy : public BT::ConditionNode {
public:
  VehicleHealthy(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::ConditionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private: Context& ctx_;
};

// 주행 환경이 안전하지 않으면 SUCCESS(장애물 센서 끊김·위치를 믿기 어려움·폭이 좁음).
class EnvironmentUnsafe : public BT::ConditionNode {
public:
  EnvironmentUnsafe(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::ConditionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private: Context& ctx_;
};

// 앞쪽 경로 위의 사람이 다가오는 중이면 SUCCESS.
class PersonOncoming : public BT::ConditionNode {
public:
  PersonOncoming(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::ConditionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private: Context& ctx_;
};

// 앞사람 때문에 속도를 맞춰야 하면 SUCCESS(간격이 넉넉하거나 앞사람이 더 빠르면 FAILURE).
class PersonAhead : public BT::ConditionNode {
public:
  PersonAhead(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::ConditionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private: Context& ctx_;
};

// ---- 액션 ----
class Stop : public BT::SyncActionNode {
public:
  Stop(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::SyncActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {BT::InputPort<std::string>("reason", "guard", "")}; }
  BT::NodeStatus tick() override;   // 항상 FAILURE — 이번 틱의 나머지를 중단
private:
  Context& ctx_;
  std::optional<std::string> reason_, behavior_;
};

// 정지 유지: pause_command 를 주기적으로 다시 내 차량을 세워 둔다(비상정지 래치와 달리 원인이 사라지면 바로 풀린다).
// 항상 FAILURE — 이번 틱의 나머지(행동 선택)를 중단한다. 사유는 ctx.hold_reason(앞 조건 노드가 채움) 뒤에 붙는다.
class Hold : public BT::SyncActionNode {
public:
  Hold(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::SyncActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {BT::InputPort<std::string>("reason", "hold", "")}; }
  BT::NodeStatus tick() override;
private:
  Context& ctx_;
  std::optional<std::string> reason_;
  double last_pause_t_ = -1e9;
  std::string last_why_;
};

// 추월 판단을 기록만 한다(항상 FAILURE → 다음 가지인 따라가기로). 판단 결과는 PersonMonitor::Output 의 overtake_*.
// 실제 추월 동작은 기록으로 판단이 맞는지 확인한 뒤에 넣는다.
class OvertakePerson : public BT::ConditionNode {
public:
  OvertakePerson(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::ConditionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private: Context& ctx_;
};

// 환경·사람 제한을 함께 건다: 속도 상한은 가장 낮은 것, 정지 사유가 하나라도 있으면 정지 유지(pause 갱신). 항상 SUCCESS.
// 가지 하나만 뽑히므로, 환경 가지가 먼저 뽑혀도 사람 앞 정지가 빠지지 않게 모든 제한을 여기서 합친다.
class SafetyLimit : public BT::SyncActionNode {
public:
  SafetyLimit(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::SyncActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private:
  Context& ctx_;
  double last_pause_t_ = -1e9;
  std::string last_why_;
};

// 횡단보도 폴리곤(semantic layer) 상태기를 한 틱 돌린다. 폴리곤 기반 로직이 맡으면(enable·폴리곤 있음) SUCCESS,
// 아니면 FAILURE — 행동 선택의 다음 가지로 간다.
// STOPPED 동안 crosswalk_hold + pause_command 주기 재발행(정지 유지), APPROACH/CROSSING 은 speed_cap.
class CrosswalkStop : public BT::SyncActionNode {
public:
  CrosswalkStop(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::SyncActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private:
  Context& ctx_;
  double last_pause_t_ = -1e9;
};

// 횡단보도 상태기가 NONE 이 아니면(APPROACH/STOPPED/CROSSING) SUCCESS — 행동 선택에서 crosswalk 오버레이.
class CrosswalkActive : public BT::ConditionNode {
public:
  CrosswalkActive(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::ConditionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private: Context& ctx_;
};

class Drive : public BT::SyncActionNode {
public:
  Drive(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::SyncActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {BT::InputPort<std::string>("profile", "sidewalk", "")}; }
  BT::NodeStatus tick() override;
private:
  Context& ctx_;
  struct Cfg { std::string profile; std::string overlay; };   // overlay "" = 기본 프로필만
  std::optional<Cfg> cfg_;
};

class RefreshWaypoints : public BT::SyncActionNode {
public:
  RefreshWaypoints(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::SyncActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts()
  {
    return {BT::InputPort<double>("move_m", 0.5, ""), BT::InputPort<double>("yaw_deg", 5.0, "")};
  }
  BT::NodeStatus tick() override;
private:
  Context& ctx_;
  struct Cfg { double move_m; double yaw_deg; };
  std::optional<Cfg> cfg_;
};

// ---- 데코레이터: 정체 에스컬레이션 ----
class BlockedEscalation : public BT::DecoratorNode {
public:
  BlockedEscalation(const std::string& n, const BT::NodeConfig& c, Context& ctx) : BT::DecoratorNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override;
private: Context& ctx_;
};

void registerScvNodes(BT::BehaviorTreeFactory& factory, Context& ctx);

}  // namespace scv_bt_planner
