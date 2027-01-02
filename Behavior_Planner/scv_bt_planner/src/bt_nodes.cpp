#include "scv_bt_planner/bt_nodes.hpp"

#include <cstdio>
#include <map>

#include <algorithm>
#include <cmath>
#include <limits>

namespace scv_bt_planner {

// ---------------- Context ----------------

void Context::resetTick()
{
  request_stop = false;
  stop_reason.clear();
  overlay.clear();
  behavior_name.clear();
  need_publish_waypoints = false;
  hold = false;
  hold_reason.clear();
  hold_deferred.clear();
  blocked_actions.clear();
  pause_requests.clear();
  localization_hint.reset();
  crosswalk_hold = false;
  speed_cap.reset();
  crosswalk_assist.clear();
  crosswalk_log.clear();
  situation_hold = false;
  limit_reason.clear();
  behavior_selected = false;
}

std::vector<xw::Pt> Context::mapPath(const std::optional<xw::Pt>& vehicle) const
{
  // 노드는 goal_distance_via(1.6 m) 앞에서 도달 처리되므로 목표가 넘어간 직후 차량은 아직 직전 노드보다 뒤에 있다.
  // 직전 노드부터 만들면 차량 투영이 s=0 에 잘려 정지선까지 거리가 최대 1.6 m 짧게 나오고 그만큼 일찍 선다
  // (12-22 폐루프: 실제 +0.57 m 를 -1.00 m 로 계산). 그래서 뒤로 kBackM 이상 이어 붙인다.
  std::vector<xw::Pt> line;
  if (!map_origin_utm || !path.hasPath()) return line;
  const auto& nodes = path.nodes();
  const int cur = path.currentIndex();
  const double oe = map_origin_utm->first, on = map_origin_utm->second;
  const double horizon = crosswalk.params().lookahead_m + 30.0;   // 차량 투영 여유 포함
  constexpr double kBackM = 5.0;
  const int prev = std::max(cur - 1, 0);
  int start = prev;
  for (double back = 0.0; start > 0 && back < kBackM; --start) {
    back += std::hypot(nodes[start].x - nodes[start - 1].x, nodes[start].y - nodes[start - 1].y);
  }
  double acc = 0.0;   // 직전 노드부터 센다(뒤로 붙인 길이는 앞쪽 범위를 줄이지 않는다)
  for (int i = start; i < static_cast<int>(nodes.size()); ++i) {
    const xw::Pt p{nodes[i].x - oe, nodes[i].y - on};
    if (i > prev) acc += std::hypot(p.x - line.back().x, p.y - line.back().y);
    line.push_back(p);
    if (acc > horizon) break;
  }
  // 경로 첫 노드부터 시작하는데 차량이 그보다 뒤에 있으면 차량 위치에서 시작한다 — 투영이 s=0 에 잘려
  // 정지선까지 거리를 짧게 잡지 않도록. (차량이 이미 첫 노드를 지났으면 붙이지 않는다: 경로가 되돌아가게 된다)
  if (start == 0 && vehicle && line.size() >= 2) {
    const double dot = (vehicle->x - line[0].x) * (line[1].x - line[0].x) + (vehicle->y - line[0].y) * (line[1].y - line[0].y);
    if (dot < 0.0) line.insert(line.begin(), *vehicle);
  }
  return line;
}

void Context::assessSituation()
{
  env.update(now, env_in);
  person_in.near_crosswalk = crosswalk.active() && crosswalk.state() != CrosswalkMonitor::State::NONE;
  person.update(now, person_in);
}

double Context::distToTarget() const
{
  const PathNode* t = target();
  if (!t || !pose) return std::numeric_limits<double>::infinity();
  // 노드 좌표는 절대 UTM, pose 는 map(datum-local). 상대 비교는 goal_distance 가 정확하고,
  // 없으면 경로 내 기하만으로는 못 구한다 → goal_distance 우선.
  if (goal_distance) return *goal_distance;
  return std::numeric_limits<double>::infinity();
}

bool Context::shouldBeMoving() const
{
  // simple_behavior_planner._tick_blocked_monitor 와 동일 조건 + 의도된 정지(hold·횡단보도·상황 판단) 제외
  // crosswalk_hold: 횡단보도 정지선 앞 의도된 정지 — 차단이 아니다(WAIT/CREEP/ASSIST 금지, 계약 4절)
  return path.isFollowing() && !emergency_stop && now >= pause_until && !hold && !crosswalk_hold && !situation_hold &&
         baseListening() && (!goal_distance || *goal_distance > near_goal_hold_off);
}

// ---------------- 조건 ----------------

BT::NodeStatus IsEmergencyStop::tick()
{
  return ctx_.emergency_stop ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

BT::NodeStatus MissionReady::tick()
{
  const bool ready = ctx_.path.isFollowing() && ctx_.pose.has_value() && ctx_.path.hasPath() &&
                     !ctx_.pending_align;
  return ready ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

BT::NodeStatus VehicleHealthy::tick()
{
  const auto r = ctx_.self_diag.evaluate(ctx_.now);
  if (r.ok) return BT::NodeStatus::SUCCESS;
  if (r.comm_only && ctx_.crosswalk.active() && ctx_.crosswalk.state() == CrosswalkMonitor::State::CROSSING) {
    ctx_.hold_deferred = r.reason;
    return BT::NodeStatus::SUCCESS;
  }
  ctx_.hold_reason = r.reason;
  return BT::NodeStatus::FAILURE;
}

BT::NodeStatus EnvironmentUnsafe::tick()
{
  return ctx_.env.output().unsafe() ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

BT::NodeStatus PersonOncoming::tick()
{
  const auto& p = ctx_.person.output();
  return (p.oncoming || p.stop) ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

BT::NodeStatus PersonAhead::tick()
{
  return ctx_.person.output().follow_cap ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

BT::NodeStatus OvertakePerson::tick()
{
  return BT::NodeStatus::FAILURE;   // 기록만: 판단은 PersonMonitor 가 하고 호스트가 /bt/situation 과 로그로 남긴다
}

// ---------------- 액션 ----------------

BT::NodeStatus Stop::tick()
{
  if (!reason_) {
    reason_ = readPortOnce<std::string>(*this, "reason", "guard");
    behavior_ = "STOP:" + *reason_;
  }
  ctx_.request_stop = true;
  ctx_.stop_reason = *reason_;
  ctx_.behavior_name = *behavior_;
  return BT::NodeStatus::FAILURE;
}

BT::NodeStatus Hold::tick()
{
  if (!reason_) reason_ = readPortOnce<std::string>(*this, "reason", "hold");
  const std::string why = ctx_.hold_reason.empty() ? *reason_ : *reason_ + ":" + ctx_.hold_reason;
  ctx_.hold = true;
  ctx_.hold_reason = why;
  ctx_.behavior_name = "HOLD:" + why;
  // 사유가 바뀐 틱은 일반 기록(INFO), 그 뒤 주기 갱신은 quiet
  const bool changed = (why != last_why_);
  if (changed || ctx_.now - last_pause_t_ >= ctx_.crosswalk_pause_refresh - 1e-9) {
    ctx_.pause_requests.push_back({ctx_.crosswalk_pause_sec, "hold", why, !changed});
    last_pause_t_ = ctx_.now;
    last_why_ = why;
    ctx_.pause_until = std::max(ctx_.pause_until, ctx_.now + ctx_.crosswalk_pause_sec);
  }
  return BT::NodeStatus::FAILURE;
}

BT::NodeStatus SafetyLimit::tick()
{
  const auto& e = ctx_.env.output();
  const auto& p = ctx_.person.output();
  // 횡단보도 가지: 접근 중(아직 인도)에는 전부, 출발해서 차도에 들어서기 전에는 정지만 건다.
  // 차도 위에서는 환경 제한은 걸지 않고, 사람 앞 감속·정지는 person_limit_on_road 가 켜졌고 접근 차량이 없는 것을 알 때만 건다(차가 보이면 바로 풀어 차도를 벗어난다).
  // 차량 충돌 예상은 cross_speed 로 계산하므로 차가 있을 때는 속도 상한을 낮추지 않는다.
  const auto xw = ctx_.crosswalk.state();
  const bool in_xw = ctx_.crosswalk.active() && xw != CrosswalkMonitor::State::NONE;
  const bool on_road = in_xw && !ctx_.crosswalk.output().before_road;
  const bool crossing = in_xw && xw == CrosswalkMonitor::State::CROSSING && ctx_.crosswalk.params().person_limit_on_road;
  if (on_road && !(crossing && ctx_.crosswalk.output().road_open)) { last_why_.clear(); return BT::NodeStatus::SUCCESS; }
  const bool caps = !in_xw || xw == CrosswalkMonitor::State::APPROACH;
  auto cap = [&](double v, const std::string& why) {
    if (!ctx_.speed_cap || v < *ctx_.speed_cap) { ctx_.speed_cap = v; ctx_.limit_reason = why; }
  };
  if (caps && e.unsafe()) cap(ctx_.env.params().slow_speed, e.reason());
  const bool person_caps = caps || on_road;
  if (person_caps && p.oncoming_cap) cap(*p.oncoming_cap, "person_oncoming");
  // 확인되지 않은 물체가 차일 수도 있으면 앞사람 뒤에서 느리게 가지 않는다(정지 조건이 아니면 차도를 빨리 벗어난다)
  if (person_caps && p.follow_cap && (!on_road || ctx_.crosswalk.output().road_quiet)) cap(*p.follow_cap, "person_ahead");
  if (on_road && p.side_cap) cap(*p.side_cap, "person_crossing");
  std::string why;
  if (!on_road && e.stop()) why = e.reason();
  else if (p.stop) why = "person_close";
  else if (crossing && p.side_stop) why = "person_crossing";
  if (why.empty()) { last_why_.clear(); return BT::NodeStatus::SUCCESS; }
  ctx_.situation_hold = true;
  ctx_.limit_reason = why;
  const bool changed = why != last_why_;
  if (changed || ctx_.now - last_pause_t_ >= ctx_.crosswalk_pause_refresh - 1e-9) {
    ctx_.pause_requests.push_back({ctx_.crosswalk_pause_sec, "situation", why, !changed});
    last_pause_t_ = ctx_.now;
    last_why_ = why;
    ctx_.pause_until = std::max(ctx_.pause_until, ctx_.now + ctx_.crosswalk_pause_sec);
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus CrosswalkStop::tick()
{
  CrosswalkMonitor& m = ctx_.crosswalk;
  if (!m.active()) {
    if (m.state() != CrosswalkMonitor::State::NONE) {
      m.update(ctx_.now, ctx_.crosswalk_in);   // NONE 으로 내리고 사유 기록
      ctx_.crosswalk_log = m.output().log;
    }
    return BT::NodeStatus::FAILURE;
  }
  ctx_.crosswalk_in.path = ctx_.mapPath(ctx_.crosswalk_in.pose);
  ctx_.crosswalk_in.depart_block = ctx_.env.output().departBlock();
  ctx_.crosswalk_in.lead.reset();
  if (const auto& a = ctx_.person.output().ahead; a && a->vel_ok && a->v_along >= 0.2)
    ctx_.crosswalk_in.lead = CrosswalkMonitor::Input::Lead{a->gap, a->v_along};
  const auto& o = m.update(ctx_.now, ctx_.crosswalk_in);
  ctx_.crosswalk_log = o.log;
  if (o.speed_cap) ctx_.speed_cap = o.speed_cap;
  if (o.assist) ctx_.crosswalk_assist = o.assist_msg;
  if (o.hold) {
    ctx_.crosswalk_hold = true;
    if (ctx_.now - last_pause_t_ >= ctx_.crosswalk_pause_refresh - 1e-9 || !o.log.empty()) {
      ctx_.pause_requests.push_back({ctx_.crosswalk_pause_sec, "crosswalk:" + o.poly_id,
                                     o.yield ? "crosswalk yield to vehicle (CROSSING)" : "crosswalk hold (STOPPED)",
                                     true});
      last_pause_t_ = ctx_.now;
      ctx_.pause_until = std::max(ctx_.pause_until, ctx_.now + ctx_.crosswalk_pause_sec);
    }
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus CrosswalkActive::tick()
{
  return (ctx_.crosswalk.active() && ctx_.crosswalk.state() != CrosswalkMonitor::State::NONE)
           ? BT::NodeStatus::SUCCESS
           : BT::NodeStatus::FAILURE;
}

BT::NodeStatus Drive::tick()
{
  if (!cfg_) {
    std::string profile = readPortOnce<std::string>(*this, "profile", "sidewalk");
    // sidewalk 는 기본 프로필 그대로 (경로 단순 추종). 그 외는 오버레이.
    std::string overlay = (profile == "sidewalk") ? "" : profile;
    cfg_ = Cfg{std::move(profile), std::move(overlay)};
  }
  ctx_.overlay = cfg_->overlay;
  ctx_.behavior_name = cfg_->profile;
  ctx_.behavior_selected = true;
  ctx_.localization_hint = ctx_.env.output().gps_weak ? "pcd_hold" : "gps";
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus RefreshWaypoints::tick()
{
  if (!cfg_) cfg_ = Cfg{readPortOnce<double>(*this, "move_m", 0.5), readPortOnce<double>(*this, "yaw_deg", 5.0)};
  if (ctx_.waypoints_published &&
      (ctx_.anchor_moved_m > cfg_->move_m || std::fabs(ctx_.anchor_moved_deg) > cfg_->yaw_deg)) {
    ctx_.need_publish_waypoints = true;
  }
  return BT::NodeStatus::SUCCESS;
}

// ---------------- 데코레이터 ----------------

BT::NodeStatus BlockedEscalation::tick()
{
  const BT::NodeStatus s = child_node_->executeTick();
  if (s != BT::NodeStatus::RUNNING) resetChild();
  std::optional<BlockedWaitMonitor::XY> xy;
  if (ctx_.pose) xy = BlockedWaitMonitor::XY{ctx_.pose->x, ctx_.pose->y};
  auto actions = ctx_.blocked.update(ctx_.now, xy, ctx_.shouldBeMoving(), ctx_.probe_far_wall);
  ctx_.blocked_actions.insert(ctx_.blocked_actions.end(), actions.begin(), actions.end());
  return s;
}

// ---------------- 등록 ----------------

void registerScvNodes(BT::BehaviorTreeFactory& factory, Context& ctx)
{
  factory.registerNodeType<IsEmergencyStop>("IsEmergencyStop", std::ref(ctx));
  factory.registerNodeType<MissionReady>("MissionReady", std::ref(ctx));
  factory.registerNodeType<VehicleHealthy>("VehicleHealthy", std::ref(ctx));
  factory.registerNodeType<EnvironmentUnsafe>("EnvironmentUnsafe", std::ref(ctx));
  factory.registerNodeType<PersonOncoming>("PersonOncoming", std::ref(ctx));
  factory.registerNodeType<PersonAhead>("PersonAhead", std::ref(ctx));
  factory.registerNodeType<OvertakePerson>("OvertakePerson", std::ref(ctx));
  factory.registerNodeType<SafetyLimit>("SafetyLimit", std::ref(ctx));
  factory.registerNodeType<Stop>("Stop", std::ref(ctx));
  factory.registerNodeType<Hold>("Hold", std::ref(ctx));
  factory.registerNodeType<Drive>("Drive", std::ref(ctx));
  factory.registerNodeType<CrosswalkStop>("CrosswalkStop", std::ref(ctx));
  factory.registerNodeType<CrosswalkActive>("CrosswalkActive", std::ref(ctx));
  factory.registerNodeType<RefreshWaypoints>("RefreshWaypoints", std::ref(ctx));
  factory.registerNodeType<BlockedEscalation>("BlockedEscalation", std::ref(ctx));
}

}  // namespace scv_bt_planner
