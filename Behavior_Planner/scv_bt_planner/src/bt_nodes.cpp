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
  cache_target_ = nullptr;
}

namespace {
const std::string kDefaultZone = ZoneTable::DEFAULT_ZONE;
}

void Context::refreshCache() const
{
  const PathNode* t = target();
  if (t && t == cache_target_) return;
  cache_target_ = t;
  if (!t) {
    cache_zone_ = &kDefaultZone;
    return;
  }
  // 경로 노드에 실린 zone 이 1순위(map_provider → path_planner → PlannedPath). 없으면 파일 표, 그것도 없으면 sidewalk.
  // 가리키는 문자열은 모두 틱보다 오래 산다: 경로 노드는 setPath(콜백, 틱과 같은 스레드)까지, 표는 노드 수명, 기본값은 정적.
  if (!t->zone.empty()) cache_zone_ = &t->zone;
  else cache_zone_ = zones ? &zones->zoneRef(t->id) : &kDefaultZone;
}

const std::string& Context::zone() const
{
  refreshCache();
  return *cache_zone_;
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
  // simple_behavior_planner._tick_blocked_monitor 와 동일 조건
  // crosswalk_hold: 횡단보도 정지선 앞 의도된 정지 — 차단이 아니다(WAIT/CREEP/ASSIST 금지, 계약 4절)
  return path.isFollowing() && !emergency_stop && now >= pause_until && !hold && !crosswalk_hold &&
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

BT::NodeStatus ZoneIs::tick()
{
  if (!zone_) {
    std::string z;
    if (!getInput("zone", z)) return BT::NodeStatus::FAILURE;   // 포트 미지정은 매 틱 FAILURE(캐시하지 않음)
    zone_ = std::move(z);
  }
  return ctx_.zone() == *zone_ ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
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

BT::NodeStatus PauseBeforeEntry::tick()
{
  if (!sec_) sec_ = readPortOnce<double>(*this, "sec", 2.0);
  if (ctx_.crosswalk.active()) return BT::NodeStatus::SUCCESS;   // 폴리곤 상태기가 맡는 지도에서는 발동하지 않는다
  const PathNode* t = ctx_.target();
  if (!t || !ctx_.goal_distance) return BT::NodeStatus::SUCCESS;
  if (*ctx_.goal_distance > ctx_.pause_trigger_distance) return BT::NodeStatus::SUCCESS;
  if (ctx_.pause_sent_for.count(t->id)) return BT::NodeStatus::SUCCESS;
  ctx_.pause_requests.push_back({*sec_, t->id, "zone entry pause (" + ctx_.zone() + ")"});
  ctx_.pause_sent_for.insert(t->id);
  ctx_.pause_until = ctx_.now + *sec_ + 1.0;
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
  // 경로 polyline(map): 이미 지난 노드 몇 개 → 현재 목표 → 이후. 노드 좌표는 절대 UTM 이라 datum 을 뺀다.
  // 노드는 goal_distance_via(1.6 m) 앞에서 도달 처리되므로 목표가 넘어간 직후 차량은 아직 직전 노드보다 뒤에 있다.
  // 직전 노드부터 만들면 차량 투영이 s=0 에 잘려 정지선까지 거리가 최대 1.6 m 짧게 나오고 그만큼 일찍 선다
  // (12-22 폐루프: 실제 +0.57 m 를 -1.00 m 로 계산). 그래서 뒤로 kBackM 이상 이어 붙인다.
  auto& line = ctx_.crosswalk_in.path;
  line.clear();
  if (ctx_.map_origin_utm && ctx_.path.hasPath()) {
    const auto& nodes = ctx_.path.nodes();
    const int cur = ctx_.path.currentIndex();
    const double oe = ctx_.map_origin_utm->first, on = ctx_.map_origin_utm->second;
    const double horizon = m.params().lookahead_m + 30.0;   // 차량 투영 여유 포함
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
    if (start == 0 && ctx_.crosswalk_in.pose && line.size() >= 2) {
      const xw::Pt& v = *ctx_.crosswalk_in.pose;
      const double dot = (v.x - line[0].x) * (line[1].x - line[0].x) + (v.y - line[0].y) * (line[1].y - line[0].y);
      if (dot < 0.0) line.insert(line.begin(), v);
    }
  }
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
  ctx_.last_selected_zone = ctx_.zone();
  ctx_.localization_hint = (ctx_.last_selected_zone == "gps_denied") ? "pcd_hold" : "gps";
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
  factory.registerNodeType<ZoneIs>("ZoneIs", std::ref(ctx));
  factory.registerNodeType<Stop>("Stop", std::ref(ctx));
  factory.registerNodeType<Hold>("Hold", std::ref(ctx));
  factory.registerNodeType<PauseBeforeEntry>("PauseBeforeEntry", std::ref(ctx));
  factory.registerNodeType<Drive>("Drive", std::ref(ctx));
  factory.registerNodeType<CrosswalkStop>("CrosswalkStop", std::ref(ctx));
  factory.registerNodeType<CrosswalkActive>("CrosswalkActive", std::ref(ctx));
  factory.registerNodeType<RefreshWaypoints>("RefreshWaypoints", std::ref(ctx));
  factory.registerNodeType<BlockedEscalation>("BlockedEscalation", std::ref(ctx));
}

}  // namespace scv_bt_planner
