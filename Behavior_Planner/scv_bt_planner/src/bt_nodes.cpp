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
  reverse_forced = false;
  need_publish_waypoints = false;
  safety_pause_due = false;
  blocked_actions.clear();
  pause_requests.clear();
  localization_hint.reset();
  hazard_log.clear();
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
    cache_turn_deg_ = 0.0;
    return;
  }
  // 경로 노드에 실린 zone 이 1순위(map_provider → path_planner → PlannedPath). 없으면 파일 표, 그것도 없으면 sidewalk.
  // 가리키는 문자열은 모두 틱보다 오래 산다: 경로 노드는 setPath(콜백, 틱과 같은 스레드)까지, 표는 노드 수명, 기본값은 정적.
  if (!t->zone.empty()) cache_zone_ = &t->zone;
  else cache_zone_ = zones ? &zones->zoneRef(t->id) : &kDefaultZone;
  cache_turn_deg_ = computeTurnDeg();
}

const std::string& Context::zone() const
{
  refreshCache();
  return *cache_zone_;
}

int Context::effectiveNodeType() const
{
  if (reverse_forced) return 2;
  const PathNode* t = target();
  return t ? t->node_type : 1;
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

double Context::turnDegAtTarget() const
{
  refreshCache();
  return cache_turn_deg_;
}

double Context::computeTurnDeg() const
{
  const auto& nodes = path.nodes();
  const int i = path.currentIndex();
  if (nodes.empty() || i < 0 || i + 1 >= static_cast<int>(nodes.size())) return 0.0;
  const PathNode& cur = nodes[i];
  const PathNode& nxt = nodes[i + 1];
  double in_x, in_y;
  if (i > 0) {
    in_x = cur.x - nodes[i - 1].x;
    in_y = cur.y - nodes[i - 1].y;
  } else {
    // 첫 노드: 진입 방향은 노드 heading (ENU) 으로 대체
    in_x = std::cos(cur.heading_deg * M_PI / 180.0);
    in_y = std::sin(cur.heading_deg * M_PI / 180.0);
  }
  const double out_x = nxt.x - cur.x, out_y = nxt.y - cur.y;
  const double cross = in_x * out_y - in_y * out_x;
  const double dot = in_x * out_x + in_y * out_y;
  if (std::hypot(in_x, in_y) < 1e-6 || std::hypot(out_x, out_y) < 1e-6) return 0.0;
  return std::atan2(cross, dot) * 180.0 / M_PI;   // +좌(CCW)
}

bool Context::shouldBeMoving() const
{
  // simple_behavior_planner._tick_blocked_monitor 와 동일 조건
  // crosswalk_hold: 횡단보도 정지선 앞 의도된 정지 — 차단이 아니다(WAIT/CREEP/ASSIST 금지, 계약 4절)
  return path.isFollowing() && !emergency_stop && now >= pause_until && !safety_pause_due && !crosswalk_hold &&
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

BT::NodeStatus NeedsReverse::tick()
{
  const PathNode* t = ctx_.target();
  if (!t) return BT::NodeStatus::FAILURE;
  if (t->node_type == 2 || t->node_type == 4) return BT::NodeStatus::SUCCESS;
  // 후방 목표 자동 후진(allow_behind_reverse): 판정에 map 프레임 목표가 필요한데 노드 좌표는 절대 UTM 이라 미구현.
  // (ROS 노드가 datum 을 알고 있으므로 향후 ctx 에 map-frame 목표를 넣어 확장)
  return BT::NodeStatus::FAILURE;
}

BT::NodeStatus IsTurn::tick()
{
  if (!cfg_) {
    cfg_ = Cfg{readPortOnce<std::string>(*this, "dir", "left") == "left",
               readPortOnce<double>(*this, "min_deg", 35.0), readPortOnce<double>(*this, "window_m", 6.0)};
  }
  const double deg = ctx_.turnDegAtTarget();
  if (std::fabs(deg) < cfg_->min_deg) return BT::NodeStatus::FAILURE;
  if (ctx_.distToTarget() > cfg_->window_m) return BT::NodeStatus::FAILURE;
  const bool left = deg > 0;
  return (cfg_->want_left == left) ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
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

BT::NodeStatus SafetyPause::tick()
{
  // safety_monitor._should_send_pause_command 와 동일: node_type 9 + stop_flag 만
  const PathNode* t = ctx_.target();
  if (t && t->node_type == 9 && ctx_.stop_flag) ctx_.safety_pause_due = true;
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus PauseBeforeEntry::tick()
{
  if (!sec_) sec_ = readPortOnce<double>(*this, "sec", 2.0);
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
  // 경로 polyline(map): 직전 노드(있으면) → 현재 목표 → 이후. 노드 좌표는 절대 UTM 이라 datum 을 뺀다.
  auto& line = ctx_.crosswalk_in.path;
  line.clear();
  if (ctx_.map_origin_utm && ctx_.path.hasPath()) {
    const auto& nodes = ctx_.path.nodes();
    const int cur = ctx_.path.currentIndex();
    const double oe = ctx_.map_origin_utm->first, on = ctx_.map_origin_utm->second;
    const double horizon = m.params().lookahead_m + 30.0;   // 차량 투영 여유 포함
    double acc = 0.0;
    for (int i = std::max(cur - 1, 0); i < static_cast<int>(nodes.size()); ++i) {
      const xw::Pt p{nodes[i].x - oe, nodes[i].y - on};
      if (!line.empty()) acc += std::hypot(p.x - line.back().x, p.y - line.back().y);
      line.push_back(p);
      if (acc > horizon) break;
    }
    // 직전 노드가 없고(경로 시작) 차량이 첫 노드보다 뒤에 있으면 차량 위치에서 시작한다 — 투영이 s=0 에 잘려
    // 정지선까지 거리를 짧게 잡지 않도록. (차량이 이미 첫 노드를 지났으면 붙이지 않는다: 경로가 되돌아가게 된다)
    if (cur == 0 && ctx_.crosswalk_in.pose && line.size() >= 2) {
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
    // sidewalk / reverse 는 node_type 프로필 그대로 (동등성 경로). 그 외는 오버레이.
    std::string overlay = (profile == "sidewalk" || profile == "reverse") ? "" : profile;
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

BT::NodeStatus AvoidHazardWaypoints::tick()
{
  if (!ctx_.hazard_blocked || !ctx_.hazard_segment_clear || !ctx_.pose_utm || !ctx_.path.hasPath() ||
      !ctx_.path.isFollowing()) {
    return BT::NodeStatus::SUCCESS;
  }
  HazardParams hp = ctx_.hazard.params();
  getInput("clear_radius", hp.clear_radius);
  getInput("max_shift", hp.max_shift);
  getInput("lookahead", hp.lookahead);
  getInput("min_dist", hp.min_dist);
  getInput("max_dist", hp.max_dist);
  bool allow_skip = true;
  getInput("allow_skip", allow_skip);
  ctx_.hazard.setParams(hp);

  const auto& nodes = ctx_.path.nodes();
  const int cur = ctx_.path.currentIndex();
  std::vector<PathNode> upcoming(nodes.begin() + cur, nodes.end());
  const PathNode* prev = cur > 0 ? &nodes[cur - 1] : nullptr;
  const auto pls = ctx_.hazard.plan(upcoming, prev, ctx_.pose_utm->first, ctx_.pose_utm->second, ctx_.hazard_blocked);
  bool republish = false;
  // 회피 불가(빈 곳 없음·닿을 수 없음) 판정은 hold_persist_ticks 틱 연속일 때만 행동한다 — 국소 코스트맵 잡음
  // (차량 뒤·감지 경계 셀)에 위험물 없는 노드를 건너뛰던 것(10/02 scen10: H00~H03)을 막는다.
  std::map<std::string, int> streak;
  for (const auto& pl : pls) {
    if (pl.skip && !pl.out_of_range) streak[pl.id] = skip_streak_.count(pl.id) ? skip_streak_[pl.id] + 1 : 1;
  }
  skip_streak_ = streak;
  int unavoidable = -1;   // 판정 범위 안 첫 회피 불가 노드(지속 확인됨)
  for (size_t i = 0; i < pls.size(); ++i) {
    const auto& pl = pls[i];
    const PathNode& nd = upcoming[i];
    if (!pl.out_of_range && (pl.skip || pl.dx != 0.0 || pl.dy != 0.0)) ctx_.hazard_seen_t = ctx_.now;
    if (pl.changed && !pl.skip) {
      char buf[200];
      std::snprintf(buf, sizeof(buf), "shift %s by (%+.2f, %+.2f) m -> at (%.2f, %.2f)", pl.id.c_str(), pl.dx, pl.dy,
                    nd.x + pl.dx, nd.y + pl.dy);
      ctx_.hazard_log.push_back(pl.dx == 0.0 && pl.dy == 0.0 ? "restore " + pl.id + " (clear)" : buf);
      republish = true;
    }
    if (unavoidable < 0 && pl.skip && !pl.out_of_range && skip_streak_[pl.id] >= hold_persist_ticks_) {
      unavoidable = static_cast<int>(i);
    }
  }
  if (unavoidable == 0) {
    // 현재 목표가 회피 불가: 다음 목표(재배치 반영)까지 직선이 통행 가능하면 건너뛰고, 아니면 정지 유지.
    // (10/02 scen8: 건너뛴 뒤 위험물 뒤 노드로 직진해 구덩이 진입)
    bool next_clear = false;
    if (upcoming.size() > 1) {
      const auto off = ctx_.hazard.offset(upcoming[1].id);
      next_clear = ctx_.hazard_segment_clear(ctx_.pose_utm->first, ctx_.pose_utm->second,
                                             upcoming[1].x + off.first, upcoming[1].y + off.second);
    }
    if (allow_skip && !ctx_.path.isFinalNode() && next_clear) {
      ctx_.hazard_log.push_back("skip " + pls[0].id + ": lethal, no reachable free spot; path to " + upcoming[1].id +
                                " clear");
      ctx_.path.markGoalCompleted(pls[0].id);
      ctx_.path.advanceToNextNode();
      ctx_.goal_distance.reset();
      skip_streak_.clear();
      last_hold_.clear();
      republish = true;
      unavoidable = -1;
    }
  }
  if (unavoidable >= 0) {
    // 앞쪽 노드가 회피 불가: 거기 닿기 전에 세운다(10/02 scen10: 그 노드가 현재 목표가 될 때까지 기다리다 늦었다).
    const std::string& hid = pls[unavoidable].id;
    if (last_hold_ != hid) {
      ctx_.hazard_log.push_back("hold before " + hid + ": lethal, no reachable free spot — pause controller, "
                                "creep suppressed (assist via blocked escalation)");
      last_hold_ = hid;
    }
    if (ctx_.now - last_hold_pause_t_ >= 0.5) {
      ctx_.pause_requests.push_back({1.0, hid, "hazard hold: no reachable avoidance"});
      last_hold_pause_t_ = ctx_.now;
    }
  } else {
    last_hold_.clear();
  }
  if (republish) ctx_.waypoints_published = false;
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
  factory.registerNodeType<NeedsReverse>("NeedsReverse", std::ref(ctx));
  factory.registerNodeType<IsTurn>("IsTurn", std::ref(ctx));
  factory.registerNodeType<ZoneIs>("ZoneIs", std::ref(ctx));
  factory.registerNodeType<Stop>("Stop", std::ref(ctx));
  factory.registerNodeType<SafetyPause>("SafetyPause", std::ref(ctx));
  factory.registerNodeType<PauseBeforeEntry>("PauseBeforeEntry", std::ref(ctx));
  factory.registerNodeType<Drive>("Drive", std::ref(ctx));
  factory.registerNodeType<CrosswalkStop>("CrosswalkStop", std::ref(ctx));
  factory.registerNodeType<CrosswalkActive>("CrosswalkActive", std::ref(ctx));
  factory.registerNodeType<RefreshWaypoints>("RefreshWaypoints", std::ref(ctx));
  factory.registerNodeType<AvoidHazardWaypoints>("AvoidHazardWaypoints", std::ref(ctx));
  factory.registerNodeType<BlockedEscalation>("BlockedEscalation", std::ref(ctx));
}

}  // namespace scv_bt_planner
