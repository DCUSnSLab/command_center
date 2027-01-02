#include "scv_bt_planner/situation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

namespace scv_bt_planner {

namespace {

struct Foot { double s = 0.0, lateral = 0.0; xw::Pt dir{1.0, 0.0}; };

// 점을 polyline 에 투영: 호 길이, 왼쪽 + 거리, 그 지점 방향.
std::optional<Foot> project(const xw::Pt& p, const std::vector<xw::Pt>& line)
{
  std::optional<Foot> best;
  double best_d = 1e18, acc = 0.0;
  for (size_t i = 1; i < line.size(); ++i) {
    const double dx = line[i].x - line[i - 1].x, dy = line[i].y - line[i - 1].y, L = std::hypot(dx, dy);
    if (L < 1e-6) continue;
    const xw::Pt d{dx / L, dy / L};
    const double rx = p.x - line[i - 1].x, ry = p.y - line[i - 1].y;
    const double a = std::clamp(rx * d.x + ry * d.y, 0.0, L);
    const double ex = rx - a * d.x, ey = ry - a * d.y, dist = std::hypot(ex, ey);
    if (dist < best_d) {
      best_d = dist;
      const double side = d.x * ry - d.y * rx;
      best = Foot{acc + a, side >= 0.0 ? dist : -dist, d};
    }
    acc += L;
  }
  return best;
}

// 호 길이 s 의 점과 방향. 경로 끝을 넘으면 nullopt.
std::optional<std::pair<xw::Pt, xw::Pt>> at(const std::vector<xw::Pt>& line, double s)
{
  double acc = 0.0;
  for (size_t i = 1; i < line.size(); ++i) {
    const double dx = line[i].x - line[i - 1].x, dy = line[i].y - line[i - 1].y, L = std::hypot(dx, dy);
    if (L < 1e-6) continue;
    if (s <= acc + L) {
      const xw::Pt d{dx / L, dy / L};
      return std::make_pair(xw::Pt{line[i - 1].x + d.x * (s - acc), line[i - 1].y + d.y * (s - acc)}, d);
    }
    acc += L;
  }
  return std::nullopt;
}

constexpr double kStepS = 0.25, kStepV = 0.1;

}  // namespace

std::optional<double> freeWidthAhead(const std::vector<xw::Pt>& path, const xw::Pt& ego, double from_m, double to_m,
                                     double half_scan_m, const std::function<bool(const xw::Pt&)>& blocked)
{
  const auto f = project(ego, path);
  if (!f) return std::nullopt;
  std::optional<double> width;
  const int n = std::max(1, static_cast<int>(std::lround(2.0 * half_scan_m / kStepV)));
  for (double d = from_m; d <= to_m + 1e-9; d += kStepS) {
    const auto q = at(path, f->s + d);
    if (!q) break;
    int run = 0, best = 0;
    for (int k = 0; k < n; ++k) {
      const double v = -half_scan_m + (k + 0.5) * kStepV;
      const xw::Pt p{q->first.x - q->second.y * v, q->first.y + q->second.x * v};
      run = blocked(p) ? 0 : run + 1;
      best = std::max(best, run);
    }
    const double w = best * kStepV;
    width = width ? std::min(*width, w) : w;
  }
  return width;
}

bool sideFree(const std::vector<xw::Pt>& path, const xw::Pt& ego, double from_m, double to_m, int side, double offset_m,
              double width_m, const std::function<bool(const xw::Pt&)>& blocked)
{
  const auto f = project(ego, path);
  if (!f) return false;
  for (double d = from_m; d <= to_m + 1e-9; d += kStepS) {
    const auto q = at(path, f->s + d);
    if (!q) return false;   // 경로가 모자라면 판단하지 않는다
    for (double v = offset_m; v <= offset_m + width_m + 1e-9; v += kStepV) {
      const double u = side * v;
      if (blocked(xw::Pt{q->first.x - q->second.y * u, q->first.y + q->second.x * u})) return false;
    }
  }
  return true;
}

// ---------------- 환경 ----------------

bool EnvironmentMonitor::Debounce::update(double now, bool raw, double on_s, double off_s)
{
  if (raw == state) { since.reset(); return state; }
  if (!since) since = now;
  if (now - *since >= (raw ? on_s : off_s) - 1e-9) { state = raw; since.reset(); }
  return state;
}

std::string EnvironmentMonitor::Output::departBlock() const
{
  if (sensor_lost) return "obstacle_sensor_lost";
  if (loc_unreliable) return "localization_unreliable";
  return "";
}

std::string EnvironmentMonitor::Output::reason() const
{
  std::string s = departBlock();
  if (narrow) s += (s.empty() ? "" : "+") + std::string("narrow_path");
  return s;
}

const EnvironmentMonitor::Output& EnvironmentMonitor::update(double now, const Input& in)
{
  if (!p_.enable) { out_ = Output{}; return out_; }
  out_.sensor_lost = in.sensor_age ? *in.sensor_age > p_.sensor_timeout_s : p_.require_sensor;
  // GPS 약함: 고정 없음·오래됨·오차가 크거나 미상
  const bool gps_good = in.gps_seen && in.gps_fix && in.gps_age <= p_.gps_timeout_s && in.gps_sigma >= 0.0 &&
                        in.gps_sigma <= p_.gps_sigma_max_m;
  out_.gps_weak = in.gps_seen && !gps_good;
  // 둘 중 하나라도 받은 적이 있을 때만 판단한다(위치 추정 노드가 없는 시뮬레이터에서는 판단하지 않는다)
  const bool raw_loc = (in.gps_seen || in.lidar_loc_seen) && !gps_good && !(in.lidar_loc_ok && in.lidar_loc_age <= p_.lidar_loc_timeout_s);
  out_.loc_unreliable = loc_.update(now, raw_loc, p_.enter_hold_s, p_.exit_hold_s);
  out_.narrow = narrow_.update(now, in.free_width && *in.free_width < p_.min_free_width_m, p_.enter_hold_s, p_.exit_hold_s);
  return out_;
}

// ---------------- 사람 ----------------

void PersonMonitor::remember(const Track& tr)
{
  // 확인된 마주 오던 사람만. coming_t 는 now, 이력은 프레임 시각이라 '마지막 표본 때도 다가오고 있었나'는 coming 으로 본다
  if (p_.lost_hold_s > 0.0 && tr.coming) lost_.push_back({tr.c, tr.vm, tr.hist.back().t});
}

void PersonMonitor::reset()
{
  tracks_.clear();
  lost_.clear();
  last_t_ = -1.0;
  stop_latched_ = false;
  follow_v_.reset();
  unsure_since_.reset();
  side_t_ = -1e9;
  vehicle_near_ = false;
}

const PersonMonitor::Output& PersonMonitor::update(double now, const Input& in)
{
  out_ = Output{};
  if (!p_.enable || in.state == "off") { reset(); return out_; }
  if (!in.state.empty()) {
    // 사람 앞에 서 있던 중에 결과가 끊기면 바로 움직이지 않고 stand_wait_s 까지는 서 있는다
    const bool keep = stop_latched_ && now - stop_t_ < p_.stand_wait_s;
    reset();
    out_.stop = stop_latched_ = keep;
    out_.state = "unknown: " + in.state;
    return out_;
  }

  for (const auto& f : in.frames) {
    if (!(f.t >= 0.0) || !std::isfinite(f.fix_yaw) || f.t == last_t_) continue;
    if (f.t < last_t_) { tracks_.clear(); lost_.clear(); }   // 시각 역행(재생 반복·인지 재기동)
    last_t_ = f.t;
    std::set<unsigned> seen;
    vehicle_near_ = false;
    for (const auto& o : f.objs) {
      if (o.cls == xw::OBJ_VEHICLE && in.pose &&
          std::hypot(o.c.x - in.pose->x, o.c.y - in.pose->y) <= p_.overtake_vehicle_clear_m) vehicle_near_ = true;
      if (o.cls != xw::OBJ_PEDESTRIAN && o.cls != xw::OBJ_CYCLIST) continue;
      if (!o.measured || !std::isfinite(o.c.x) || !std::isfinite(o.c.y) || !std::isfinite(o.cf.x) || !std::isfinite(o.cf.y)) continue;
      if (!seen.insert(o.id).second) continue;
      auto it = tracks_.find(o.id);
      if (it != tracks_.end() &&
          std::hypot(o.cf.x - it->second.hist.back().x, o.cf.y - it->second.hist.back().y) > p_.teleport_m) {
        remember(it->second);
        tracks_.erase(it);
      } else if (it != tracks_.end() && it->second.coming && p_.lost_hold_s > 0.0) {
        const auto& h = it->second.hist.back();
        const double dt = f.t - h.t;
        if (std::hypot(o.cf.x - h.x - it->second.vf.x * dt, o.cf.y - h.y - it->second.vf.y * dt) > p_.lost_jump_m) {
          remember(it->second);
          tracks_.erase(it);
        }
      }
      Track& tr = tracks_[o.id];
      tr.hist.push_back({f.t, o.cf.x, o.cf.y});
      while (tr.hist.size() > 3 && f.t - tr.hist.front().t > p_.vel_window_s + 1e-9) tr.hist.pop_front();
      tr.fix_yaw = f.fix_yaw;
      tr.cls = o.cls;
      tr.c = o.c;
    }
    for (auto it = tracks_.begin(); it != tracks_.end();) {
      if (f.t - it->second.hist.back().t > p_.track_timeout_s) {
        remember(it->second);
        it = tracks_.erase(it);
      } else ++it;
    }
  }
  if (last_t_ < 0.0) { out_.state = "unknown: no data"; return out_; }
  out_.state = "ok";
  if (!in.pose) { out_.state = "unknown: no pose"; return out_; }
  const auto ego = project(*in.pose, in.path);
  if (!ego) { out_.state = "unknown: no path"; return out_; }

  // 보는 띠: 경로 중심과 차량의 실제 옆 위치 사이 전체에 양쪽 여유. 지역 경로계획이 장애물을 비켜 경로를 벗어나 있으면
  // 경로만 볼 때 차 바로 앞의 사람을 놓친다
  const double band_lo = std::min(0.0, ego->lateral), band_hi = std::max(0.0, ego->lateral);
  const auto inBand = [&](double lateral, double half) { return lateral >= band_lo - half && lateral <= band_hi + half; };
  double near_coming_t = -1e9;
  bool unsure = false, passing = false;
  for (auto& [id, tr] : tracks_) {
    out_.around.push_back(tr.c);
    const auto f = project(tr.c, in.path);
    if (!f) continue;
    Person q;
    q.id = id;
    q.gap = f->s - ego->s - p_.front_m;
    q.lateral = f->lateral;
    const double span = tr.hist.back().t - tr.hist.front().t;
    if (tr.hist.size() >= 3 && span >= p_.vel_min_window_s - 1e-9) {
      double mt = 0, mx = 0, my = 0, den = 0, vx = 0, vy = 0;
      for (const auto& h : tr.hist) { mt += h.t; mx += h.x; my += h.y; }
      const double n = static_cast<double>(tr.hist.size());
      mt /= n; mx /= n; my /= n;
      for (const auto& h : tr.hist) {
        den += (h.t - mt) * (h.t - mt);
        vx += (h.t - mt) * (h.x - mx);
        vy += (h.t - mt) * (h.y - my);
      }
      vx /= den; vy /= den;
      const double c = std::cos(tr.fix_yaw), s = std::sin(tr.fix_yaw);   // 고정 프레임 → map
      tr.vf = {vx, vy};
      tr.vm = {c * vx - s * vy, s * vx + c * vy};
      q.v_along = tr.vm.x * f->dir.x + tr.vm.y * f->dir.y;
      q.vel_ok = true;
    }
    // 옆에서 들어오는 사람: 그 사람이 차 폭 띠를 지나는 시간과 차가 그 자리를 지나는 시간이 겹치는가
    if (q.vel_ok && q.gap > -0.3 && q.gap <= p_.side_range_m) {
      const double v_lat = -tr.vm.x * f->dir.y + tr.vm.y * f->dir.x;
      if (std::fabs(v_lat) >= p_.side_walk_speed) {
        const double a = (band_lo - p_.side_half_m - q.lateral) / v_lat, b = (band_hi + p_.side_half_m - q.lateral) / v_lat;
        const double t0 = std::max(0.0, std::min(a, b)), t1 = std::max(a, b);
        const double v = std::max(in.cruise_speed, 0.3);
        const double e0 = std::max(0.0, q.gap) / v, e1 = (q.gap + 2.0 * p_.front_m + 0.5) / v;
        if (t1 >= 0.0 && t0 <= e1 + p_.side_time_margin_s && e0 <= t1 + p_.side_time_margin_s && (!out_.side || q.gap < out_.side->gap)) out_.side = q;
      }
    }
    const bool in_band = inBand(q.lateral, p_.corridor_half_m + (tr.in_way ? p_.corridor_hyst_m : 0.0));
    const bool in_way = in_band && f->s > ego->s && q.gap <= p_.range_m;
    // 서 있는 차 옆을 지나는 중: 뒤끝을 벗어날 때까지는 움직이지 않는다
    if (inBand(q.lateral, p_.corridor_half_m + p_.corridor_hyst_m) && f->s <= ego->s && f->s > ego->s - p_.pass_clear_m &&
        now - tr.coming_t < p_.stand_wait_s) passing = true;
    tr.in_way = in_way;
    const bool coming = in_way && q.vel_ok && q.v_along <= -p_.walk_speed;
    const bool front = in_way && q.vel_ok && !coming;
    auto hold = [&](std::optional<double>& since, bool on) {
      if (!on) { since.reset(); return false; }
      if (!since) since = last_t_;
      return last_t_ - *since >= p_.confirm_s - 1e-9;
    };
    const bool is_coming = hold(tr.oncoming_since, coming);
    if (is_coming) tr.coming_t = now;
    tr.coming = is_coming;
    // 정지 거리 안에서 막 잡혔거나(놓쳤다가 다시, 번호 바뀜) 다가오는 것 같지만 아직 확인 중
    if (in_way && q.gap < p_.stop_gap_m && (!q.vel_ok || (coming && !is_coming))) unsure = true;
    // 방금까지 다가오던 사람이 멈추면 확인 시간을 기다리지 않고 바로 앞사람으로 잇는다 — 그 사이 상한이 풀리지 않게
    const bool recent = now - tr.coming_t < p_.stand_wait_s;
    const bool is_front = hold(tr.ahead_since, front) || (front && recent);
    // 다가오던 사람이 정지 거리 바로 밖에서 멈춰 서고 차가 다가가는 경우도 선다
    if (in_way && recent && q.gap < p_.stop_gap_m) near_coming_t = std::max(near_coming_t, tr.coming_t);
    if (in_way) out_.persons.push_back(q);
    if (is_coming && q.gap <= p_.oncoming_range_m && (!out_.oncoming || q.gap < out_.oncoming->gap)) out_.oncoming = q;
    if (is_front && (!out_.ahead || q.gap < out_.ahead->gap)) out_.ahead = q;
  }

  // 지나가기 전에 사라진 사람: 추적기는 '못 봄'과 '없음'을 구분해 주지 않고, 두 사람이 엇갈리면 번호를 옮겨 붙인다
  bool lost_close = false;
  for (auto it = lost_.begin(); it != lost_.end();) {
    const double dt = last_t_ - it->t;
    const xw::Pt c{it->c.x + it->v.x * dt, it->c.y + it->v.y * dt};
    const auto f = project(c, in.path);
    const bool found = std::any_of(tracks_.begin(), tracks_.end(), [&](const auto& kv) {
      const double age = last_t_ - kv.second.hist.back().t;
      return kv.second.coming && age < 0.15 && std::hypot(kv.second.c.x - c.x, kv.second.c.y - c.y) <= p_.lost_jump_m; });   // 다시 확인됐다(마주 오는 사람일 때만 — 옆의 앞사람을 그 사람으로 착각하지 않게)
    if (!f || dt > p_.lost_hold_s || found || f->s <= ego->s - p_.pass_clear_m ||
        !inBand(f->lateral, p_.corridor_half_m + p_.corridor_hyst_m)) { it = lost_.erase(it); continue; }
    ++out_.lost;
    const double gap = f->s - ego->s - p_.front_m;
    if (gap <= p_.oncoming_range_m) out_.oncoming_cap = p_.oncoming_speed;
    if (gap < p_.stop_gap_m) lost_close = true;
    ++it;
  }
  if (out_.oncoming) {
    out_.oncoming_cap = p_.oncoming_speed;
    if (out_.oncoming->gap < (stop_latched_ ? p_.resume_gap_m : p_.stop_gap_m)) { stop_latched_ = true; stop_t_ = now; }
  }
  // 다가오던 사람이 바로 앞에 멈춰 섰으면 곧바로 다시 다가가지 않고 stand_wait_s 만큼 더 기다린다. 경로 띠에서 비켰거나 지나갔으면
  // 바로 푼다. 누구인지는 따지지 않는다 — 추적 id 가 바뀌거나 뒤에 다른 사람이 있어도 가까이 사람이 있으면 서 있는다.
  if (near_coming_t > -1e8) { stop_latched_ = true; stop_t_ = std::max(stop_t_, near_coming_t); }
  if (stop_latched_) {
    stop_latched_ = now - stop_t_ < p_.stand_wait_s &&
                    (passing || std::any_of(out_.persons.begin(), out_.persons.end(), [&](const Person& q) { return q.gap < p_.resume_gap_m; }));
  }
  // 추적이 계속 끊겨도 영영 묶이지 않게: 1 s 안에 다시 모르게 되면 같은 정지로 이어 세고, unsure_stop_s 가 지나면 풀어 준다
  if (unsure) {
    if (!unsure_since_ || now - unsure_t_ > 1.0) unsure_since_ = now;
    unsure_t_ = now;
  }
  out_.stop = stop_latched_ || lost_close || (unsure && now - *unsure_since_ < p_.unsure_stop_s);

  if (out_.side) {
    out_.side_cap = p_.oncoming_speed;
    if (out_.side->gap < p_.side_stop_gap_m) side_t_ = now;
  }
  out_.side_stop = now - side_t_ < p_.side_release_s;

  if (!out_.ahead || out_.ahead->gap > p_.follow_range_m) follow_v_.reset();
  if (out_.ahead) {
    const Person& a = *out_.ahead;
    if (a.gap <= p_.follow_range_m) {
      const double raw = std::clamp(std::max(0.0, a.v_along) + p_.follow_gain * (a.gap - p_.follow_gap_m),
                                    std::min(p_.follow_min_speed, in.cruise_speed), in.cruise_speed);
      if (!follow_v_) {
        if (raw < p_.follow_start_ratio * in.cruise_speed) { follow_v_ = raw; follow_t_ = now; }
      } else {
        const double dt = std::clamp(now - follow_t_, 0.0, 1.0);
        *follow_v_ += (raw - *follow_v_) * (1.0 - std::exp(-dt / (raw > *follow_v_ ? p_.follow_tau_up_s : p_.follow_tau_down_s)));
        follow_t_ = now;
        if (*follow_v_ >= 0.98 * in.cruise_speed) follow_v_.reset();
      }
      out_.follow_cap = follow_v_;
    }
    // 추월 판단(기록만): 앞사람이 느리고, 옆이 비고, 마주 오는 사람·가까운 차가 없고, 횡단보도 근처가 아님
    char buf[80];
    if (a.v_along >= p_.overtake_slower_ratio * in.cruise_speed) {
      std::snprintf(buf, sizeof(buf), "person not slower (%.1f m/s)", a.v_along);
      out_.overtake_why = buf;
    } else if (in.near_crosswalk) {
      out_.overtake_why = "near crosswalk";
    } else if (!in.side_free) {
      out_.overtake_why = "no free side";
    } else {
      for (const auto& q : out_.persons) {
        if (q.vel_ok && q.v_along <= -p_.walk_speed && q.gap <= p_.overtake_oncoming_clear_m) out_.overtake_why = "oncoming person";
      }
      if (out_.overtake_why.empty() && vehicle_near_) out_.overtake_why = "vehicle near";
      if (out_.overtake_why.empty()) { out_.overtake_ok = true; out_.overtake_why = "clear"; }
    }
  }
  return out_;
}

}  // namespace scv_bt_planner
