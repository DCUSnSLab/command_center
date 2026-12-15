#include "scv_bt_planner/crosswalk_monitor.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <utility>

#include <nlohmann/json.hpp>

namespace scv_bt_planner {

namespace xw {

bool pointInRing(const Pt& p, const Ring& r)
{
  bool in = false;
  const size_t n = r.size();
  if (n < 3) return false;
  for (size_t i = 0, j = n - 1; i < n; j = i++) {
    const Pt& a = r[i];
    const Pt& b = r[j];
    if ((a.y > p.y) != (b.y > p.y)) {
      const double xc = (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x;
      if (p.x < xc) in = !in;
    }
  }
  return in;
}

static double distPointSeg(const Pt& p, const Pt& a, const Pt& b)
{
  const double dx = b.x - a.x, dy = b.y - a.y;
  const double l2 = dx * dx + dy * dy;
  double t = l2 > 0.0 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / l2 : 0.0;
  t = std::clamp(t, 0.0, 1.0);
  return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

double distToRingBoundary(const Pt& p, const Ring& r)
{
  double d = std::numeric_limits<double>::infinity();
  const size_t n = r.size();
  if (n == 0) return d;
  if (n == 1) return std::hypot(p.x - r[0].x, p.y - r[0].y);
  for (size_t i = 0, j = n - 1; i < n; j = i++) d = std::min(d, distPointSeg(p, r[j], r[i]));
  return d;
}

bool inExpanded(const Pt& p, const Ring& r, double margin)
{
  if (pointInRing(p, r)) return true;
  return margin > 0.0 && distToRingBoundary(p, r) <= margin;
}

Box bbox(const Ring& r, double margin)
{
  Box b{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
  for (const auto& p : r) {
    b.x0 = std::min(b.x0, p.x); b.y0 = std::min(b.y0, p.y);
    b.x1 = std::max(b.x1, p.x); b.y1 = std::max(b.y1, p.y);
  }
  b.x0 -= margin; b.y0 -= margin; b.x1 += margin; b.y1 += margin;
  return b;
}

std::optional<double> projectS(const Pt& p, const std::vector<Pt>& line)
{
  if (line.size() < 2) return std::nullopt;
  double best_d = std::numeric_limits<double>::infinity(), best_s = 0.0, s0 = 0.0;
  for (size_t i = 0; i + 1 < line.size(); ++i) {
    const Pt& a = line[i];
    const Pt& b = line[i + 1];
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double l2 = dx * dx + dy * dy;
    const double len = std::sqrt(l2);
    double t = l2 > 0.0 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / l2 : 0.0;
    t = std::clamp(t, 0.0, 1.0);
    const double d = std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
    if (d < best_d - 1e-9) { best_d = d; best_s = s0 + t * len; }
    s0 += len;
  }
  return best_s;
}

std::vector<Crossing> crossings(const std::vector<Pt>& line, const Ring& r)
{
  std::vector<Crossing> out;
  const size_t n = r.size();
  if (line.size() < 2 || n < 3) return out;
  // 1) 모든 변 교차의 s 를 모은다
  struct Hit { double s; Pt p; Pt dir; };
  std::vector<Hit> hits;
  std::vector<double> seg_s0(line.size(), 0.0);
  double s0 = 0.0;
  for (size_t i = 0; i + 1 < line.size(); ++i) {
    seg_s0[i] = s0;
    const Pt& a = line[i];
    const Pt& b = line[i + 1];
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double len = std::hypot(dx, dy);
    if (len <= 1e-9) continue;
    const Pt dir{dx / len, dy / len};
    for (size_t k = 0, j = n - 1; k < n; j = k++) {
      const Pt& c = r[j];
      const Pt& d = r[k];
      const double ex = d.x - c.x, ey = d.y - c.y;
      const double den = dx * ey - dy * ex;
      if (std::fabs(den) < 1e-12) continue;   // 평행(겹침은 무시 — 중점 판정이 처리)
      const double t = ((c.x - a.x) * ey - (c.y - a.y) * ex) / den;
      const double u = ((c.x - a.x) * dy - (c.y - a.y) * dx) / den;
      if (t < 0.0 || t > 1.0 || u < 0.0 || u > 1.0) continue;
      hits.push_back({s0 + t * len, Pt{a.x + t * dx, a.y + t * dy}, dir});
    }
    s0 += len;
  }
  const double total = s0;
  std::sort(hits.begin(), hits.end(), [](const Hit& x, const Hit& y) { return x.s < y.s; });
  // 꼭짓점 통과로 생긴 중복 제거
  std::vector<Hit> uniq;
  for (const auto& h : hits) {
    if (uniq.empty() || h.s - uniq.back().s > 1e-6) uniq.push_back(h);
  }
  // 2) 구간 중점의 안/밖으로 진입·진출 판정 (접선·꼭짓점 스침에 강하다)
  auto pointAt = [&](double s) {
    for (size_t i = 0; i + 1 < line.size(); ++i) {
      const double len = std::hypot(line[i + 1].x - line[i].x, line[i + 1].y - line[i].y);
      if (s <= seg_s0[i] + len || i + 2 == line.size()) {
        const double t = len > 0.0 ? std::clamp((s - seg_s0[i]) / len, 0.0, 1.0) : 0.0;
        return Pt{line[i].x + t * (line[i + 1].x - line[i].x), line[i].y + t * (line[i + 1].y - line[i].y)};
      }
    }
    return line.back();
  };
  auto dirAt = [&](double s) {
    for (size_t i = 0; i + 1 < line.size(); ++i) {
      const double dx = line[i + 1].x - line[i].x, dy = line[i + 1].y - line[i].y;
      const double len = std::hypot(dx, dy);
      if ((s <= seg_s0[i] + len || i + 2 == line.size()) && len > 1e-9) return Pt{dx / len, dy / len};
    }
    return Pt{1.0, 0.0};
  };
  bool prev_in = pointInRing(line.front(), r);
  if (prev_in) out.push_back({0.0, true, line.front(), dirAt(0.0)});
  for (size_t i = 0; i < uniq.size(); ++i) {
    const double next_s = (i + 1 < uniq.size()) ? uniq[i + 1].s : total;
    const double mid = 0.5 * (uniq[i].s + next_s);
    const bool in = (next_s - uniq[i].s > 1e-9) ? pointInRing(pointAt(mid), r) : prev_in;
    if (in != prev_in) out.push_back({uniq[i].s, in, uniq[i].p, uniq[i].dir});
    prev_in = in;
  }
  return out;
}

bool parseDetectionText(const std::string& text, std::string* cls, std::string* id)
{
  // 끝 공백 제거 후 마지막 공백 기준으로 "<ClassName> <track_id>"
  size_t end = text.find_last_not_of(" \t\r\n");
  if (end == std::string::npos) return false;
  const std::string t = text.substr(0, end + 1);
  const size_t sp = t.find_last_of(" \t");
  if (sp == std::string::npos || sp == 0) return false;
  std::string c = t.substr(0, sp);
  const size_t cend = c.find_last_not_of(" \t");
  if (cend == std::string::npos) return false;
  c = c.substr(0, cend + 1);
  const size_t cb = c.find_first_not_of(" \t");
  c = c.substr(cb);
  const std::string i = t.substr(sp + 1);
  if (i.empty()) return false;
  if (cls) *cls = c;
  if (id) *id = i;
  return true;
}

static std::string lower(std::string s)
{
  for (auto& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

bool classMatches(const std::string& cls, const std::vector<std::string>& classes)
{
  const std::string l = lower(cls);
  for (const auto& c : classes) {
    if (lower(c) == l) return true;
  }
  return false;
}

bool inFov(const Pt& p, double half_fov_rad, double rmin, double rmax)
{
  const double r = std::hypot(p.x, p.y);
  if (r < rmin || r > rmax || r <= 0.0) return false;
  return std::fabs(std::atan2(p.y, p.x)) <= half_fov_rad;
}

std::vector<Pt> aboveLocalGround(const std::vector<Pt3>& pts, double cell, double min_h, double max_h)
{
  std::vector<Pt> out;
  out.reserve(pts.size());
  if (cell <= 0.0 || min_h <= 0.0) {
    for (const auto& p : pts) out.push_back({p.x, p.y});
    return out;
  }
  if (pts.empty()) return out;
  double x0 = pts[0].x, y0 = pts[0].y, x1 = x0, y1 = y0;
  for (const auto& p : pts) {
    x0 = std::min(x0, p.x); y0 = std::min(y0, p.y); x1 = std::max(x1, p.x); y1 = std::max(y1, p.y);
  }
  const long W = static_cast<long>(std::floor((x1 - x0) / cell)) + 1;
  const long Hh = static_cast<long>(std::floor((y1 - y0) / cell)) + 1;
  if (W <= 0 || Hh <= 0 || W * Hh > 4000000L) {   // 비정상 범위(먼 외톨이 점 등) — 필터 없이 돌려준다
    for (const auto& p : pts) out.push_back({p.x, p.y});
    return out;
  }
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> zmin(static_cast<size_t>(W * Hh), inf);
  auto idx = [&](const Pt3& p, long* cx, long* cy) {
    *cx = std::min(W - 1, static_cast<long>(std::floor((p.x - x0) / cell)));
    *cy = std::min(Hh - 1, static_cast<long>(std::floor((p.y - y0) / cell)));
  };
  for (const auto& p : pts) {
    long cx, cy;
    idx(p, &cx, &cy);
    double& z = zmin[static_cast<size_t>(cy * W + cx)];
    z = std::min(z, p.z);
  }
  for (const auto& p : pts) {
    long cx, cy;
    idx(p, &cx, &cy);
    double g = inf;
    for (long dy = -1; dy <= 1; ++dy) {
      for (long dx = -1; dx <= 1; ++dx) {
        const long ax = cx + dx, ay = cy + dy;
        if (ax < 0 || ay < 0 || ax >= W || ay >= Hh) continue;
        g = std::min(g, zmin[static_cast<size_t>(ay * W + ax)]);
      }
    }
    const double h = p.z - g;
    if (h >= min_h && h <= max_h) out.push_back({p.x, p.y});
  }
  return out;
}

}  // namespace xw

using xw::Pt;

const char* CrosswalkMonitor::stateName(State s)
{
  switch (s) {
    case State::NONE: return "NONE";
    case State::APPROACH: return "APPROACH";
    case State::STOPPED: return "STOPPED";
    case State::CROSSING: return "CROSSING";
  }
  return "?";
}

int CrosswalkMonitor::findPoly(const std::string& id) const
{
  for (size_t i = 0; i < polys_.size(); ++i) {
    if (polys_[i].id == id) return static_cast<int>(i);
  }
  return -1;
}

void CrosswalkMonitor::setPolygons(std::vector<Polygon> polys)
{
  const std::string cur = (target_ >= 0 && target_ < static_cast<int>(polys_.size())) ? polys_[target_].id : "";
  polys_ = std::move(polys);
  target_ = cur.empty() ? -1 : findPoly(cur);
  if (state_ != State::NONE && target_ < 0) {
    state_ = State::NONE;
    clear_since_.reset();
    last_assist_t_.reset();
    entered_ = false;
    exit_.reset();
    clearRoad();
  }
}

void CrosswalkMonitor::resetPath()
{
  state_ = State::NONE;
  target_ = -1;
  done_.clear();
  clear_since_.reset();
  last_assist_t_.reset();
  entered_ = false;
  exit_.reset();
  clearRoad();
}

void CrosswalkMonitor::clearRoad()
{
  road_.reset();
  tracks_.clear();
  cells_.clear();
  road_last_t_ = -1.0;
  road_known_ = false;
  yield_ = false;
  yield_clear_since_.reset();
  go_logged_.clear();
}

void CrosswalkMonitor::setRoad(const Candidate& c)
{
  RoadFrame f;
  f.o = c.entry.p;
  f.dir = c.entry.dir;
  f.u0 = f.v0 = std::numeric_limits<double>::infinity();
  f.u1 = f.v1 = -std::numeric_limits<double>::infinity();
  for (const auto& q : polys_[c.idx].ring) {
    f.u0 = std::min(f.u0, f.u(q)); f.u1 = std::max(f.u1, f.u(q));
    f.v0 = std::min(f.v0, f.v(q)); f.v1 = std::max(f.v1, f.v(q));
  }
  road_ = f;
}

std::optional<CrosswalkMonitor::RoadFrame> CrosswalkMonitor::roadWatch() const
{
  if (!p_.watch_vehicles || state_ == State::NONE) return std::nullopt;
  return road_;
}

bool CrosswalkMonitor::inRoadWatch(const Pt& p, double slack) const
{
  if (!road_) return false;
  const double u = road_->u(p), v = road_->v(p);
  return u >= road_->u0 + p_.car_edge_margin_m - slack && u <= road_->u1 - p_.car_edge_margin_m + slack &&
         v >= road_->v0 - p_.car_watch_range_m - slack && v <= road_->v1 + p_.car_watch_range_m + slack;
}

// 차도 점 → 격자 군집 → 추적(가까운 것끼리 연결) → 도로 방향 속도. 새 점군(road_t 가 바뀜)일 때만 갱신한다.
// 기준 위치: 물체가 경로 한쪽에만 있으면 경로에 가까운 쪽 끝(다가오는 차의 앞면 — 보이는 범위가 변해도 안정),
// 경로에 걸쳐 있으면 중심. 기준이 바뀌는 순간에는 이력을 비우고 직전 속도를 유지한다.
void CrosswalkMonitor::updateRoad(const Input& in)
{
  out_.cars.clear();
  out_.road_tracks = 0;
  if (!p_.watch_vehicles) { out_.road = "off"; return; }
  if (state_ == State::NONE || !road_) {
    tracks_.clear();
    road_known_ = false;
    road_last_t_ = -1.0;
    out_.road = "unknown: no road frame";
    return;
  }
  if (in.road_t < 0.0) {
    tracks_.clear();
    road_known_ = false;
    road_last_t_ = -1.0;
    out_.road = "unknown: " + (in.road_unknown.empty() ? std::string("no data") : in.road_unknown);
    return;
  }
  const RoadFrame& f = *road_;
  if (in.road_t != road_last_t_) {
    const double t = in.road_t;
    if (road_last_t_ >= 0.0 && t < road_last_t_) { tracks_.clear(); cells_.clear(); }   // 시각이 되돌아감(재생 반복 등)
    road_last_t_ = t;
    // 군집
    struct Cl { double su = 0, sv = 0, vmin = 1e18, vmax = -1e18, umin = 1e18, umax = -1e18; int n = 0; std::vector<std::pair<int, int>> keys; };
    const double cell = std::max(p_.car_cluster_cell_m, 0.05);
    const double r2 = p_.self_radius_m * p_.self_radius_m;
    std::map<std::pair<int, int>, std::vector<std::pair<double, double>>> grid;
    for (const auto& q : in.road_pts) {
      if (!inRoadWatch(q)) continue;
      if (in.pose) {
        const double dx = q.x - in.pose->x, dy = q.y - in.pose->y;
        if (dx * dx + dy * dy <= r2) continue;
      }
      const double u = f.u(q), v = f.v(q);
      grid[{static_cast<int>(std::floor(u / cell)), static_cast<int>(std::floor(v / cell))}].emplace_back(u, v);
    }
    // 칸 점유 이력: 움직이는 물체의 맨 앞은 방금까지 비어 있던 칸으로 들어간다. 서 있는 물체의 보이는 부분이
    // 시점 변화로 미끄러질 때(스치는 각도의 옆면 등)는 이미 채워져 있던 칸 안에서 움직인다 — 이것으로 가른다.
    for (const auto& kv : grid) {
      auto it = cells_.find(kv.first);
      if (it == cells_.end() || t - it->second.second > p_.car_cell_gap_s) cells_[kv.first] = {t, t};
      else it->second.second = t;
    }
    for (auto it = cells_.begin(); it != cells_.end();) {
      if (t - it->second.second > p_.car_cell_gap_s) it = cells_.erase(it);
      else ++it;
    }
    std::vector<Cl> cls;
    std::set<std::pair<int, int>> seen;
    for (const auto& kv : grid) {
      if (seen.count(kv.first)) continue;
      Cl c;
      std::vector<std::pair<int, int>> stack{kv.first};
      seen.insert(kv.first);
      while (!stack.empty()) {
        const auto k = stack.back();
        stack.pop_back();
        c.keys.push_back(k);
        for (const auto& uv : grid[k]) {
          c.su += uv.first; c.sv += uv.second; ++c.n;
          c.vmin = std::min(c.vmin, uv.second); c.vmax = std::max(c.vmax, uv.second);
          c.umin = std::min(c.umin, uv.first); c.umax = std::max(c.umax, uv.first);
        }
        for (int a = -1; a <= 1; ++a) {
          for (int b = -1; b <= 1; ++b) {
            const std::pair<int, int> nk{k.first + a, k.second + b};
            if (grid.find(nk) == grid.end() || seen.count(nk)) continue;
            seen.insert(nk);
            stack.push_back(nk);
          }
        }
      }
      if (c.n >= p_.car_cluster_min_points) cls.push_back(c);
    }
    // 연결: (추적, 군집) 거리 오름차순으로 탐욕 배정
    struct Pair { double d; size_t ti, ci; };
    std::vector<Pair> pairs;
    for (size_t ti = 0; ti < tracks_.size(); ++ti) {
      const Track& tr = tracks_[ti];
      const double pv = tr.v + (tr.vel_ok ? tr.vel * (t - tr.last_t) : 0.0);
      for (size_t ci = 0; ci < cls.size(); ++ci) {
        const double d = std::hypot(cls[ci].su / cls[ci].n - tr.u, cls[ci].sv / cls[ci].n - pv);
        if (d <= p_.car_track_gate_m) pairs.push_back({d, ti, ci});
      }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.d < b.d; });
    std::vector<int> t_of(tracks_.size(), -1), c_of(cls.size(), -1);
    for (const auto& pr : pairs) {
      if (t_of[pr.ti] >= 0 || c_of[pr.ci] >= 0) continue;
      t_of[pr.ti] = static_cast<int>(pr.ci);
      c_of[pr.ci] = static_cast<int>(pr.ti);
    }
    const double band0 = f.v0 - p_.car_band_margin_m, band1 = f.v1 + p_.car_band_margin_m;
    auto apply = [&](Track& tr, const Cl& c) {
      tr.u = c.su / c.n; tr.v = c.sv / c.n; tr.vmin = c.vmin; tr.vmax = c.vmax;
      // 차로(u 범위)는 추적 동안 본 범위의 합집합 — 가까워지며 보이는 면이 바뀌어도 차로 추정이 흔들리지 않게
      if (tr.hist.empty()) { tr.umin = c.umin; tr.umax = c.umax; }
      else { tr.umin = std::min(tr.umin, c.umin); tr.umax = std::max(tr.umax, c.umax); }
      const int mode = c.vmin > 0.0 ? 1 : (c.vmax < 0.0 ? -1 : 0);
      tr.mode = mode;
      tr.hist.push_back({t, c.vmin, c.vmax});
      // 창 밖이어도 샘플 3개까지 남긴다 — 가림으로 프레임이 빠지면 창에 3개가 안 모여 판정 불가가 되고, 아래 리셋이
      // 확정을 풀었다(12-10 검토: 듬성한 가림이 반복되면 확정이 영영 안 돼 다가오는 차 앞에서 출발). 트래커 경로와 같은 규칙.
      while (tr.hist.size() > 3 && t - tr.hist.front().t > p_.car_vel_window_s + 1e-9) tr.hist.pop_front();
      const double span = t - tr.hist.front().t;
      bool rigid = false;
      bool determined = false;   // 이번 창으로 '움직임/아님'을 판정할 수 있었나(샘플 3개 이상, 창 길이 충분)
      if (span >= p_.car_vel_min_window_s - 1e-9 && span > 0.0) {
        determined = tr.hist.size() >= 3;
        // 양 끝의 속도를 따로 잰다. 실제로 움직이는 물체는 양 끝이 같은 쪽으로 움직이고, 서 있는 물체의 보이는 범위가
        // 변할 때(가림·조각남)는 한쪽 끝만 움직인다 — 후자를 차량으로 세지 않는다(12-08 Isaac f_car_stops 오판).
        const double lo = (c.vmin - tr.hist.front().vmin) / span, hi = (c.vmax - tr.hist.front().vmax) / span;
        const double near = mode > 0 ? lo : hi, far = mode > 0 ? hi : lo;
        tr.vel = mode == 0 ? 0.5 * (lo + hi) : near;
        tr.vel_ok = true;
        // 먼 끝이 감시 띠 경계에 닿아 있으면(차가 띠로 들어오는 중) 먼 끝은 경계에 잘려 멈춰 보인다 — 가까운 끝만 본다
        const bool clipped = mode > 0 ? c.vmax >= f.v1 + p_.car_watch_range_m - 0.5
                                      : (mode < 0 && c.vmin <= f.v0 - p_.car_watch_range_m + 0.5);
        rigid = clipped || (lo * hi > 0.0 && std::min(std::fabs(lo), std::fabs(hi)) >= 0.5 * p_.car_min_speed);
        (void)far;
        // 꾸준함: 구간 앞 절반과 뒤 절반이 모두 같은 쪽으로 움직여야 한다 — 추적이 옆 물체로 옮겨 붙을 때의 한 번 튐을 거른다
        if (rigid && tr.hist.size() >= 3) {
          const auto& a0 = tr.hist.front();
          const auto& am = tr.hist[tr.hist.size() / 2];
          auto pos = [&](double vmin, double vmax) { return mode == 0 ? 0.5 * (vmin + vmax) : (mode > 0 ? vmin : vmax); };
          const double d1 = pos(am.vmin, am.vmax) - pos(a0.vmin, a0.vmax), d2 = pos(c.vmin, c.vmax) - pos(am.vmin, am.vmax);
          const double t1 = am.t - a0.t, t2 = t - am.t;
          if (t1 <= 0.0 || t2 <= 0.0 || d1 * d2 <= 0.0 ||
              std::min(std::fabs(d1 / t1), std::fabs(d2 / t2)) < 0.5 * p_.car_min_speed) rigid = false;
        } else {
          rigid = false;
        }
      }
      tr.last_t = t;
      if (rigid) {
        int lead = 0;
        bool first = true;
        for (const auto& k : c.keys) {
          if (first || (tr.vel > 0.0 ? k.second > lead : k.second < lead)) { lead = k.second; first = false; }
        }
        for (const auto& k : c.keys) {
          if (k.second != lead) continue;
          const auto it = cells_.find(k);
          if (it != cells_.end() && t - it->second.first >= p_.car_fresh_s) { rigid = false; break; }
        }
      }
      const bool moving = tr.vel_ok && rigid && std::fabs(tr.vel) >= p_.car_min_speed;
      const bool toward = mode != 0 && mode * tr.vel < 0.0;
      const bool in_band = c.vmax >= band0 && c.vmin <= band1;
      // 확정된 차는 판정 불가 창에서 풀지 않는다 — 판정 가능한 창이 '안 움직임'을 보여야 푼다
      if (determined || tr.hazard_hits < p_.car_confirm_hits)
        tr.hazard_hits = (moving && (toward || in_band)) ? tr.hazard_hits + 1 : 0;
    };
    for (size_t ti = 0; ti < tracks_.size(); ++ti) {
      if (t_of[ti] >= 0) apply(tracks_[ti], cls[t_of[ti]]);
    }
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [&](const Track& tr) {
                                   const bool confirmed = tr.hazard_hits >= p_.car_confirm_hits;
                                   return t - tr.last_t > (confirmed ? std::max(p_.car_track_timeout_s,
                                                                                p_.car_confirmed_timeout_s)
                                                                     : p_.car_track_timeout_s);
                                 }),
                  tracks_.end());
    for (size_t ci = 0; ci < cls.size(); ++ci) {
      if (c_of[ci] >= 0) continue;
      Track tr;
      tr.id = next_track_id_++;
      tr.mode = cls[ci].vmin > 0.0 ? 1 : (cls[ci].vmax < 0.0 ? -1 : 0);
      apply(tr, cls[ci]);
      tracks_.push_back(tr);
    }
    road_known_ = true;
  }
  out_.road = road_known_ ? "ok" : "unknown: no data";
  out_.road_tracks = static_cast<int>(tracks_.size());
  for (const auto& tr : tracks_) {
    if (tr.hazard_hits < p_.car_confirm_hits) continue;
    Car car;
    car.id = tr.id;
    // 이번 점군에 안 보인 확정 차는 마지막으로 본 범위 + 속도·경과(최신 점군 stamp 까지)로 민다 — 멈춘 자리에 두면
    // 다가오는 차가 실제보다 멀리 보인다(트래커 경로 C7 과 같은 규칙)
    const double dv = tr.vel_ok ? tr.vel * std::max(road_last_t_ - tr.last_t, 0.0) : 0.0;
    car.speed = tr.vel;
    car.u0 = tr.umin; car.u1 = tr.umax;
    // 보이는 폭이 가정 폭보다 좁고 먼 쪽 끝이 감시 띠 먼 가장자리(u1 - edge_margin)에 닿아 있으면 그 끝은 띠에 잘린 것 —
    // 가까운 쪽 끝(경로를 향한 면, 실측)을 기준으로 먼 쪽으로만 넓힌다. assessCars 의 대칭 확장은 잘린 폭의 절반만큼
    // 차로를 차량 쪽으로 당겨 'go'(이미 차로 안)가 일찍 켜졌다(12-10 검토: cross_speed 1.0 에서 먼 차로 차 앞으로 주행).
    {
      const double tol = 0.5 * std::max(p_.car_cluster_cell_m, 0.05);
      const bool clip_lo = car.u0 <= f.u0 + p_.car_edge_margin_m + tol;
      const bool clip_hi = car.u1 >= f.u1 - p_.car_edge_margin_m - tol;
      if (car.u1 - car.u0 < p_.car_assumed_width_m && clip_hi && !clip_lo) car.u1 = car.u0 + p_.car_assumed_width_m;
    }
    car.vmin = tr.vmin + dv; car.vmax = tr.vmax + dv;
    // 표시용 v(가까운 끝)는 민 범위로 다시 고른다 — 경로를 지나간 뒤에도 옛 방향의 끝을 내던 것(판정에는 vmin/vmax 만 쓴다)
    const int omode = car.vmin > 0.0 ? 1 : (car.vmax < 0.0 ? -1 : 0);
    car.v = omode > 0 ? car.vmin : (omode < 0 ? car.vmax : tr.v + dv);
    out_.cars.push_back(car);
  }
}

// 건너는 중 차마다 충돌 예상(12-08 세분화). 차도 좌표에서 차량은 +u 로, 차는 v 방향으로 움직인다.
//   차로 L = 차의 u 범위(보이는 폭이 좁으면 car_assumed_width_m 로 넓힘). 차량 차체 = u_e ± self_radius_m.
//   이미 차로 안: 지금 멈춰도(정지 거리 포함) 차체 앞끝이 L 에서 car_commit_margin_m 를 못 떨어짐 → "go"(계속 주행)
//   차로를 지남: 차체 뒤끝이 L + 여유를 벗어남 → "clear"
//   차로 앞: 차량이 L(±여유)을 지나는 시간 [te_in, te_out] 과 차가 경로 띠(±(반경+여유))를 지나는 시간 [t_in, t_out] 이
//           car_time_margin_s 여유 안에서 겹침 → "stop", 아니면 "clear"
// 차량 속도 = 현재 속도(움직이는 중), 정지·출발 직후·미상이면 cross_speed(가려는 속도).
bool CrosswalkMonitor::assessCars(const Input& in)
{
  bool stop = false;
  if (!p_.cross_yield_predict || !in.pose || !road_) {
    for (auto& c : out_.cars) c.act = "stop";
    return !out_.cars.empty();
  }
  const double r = p_.self_radius_m, m = p_.car_conflict_margin_m;
  const double ue = road_->u(*in.pose);
  const double v_now = in.speed ? std::fabs(*in.speed) : p_.cross_speed;
  const double v_plan = (in.speed && !yield_ && v_now > 0.5 * p_.cross_speed) ? v_now : p_.cross_speed;
  const double d_stop = v_now * p_.ego_react_s + v_now * v_now / (2.0 * std::max(p_.ego_decel, 0.1));
  const double h = r + m;
  for (auto& c : out_.cars) {
    double l0 = c.u0, l1 = c.u1;
    if (l1 - l0 < p_.car_assumed_width_m) {
      const double e = 0.5 * (p_.car_assumed_width_m - (l1 - l0));
      l0 -= e; l1 += e;
    }
    c.u0 = l0; c.u1 = l1;
    // 차가 경로 띠 [-h, h] 를 지나는 시간
    const double sp = std::max(std::fabs(c.speed), 1e-3);
    double a = c.vmin, b = c.vmax;
    if (c.speed < 0.0) b = std::max(b, a + p_.car_assumed_length_m);
    else a = std::min(a, b - p_.car_assumed_length_m);
    const double t_in = c.speed < 0.0 ? (a - h) / sp : (-h - b) / sp;
    const double t_out = c.speed < 0.0 ? (b + h) / sp : (h - a) / sp;
    c.t_in = std::max(t_in, 0.0);
    c.t_out = t_out;
    if (t_out < 0.0) { c.act = "clear"; continue; }                 // 이미 경로를 지나감
    if (ue - r > l1 + m) { c.act = "clear"; continue; }             // 차량이 그 차로를 지남
    if (ue + r + d_stop > l0 - p_.car_commit_margin_m) { c.act = "go"; continue; }   // 이미 차로 안 → 주행 우선
    const double te_in = (l0 - m - r - ue) / v_plan, te_out = (l1 + m + r - ue) / v_plan;
    const bool overlap = te_in - p_.car_time_margin_s <= t_out && c.t_in <= te_out + p_.car_time_margin_s;
    c.act = overlap ? "stop" : "clear";
    stop = stop || overlap;
  }
  return stop;
}

std::string CrosswalkMonitor::carsText() const
{
  std::string s;
  char buf[64];
  for (const auto& c : out_.cars) {
    std::snprintf(buf, sizeof(buf), "%s#%d %+.1fm %+.1fm/s", s.empty() ? "" : ", ", c.id, c.v, c.speed);
    s += buf;
    if (!c.act.empty()) {
      std::snprintf(buf, sizeof(buf), " lane[%.1f,%.1f] t[%.1f,%.1f] %s", c.u0, c.u1, c.t_in, c.t_out, c.act.c_str());
      s += buf;
    }
  }
  return s;
}

const CrosswalkMonitor::Polygon* CrosswalkMonitor::watchPolygon() const
{
  if (state_ == State::NONE || target_ < 0 || target_ >= static_cast<int>(polys_.size())) return nullptr;
  return &polys_[target_];
}

bool CrosswalkMonitor::inOccupancyArea(const Pt& p) const
{
  const Polygon* w = watchPolygon();
  return w && xw::inExpanded(p, w->ring, p_.occupancy_margin_m);
}

bool CrosswalkMonitor::inApproachArea(const Pt& p) const
{
  const Polygon* w = watchPolygon();
  return w && xw::inExpanded(p, w->ring, p_.approach_margin_m);
}

int CrosswalkMonitor::countOccupancy(const std::vector<Pt>& pts, const std::optional<Pt>& self) const
{
  const Polygon* w = watchPolygon();
  if (!w) return 0;
  const xw::Box b = xw::bbox(w->ring, p_.occupancy_margin_m);
  const double r2 = p_.self_radius_m * p_.self_radius_m;
  int n = 0;
  for (const auto& p : pts) {
    if (!b.contains(p)) continue;
    if (self) {
      const double dx = p.x - self->x, dy = p.y - self->y;
      if (dx * dx + dy * dy <= r2) continue;
    }
    if (xw::inExpanded(p, w->ring, p_.occupancy_margin_m)) ++n;
  }
  return n;
}

double CrosswalkMonitor::watchCoverage(const std::function<bool(const Pt&)>& covered, double step) const
{
  const Polygon* w = watchPolygon();
  if (!w) return 1.0;
  step = std::max(step, 0.02);
  const xw::Box b = xw::bbox(w->ring, p_.occupancy_margin_m);
  int total = 0, ok = 0;
  for (double y = b.y0 + 0.5 * step; y < b.y1; y += step) {
    for (double x = b.x0 + 0.5 * step; x < b.x1; x += step) {
      const Pt p{x, y};
      if (!xw::inExpanded(p, w->ring, p_.occupancy_margin_m)) continue;
      ++total;
      if (covered(p)) ++ok;
    }
  }
  return total > 0 ? static_cast<double>(ok) / total : 1.0;
}

double CrosswalkMonitor::watchMaxRange(const Pt& from) const
{
  const Polygon* w = watchPolygon();
  if (!w) return 0.0;
  double d = 0.0;
  for (const auto& q : w->ring) d = std::max(d, std::hypot(q.x - from.x, q.y - from.y));
  return d + p_.occupancy_margin_m;
}

std::optional<CrosswalkMonitor::Candidate> CrosswalkMonitor::findCandidate(const Input& in, int only_idx) const
{
  if (!in.pose || in.path.size() < 2) return std::nullopt;
  const auto sv = xw::projectS(*in.pose, in.path);
  if (!sv) return std::nullopt;
  std::optional<Candidate> best;
  for (int i = 0; i < static_cast<int>(polys_.size()); ++i) {
    if (only_idx >= 0 && i != only_idx) continue;
    const Polygon& pg = polys_[i];
    if (only_idx < 0 && done_.count(pg.id)) continue;
    if (pg.ring.size() < 3) continue;
    if (xw::pointInRing(*in.pose, pg.ring)) continue;   // 이미 안 — 횡단보도 위에서 새로 세우지 않는다
    const auto cs = xw::crossings(in.path, pg.ring);
    for (size_t k = 0; k < cs.size(); ++k) {
      if (!cs[k].entry) continue;
      if (cs[k].s < *sv) continue;                        // 차량 뒤쪽 진입은 무시
      if (cs[k].s - *sv > p_.lookahead_m) break;
      if (!best || cs[k].s < best->s_entry) {
        Candidate c{i, cs[k].s, *sv, std::nullopt, cs[k]};
        if (k + 1 < cs.size() && !cs[k + 1].entry) c.exit = cs[k + 1];
        best = c;
      }
      break;
    }
  }
  return best;
}

void CrosswalkMonitor::enter(State s, double now, const std::string& why)
{
  char buf[320];
  const std::string pid = (target_ >= 0 && target_ < static_cast<int>(polys_.size())) ? polys_[target_].id : "-";
  std::snprintf(buf, sizeof(buf), "%s -> %s poly=%s: %s", stateName(state_), stateName(s), pid.c_str(), why.c_str());
  out_.log.emplace_back(buf);
  state_ = s;
  if (s == State::STOPPED) {
    stop_t_ = now;
    still_t_.reset();
    speed_fallback_logged_ = false;
    clear_since_.reset();
    last_assist_t_.reset();
  }
  if (s == State::CROSSING) {
    entered_ = false;
    yield_ = false;
    yield_clear_since_.reset();
  }
}

const CrosswalkMonitor::Output& CrosswalkMonitor::update(double now, const Input& in)
{
  out_.hold = false;
  out_.speed_cap.reset();
  out_.assist = false;
  out_.assist_msg.clear();
  out_.log.clear();
  out_.dist_to_stop.reset();
  out_.peds.clear();
  out_.occ_points = in.occ_points;
  out_.vision = in.vision;
  const int sig = (p_.use_signal && in.signal >= 1 && in.signal <= 3) ? in.signal : 0;
  out_.signal = sig == 1 ? "red" : (sig == 2 ? "yellow" : (sig == 3 ? "green" : "none"));
  out_.occ_unknown = in.occ_points < 0 ? (in.occ_unknown.empty() ? std::string("unknown") : in.occ_unknown) : "";
  out_.stopped_s = 0.0;
  out_.still_s = 0.0;
  out_.cars.clear();
  out_.road_tracks = 0;
  out_.road = p_.watch_vehicles ? "" : "off";
  out_.yield = false;
  out_.yield_s = 0.0;

  if (!active()) {
    if (state_ != State::NONE) enter(State::NONE, now, p_.enable ? "no crosswalk polygons" : "disabled");
    target_ = -1;
    clearRoad();
    out_.state = state_;
    out_.poly_id.clear();
    return out_;
  }

  char why[256];
  auto peds_in_area = [&]() {
    std::vector<std::string> v;
    if (!p_.use_detections) return v;
    for (const auto& d : in.detections) {
      if (inApproachArea(d.p)) v.push_back(d.id);
    }
    return v;
  };

  if (state_ == State::NONE) {
    const auto c = findCandidate(in, -1);
    if (c) {
      const double d = c->s_entry - p_.stop_offset_m - c->s_vehicle;
      out_.dist_to_stop = d;
      if (d <= p_.slow_dist_m) {
        target_ = c->idx;
        std::snprintf(why, sizeof(why), "dist_to_stop=%.2f m <= slow_dist %.1f", d, p_.slow_dist_m);
        enter(State::APPROACH, now, why);
        clearRoad();
        setRoad(*c);
      }
    }
  }

  if (state_ == State::APPROACH) {
    const auto c = findCandidate(in, target_);
    if (c) {
      setRoad(*c);
      const double d = c->s_entry - p_.stop_offset_m - c->s_vehicle;
      out_.dist_to_stop = d;
      if (d <= p_.stop_tolerance_m) {
        out_.peds = peds_in_area();
        std::string ids;
        for (const auto& s : out_.peds) ids += (ids.empty() ? "" : ",") + s;
        std::snprintf(why, sizeof(why), "dist_to_stop=%.2f m <= tol %.2f%s (occ=%d peds=[%s])", d, p_.stop_tolerance_m,
                      d < -p_.stop_tolerance_m ? " (passed)" : "", in.occ_points, ids.c_str());
        enter(State::STOPPED, now, why);
      }
    } else if (in.pose && xw::pointInRing(*in.pose, polys_[target_].ring)) {
      enter(State::STOPPED, now, "vehicle already inside polygon (overshoot) — hold and check");
    } else if (in.pose && in.path.size() >= 2) {
      enter(State::NONE, now, "entry no longer ahead on path");
      target_ = -1;
      clearRoad();
    }
    // pose/path 미상이면 APPROACH 유지
  }

  updateRoad(in);   // 차도 물체 추적(APPROACH 부터 — 정지선에 서기 전에 속도가 잡히도록)
  const bool road_clear = !p_.watch_vehicles || (road_known_ && out_.cars.empty());

  if (state_ == State::STOPPED) {
    out_.hold = true;
    // 정지 중에도 출발 속도(cross_speed) 상한을 유지 — CROSSING 전환 틱에 상한 없는 프로필이 잠깐 나가지 않게
    out_.speed_cap = p_.cross_speed;
    out_.stopped_s = now - stop_t_;
    // min_stop_s 는 차량이 실제로 멈춘 시점부터. 속도 미상이면 명령 시점부터(폴백, 1회 기록).
    if (in.speed) {
      if (std::fabs(*in.speed) < p_.stopped_speed_eps) {
        if (!still_t_) still_t_ = now;
      } else {
        still_t_.reset();   // 아직 감속 중(또는 다시 움직임)
      }
    } else {
      if (!still_t_) still_t_ = stop_t_;
      if (!speed_fallback_logged_) {
        out_.log.push_back("STOPPED: vehicle speed unknown — min_stop counted from stop command");
        speed_fallback_logged_ = true;
      }
    }
    out_.still_s = still_t_ ? now - *still_t_ : 0.0;
    out_.peds = peds_in_area();
    if (const auto c = findCandidate(in, target_)) out_.dist_to_stop = c->s_entry - p_.stop_offset_m - c->s_vehicle;
    const bool occ_clear = in.occ_points >= 0 && in.occ_points < p_.occupancy_min_points;
    // 신호를 인식했으면 신호를 따른다(초록 = 출발 가능, 빨강·노랑 = 대기). 아니면 현행 규칙.
    const bool clear = sig == 3 ? true : (sig != 0 ? false
                       : (!p_.wait_pedestrians || (occ_clear && out_.peds.empty())) && road_clear);
    if (clear) {
      if (!clear_since_) clear_since_ = now;
    } else {
      clear_since_.reset();
    }
    if (still_t_ && out_.still_s >= p_.min_stop_s - 1e-9 && clear_since_ && now - *clear_since_ >= p_.clear_hold_s - 1e-9) {
      std::snprintf(why, sizeof(why), "stopped %.1f s (still %.1f s), clear for %.1f s (signal=%s cars=%zu road=%s occ=%d peds=%zu%s)",
                    out_.stopped_s, out_.still_s, now - *clear_since_, out_.signal.c_str(), out_.cars.size(),
                    out_.road.c_str(), in.occ_points,
                    out_.peds.size(), p_.wait_pedestrians ? "" : " not gating");
      // CROSSING 진출 기준점: 진입 뒤 첫 진출 교차
      exit_.reset();
      if (const auto c = findCandidate(in, target_)) exit_ = c->exit;
      enter(State::CROSSING, now, why);
      out_.hold = false;
    } else if (!clear && out_.stopped_s >= (sig == 1 || sig == 2 ? std::max(p_.signal_wait_timeout_s, p_.wait_timeout_s) : p_.wait_timeout_s) &&
               (!last_assist_t_ || now - *last_assist_t_ >= p_.assist_repeat_s)) {
      out_.assist = true;
      std::string ids;
      for (const auto& s : out_.peds) ids += (ids.empty() ? "" : ",") + s;
      const std::string occ = in.occ_points >= 0 ? std::to_string(in.occ_points) : "unknown: " + out_.occ_unknown;
      std::snprintf(why, sizeof(why),
                    "crosswalk %s: waiting %.0f s (signal=%s occ=%s peds=[%s] road=%s cars=[%s]); holding before entry, "
                    "operator attention requested",
                    polys_[target_].id.c_str(), out_.stopped_s, out_.signal.c_str(), occ.c_str(), ids.c_str(), out_.road.c_str(),
                    carsText().c_str());
      out_.assist_msg = why;
      if (!last_assist_t_) out_.log.push_back(std::string("STOPPED wait_timeout: ") + why);
      last_assist_t_ = now;
    }
  }

  if (state_ == State::CROSSING) {
    out_.speed_cap = p_.cross_speed;
    out_.peds = peds_in_area();
    // 건너는 중 접근 차량 → 충돌이 예상되고 아직 그 차로 앞이면 정지, 이미 차로 안이면 계속 주행(assessCars).
    // 차도 입력 미상은 '차량 없음'으로 본다(차도 한가운데 묶이지 않게).
    if (p_.watch_vehicles) {
      const bool must_stop = assessCars(in);
      std::string go_ids;
      for (const auto& c : out_.cars) if (c.act == "go") go_ids += (go_ids.empty() ? "#" : ",#") + std::to_string(c.id);
      if (go_ids != go_logged_) {
        if (!go_ids.empty()) out_.log.push_back("CROSSING keep driving: already in the lane of " + go_ids + " [" + carsText() + "]");
        go_logged_ = go_ids;
      }
      if (must_stop) {
        if (!yield_) {
          yield_ = true;
          yield_t_ = now;
          last_assist_t_.reset();
          out_.log.push_back("CROSSING yield: collision predicted, stop before the lane [" + carsText() + "]");
        }
        yield_clear_since_.reset();
      } else if (yield_) {
        if (!yield_clear_since_) yield_clear_since_ = now;
        if (now - *yield_clear_since_ >= p_.car_resume_hold_s - 1e-9) {
          yield_ = false;
          yield_clear_since_.reset();
          std::snprintf(why, sizeof(why), "CROSSING resume: no predicted collision for %.1f s (yielded %.1f s, road=%s)",
                        p_.car_resume_hold_s, now - yield_t_, out_.road.c_str());
          out_.log.emplace_back(why);
        }
      }
      if (yield_) {
        out_.hold = true;
        out_.yield = true;
        out_.yield_s = now - yield_t_;
        if (out_.yield_s >= p_.wait_timeout_s && (!last_assist_t_ || now - *last_assist_t_ >= p_.assist_repeat_s)) {
          out_.assist = true;
          std::snprintf(why, sizeof(why),
                        "crosswalk %s: yielding on the crossing for %.0f s (cars=[%s]); operator attention requested",
                        polys_[target_].id.c_str(), out_.yield_s, carsText().c_str());
          out_.assist_msg = why;
          last_assist_t_ = now;
        }
      }
    }
    if (in.pose) {
      const auto& ring = polys_[target_].ring;
      const bool inside = xw::pointInRing(*in.pose, ring);
      if (inside) entered_ = true;
      bool out_far = false;
      if (!inside) {
        const double db = xw::distToRingBoundary(*in.pose, ring);
        if (entered_ && db >= p_.exit_margin_m) out_far = true;
        if (exit_) {
          const double along = (in.pose->x - exit_->p.x) * exit_->dir.x + (in.pose->y - exit_->p.y) * exit_->dir.y;
          if (along >= p_.exit_margin_m) out_far = true;
        }
        if (out_far) {
          std::snprintf(why, sizeof(why), "left polygon by %.2f m (entered=%d)", db, entered_ ? 1 : 0);
          done_.insert(polys_[target_].id);
          enter(State::NONE, now, why);
          out_.poly_id = polys_[target_].id;
          target_ = -1;
          out_.speed_cap.reset();
          out_.hold = false;
          out_.yield = false;
          clearRoad();
        }
      }
    }
  }

  if (state_ == State::APPROACH) out_.speed_cap = p_.approach_speed;
  out_.state = state_;
  if (target_ >= 0) out_.poly_id = polys_[target_].id;
  else if (state_ == State::NONE && out_.log.empty()) out_.poly_id.clear();
  return out_;
}

std::string CrosswalkMonitor::toJson() const
{
  nlohmann::json j;
  j["state"] = stateName(out_.state);
  j["poly_id"] = out_.poly_id;
  if (out_.dist_to_stop) j["dist_to_stop"] = std::round(*out_.dist_to_stop * 1000.0) / 1000.0;
  else j["dist_to_stop"] = nullptr;
  j["occ_points"] = out_.occ_points;
  if (out_.occ_unknown.empty()) j["occ_unknown"] = nullptr;
  else j["occ_unknown"] = out_.occ_unknown;
  if (out_.vision.empty()) j["vision"] = nullptr;
  else j["vision"] = out_.vision;
  j["peds"] = out_.peds;
  j["stopped_s"] = std::round(out_.stopped_s * 100.0) / 100.0;
  j["still_s"] = std::round(out_.still_s * 100.0) / 100.0;
  j["road"] = out_.road;
  j["road_tracks"] = out_.road_tracks;
  nlohmann::json cars = nlohmann::json::array();
  for (const auto& c : out_.cars) {
    nlohmann::json cj = {{"id", c.id}, {"v", std::round(c.v * 10.0) / 10.0}, {"speed", std::round(c.speed * 10.0) / 10.0}};
    if (!c.act.empty()) {
      cj["act"] = c.act;
      cj["lane"] = {std::round(c.u0 * 10.0) / 10.0, std::round(c.u1 * 10.0) / 10.0};
      cj["t_in"] = std::round(c.t_in * 10.0) / 10.0;
      cj["t_out"] = std::round(c.t_out * 10.0) / 10.0;
    }
    cars.push_back(cj);
  }
  j["cars"] = cars;
  j["yield"] = out_.yield;
  j["yield_s"] = std::round(out_.yield_s * 100.0) / 100.0;
  j["signal"] = out_.signal;
  return j.dump();
}

}  // namespace scv_bt_planner
