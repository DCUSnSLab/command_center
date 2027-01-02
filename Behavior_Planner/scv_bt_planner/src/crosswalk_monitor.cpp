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

bool looksLikeForeignText(const std::string& cls)
{
  if (cls.find(':') != std::string::npos || cls.find('\n') != std::string::npos) return true;
  size_t i = 0;
  while (i < cls.size()) {
    while (i < cls.size() && std::isspace(static_cast<unsigned char>(cls[i]))) ++i;
    size_t j = i;
    while (j < cls.size() && !std::isspace(static_cast<unsigned char>(cls[j]))) ++j;
    if (j > i) {
      bool digits = true;
      for (size_t k = i; k < j; ++k) {
        const char ch = cls[k];
        if (!(std::isdigit(static_cast<unsigned char>(ch)) || ch == '.' || ch == '-' || ch == '+')) { digits = false; break; }
      }
      if (digits) return true;
    }
    i = j;
  }
  return false;
}

bool looksLikeDetectionId(const std::string& id)
{
  const std::string first = id.substr(0, id.find('\n'));
  size_t i = 0;
  if (first.compare(0, 2, "gv") == 0) i = 2;
  else if (!first.empty() && (first[0] == 'g' || first[0] == 'v')) i = 1;
  if (i < first.size() && first[i] == '-') ++i;
  if (i >= first.size()) return false;
  for (; i < first.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(first[i]))) return false;
  }
  return true;
}

bool classifyDetectionText(const std::string& text, std::string* cls, std::string* id)
{
  std::string c, i;
  if (!parseDetectionText(text, &c, &i)) return false;
  if (looksLikeForeignText(c) || !looksLikeDetectionId(i)) return false;
  if (cls) *cls = c;
  if (id) *id = i;
  return true;
}

int classOf(const std::string& label)
{
  const std::string l = lower(label);
  if (l == "car" || l == "vehicle") return OBJ_VEHICLE;
  if (l == "pedestrian" || l == "person") return OBJ_PEDESTRIAN;
  if (l == "cyclist" || l == "bicycle") return OBJ_CYCLIST;
  return OBJ_UNKNOWN;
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
  trk_.clear();
  sights_.clear();
  trk_cars_.clear();
  trk_last_t_ = -1.0;
  trk_known_ = false;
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
  return inRoadWatch(p, slack, slack);
}

bool CrosswalkMonitor::inRoadWatch(const Pt& p, double slack_u, double slack_v) const
{
  if (!road_) return false;
  const double u = road_->u(p), v = road_->v(p);
  return u >= road_->u0 + p_.car_edge_margin_m - slack_u && u <= road_->u1 - p_.car_edge_margin_m + slack_u &&
         v >= road_->v0 - p_.car_watch_range_m - slack_v && v <= road_->v1 + p_.car_watch_range_m + slack_v;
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

// 트래커 물체 → 차량(GEN-1826 이음새, 12-09). 판정 규칙은 점군 경로(updateRoad)와 같다:
//   속도 = car_vel_window_s 창의 도로 방향 위치 최소제곱 기울기(창이 car_vel_min_window_s 미만이면 미정)
//   꾸준함 = 창 앞 절반·뒤 절반이 같은 쪽으로 각각 0.5·car_min_speed 이상 → 움직임
//   위험 = 움직임 AND |속도| ≥ car_min_speed AND (다가옴 OR 횡단 띠에 걸침), car_confirm_hits 연속이면 확정
// 다른 점: 이력은 고정 프레임(odom) 위치로 쌓고(map→odom 점프가 속도로 새지 않게), 도로 방향은 프레임의 fix_yaw 로 돌린다.
// 클래스는 보지 않는다(트래커 라벨 전환·오분류에 강하게 — 걷는 보행자는 속도 게이트가 거른다). 크기는 트래커 템플릿일 수
// 있으므로 차로(u)·앞뒤(v) 범위로만 쓰고, 가정 크기보다 작게 쓰지 않는다(C6). 물체는 도로 방향으로 놓였다고 본다(yaw 무시).
// 측정 프레임만 이력·위험 횟수에 쓰고(C7), 측정이 없는 동안 확정 차는 BT 속도로 민다. session 이 바뀌면 이력을 버린다(C4).
void CrosswalkMonitor::updateTrk(const Input& in)
{
  trk_cars_.clear();
  out_.trk_tracks = 0;
  out_.trk_coast = 0;
  out_.car_unsure = false;
  auto reset = [&](const std::string& why) {
    trk_.clear();
    sights_.clear();
    trk_last_t_ = -1.0;
    trk_known_ = false;
    out_.trk = why;
  };
  if (in.obj_state == "off") { reset("off"); return; }
  if (!p_.watch_vehicles) { reset("off"); return; }
  if (state_ == State::NONE || !road_) { reset("unknown: no road frame"); return; }
  if (!in.obj_state.empty()) { reset("unknown: " + in.obj_state); return; }
  const RoadFrame& f = *road_;
  const Pt av{-f.dir.y, f.dir.x};   // map 의 도로 방향(v) 단위벡터
  const double band0 = f.v0 - p_.car_band_margin_m, band1 = f.v1 + p_.car_band_margin_m;
  const double r2 = p_.self_radius_m * p_.self_radius_m;
  for (const auto& fr : in.obj_frames) {
    if (!(fr.t >= 0.0) || !std::isfinite(fr.fix_yaw)) continue;
    if (fr.session != trk_session_) {      // 생산자 재기동·리셋(C4): id 가 다시 쓰이므로 이력·시각 기준을 버린다
      trk_.clear();
      sights_.clear();
      trk_last_t_ = -1.0;
      trk_session_ = fr.session;
    }
    if (trk_last_t_ >= 0.0 && fr.t <= trk_last_t_) {
      if (fr.t == trk_last_t_) continue;   // 같은 stamp 중복
      sights_.clear(); trk_.clear();       // 시각 역행(재생 반복·트래커 재기동) → 이력 초기화
    }
    trk_last_t_ = fr.t;
    const double t = fr.t;
    // map = R(fix_yaw)·fixed 이므로 도로 방향을 고정 프레임으로 돌린 벡터: R(-fix_yaw)·av
    const double cy = std::cos(fr.fix_yaw), sy = std::sin(fr.fix_yaw);
    const Pt avf{cy * av.x + sy * av.y, -sy * av.x + cy * av.y};
    auto s_of = [&](const TrkTrack::Sample& q) { return q.xf * avf.x + q.yf * avf.y; };
    std::set<unsigned> seen;
    for (const auto& o : fr.objs) {
      if (!std::isfinite(o.c.x) || !std::isfinite(o.c.y) || !std::isfinite(o.cf.x) || !std::isfinite(o.cf.y)) continue;
      if (!seen.insert(o.id).second) continue;   // 한 프레임에 같은 id 두 번 — 앞의 것만
      // C7: 비측정(코스팅) 물체는 이력·위험 횟수·수명(last_t)을 건드리지 않는다. 확정된 차는 아래 출력에서 BT 속도로 민다.
      if (!o.measured) { ++out_.trk_coast; continue; }
      // C6: 크기는 가정 크기 아래로 내리지 않는다(0 = 템플릿·미상 → 가정). 지금 jay 는 템플릿만 내므로 늘 가정 크기 —
      // v1 에서 측정 크기가 와도 그보다 덜 보수적이 되지 않게. 띠 판정의 차도 폭 방향 여유(su)는 측정 폭 그대로(아래).
      // NaN·Inf 크기는 미상으로(std::max(NaN, x) 는 NaN 을 돌려줘 띠 판정이 늘 거짓 → 차가 조용히 사라진다, 12-10 검토)
      const double l = std::isfinite(o.l) ? std::max(o.l, p_.car_assumed_length_m) : p_.car_assumed_length_m;
      const double w = std::isfinite(o.w) ? std::max(o.w, p_.car_assumed_width_m) : p_.car_assumed_width_m;
      // 띠 판정: 도로 방향은 반길이만큼 여유, 차도 폭 방향은 중심 기준(실측 폭이 있어도 edge_margin 을 넘지 않게) —
      // 연석 밖 인도의 물체를 크기 여유로 끌어들이지 않는다(점군 경로는 점마다 여유 0).
      const double su = (std::isfinite(o.w) && o.w > 0.0) ? std::min(0.5 * o.w, p_.car_edge_margin_m) : 0.0;
      if (!inRoadWatch(o.c, su, 0.5 * l)) continue;
      if (in.pose) {
        const double dx = o.c.x - in.pose->x, dy = o.c.y - in.pose->y;
        if (dx * dx + dy * dy <= r2) continue;
      }
      auto it = trk_.find(o.id);
      if (it != trk_.end() && !it->second.hist.empty()) {
        // 순간이동 판정: 예측 위치(직전 + 도로 방향 속도·dt) 대비 잔차. 속도가 아직 없으면 허용 이동을 dt 에 비례해 늘린다.
        const TrkTrack& tr0 = it->second;
        const auto& b = tr0.hist.back();
        const double dt = std::max(t - b.t, 0.0);
        const double adv = tr0.vel_ok ? tr0.vel * dt : 0.0;
        const double rx = o.cf.x - (b.xf + adv * avf.x), ry = o.cf.y - (b.yf + adv * avf.y);
        const double gate = tr0.vel_ok ? p_.trk_gate_m : std::max(p_.trk_gate_m, p_.trk_max_speed * dt);
        if (std::hypot(rx, ry) > gate) trk_.erase(it);   // 새 트랙으로
      }
      TrkTrack& tr = trk_[o.id];
      tr.id = o.id;
      tr.cls = o.cls;
      tr.u = f.u(o.c); tr.v = f.v(o.c); tr.l = l; tr.w = w;
      tr.hist.push_back({t, o.cf.x, o.cf.y});
      if (!tr.born) { tr.born = true; tr.t0 = t; tr.x0 = o.cf.x; tr.y0 = o.cf.y; }
      if (std::hypot(o.cf.x - tr.x0, o.cf.y - tr.y0) >= p_.trk_min_travel_m) tr.travelled = true;
      // 측정 샘플은 창 밖이어도 3개까지는 남긴다 — C7 로 측정 프레임만 쌓으므로 검출이 듬성하면(3 스캔에 1번) 0.5 s 창에
      // 3개가 안 모여 속도·꾸준함을 영영 못 정한다(12-10 검토). 오래된 샘플은 수명(trk_track_timeout_s)이 막는다.
      while (tr.hist.size() > 3 && t - tr.hist.front().t > p_.car_vel_window_s + 1e-9) tr.hist.pop_front();
      tr.last_t = t;
      const double vmin = tr.v - 0.5 * l, vmax = tr.v + 0.5 * l;
      tr.mode = vmin > 0.0 ? 1 : (vmax < 0.0 ? -1 : 0);
      // vel_now = 이번 창으로 속도를 정했나. tr.vel·vel_ok 는 마지막으로 정한 값을 남긴다 — 판정 불가 창(공백 뒤 재측정
      // 3개가 0.25 s 미만)에서 지우면 그 뒤 측정 없는 동안 외삽이 멈춰 확정 차가 제자리에 얼어붙는다(12-10 2차 검토).
      bool vel_now = false;
      bool steady = false;
      const double span = t - tr.hist.front().t;
      if (tr.hist.size() >= 2 && span >= p_.car_vel_min_window_s - 1e-9 && span > 0.0) {
        double mt = 0.0, ms = 0.0;
        for (const auto& q : tr.hist) { mt += q.t; ms += s_of(q); }
        mt /= tr.hist.size(); ms /= tr.hist.size();
        double num = 0.0, den = 0.0;
        for (const auto& q : tr.hist) { num += (q.t - mt) * (s_of(q) - ms); den += (q.t - mt) * (q.t - mt); }
        if (den > 1e-12) { tr.vel = num / den; tr.vel_ok = true; vel_now = true; }
        if (vel_now && tr.hist.size() >= 3) {
          const auto& a0 = tr.hist.front();
          const auto& am = tr.hist[tr.hist.size() / 2];
          const auto& a1 = tr.hist.back();
          const double d1 = s_of(am) - s_of(a0), d2 = s_of(a1) - s_of(am);
          const double t1 = am.t - a0.t, t2 = a1.t - am.t;
          steady = t1 > 0.0 && t2 > 0.0 && d1 * d2 > 0.0 &&
                   std::min(std::fabs(d1 / t1), std::fabs(d2 / t2)) >= 0.5 * p_.car_min_speed;
        }
      }
      const bool moving = vel_now && steady && std::fabs(tr.vel) >= p_.car_min_speed;
      const bool toward = tr.mode != 0 && tr.mode * tr.vel < 0.0;
      const bool in_band = vmax >= band0 && vmin <= band1;
      // 확정된 차는 창이 아직 판정 불가(샘플 < 3 또는 속도 미정)인 측정 프레임에서 풀지 않는다 — 공백 뒤 첫 재측정이
      // 확정을 0 으로 되돌려 차가 0.2–0.4 s 사라지던 것(12-10 검토). 판정 가능한 창이 '안 움직임'을 보여야 푼다.
      const bool determined = vel_now && tr.hist.size() >= 3;
      if (determined || tr.hazard_hits < p_.car_confirm_hits)
        tr.hazard_hits = (moving && tr.travelled && (toward || in_band)) ? tr.hazard_hits + 1 : 0;
      if (p_.car_sight_hold_s > 0.0 && o.cls != xw::OBJ_PEDESTRIAN && o.cls != xw::OBJ_CYCLIST) {
        // 서 있음 = 0.5 s 넘게 전에도 거의 같은 자리에 차가 보였다(번호는 따지지 않는다). 멀어짐 = 속도를 정했고 다가오지 않음
        // 느림 = 1.5 s 넘게 이어 본 끝에 잰 속도가 차 기준보다 느림
        bool ok = (moving && !toward && !in_band) || (determined && t - tr.t0 >= 1.5 && std::fabs(tr.vel) < p_.car_min_speed);
        for (const auto& q : sights_) {
          const double dt = t - q.t, d = std::hypot(o.cf.x - q.p.x, o.cf.y - q.p.y);
          if (dt >= 0.5 && d <= 2.0 && d <= 0.5 * p_.car_min_speed * dt) { ok = true; break; }
        }
        if (ok) for (auto& q : sights_) if (q.id == o.id) q.ok = true;
        sights_.push_back({t, o.cf, o.id, ok});
      }
    }
    while (!sights_.empty() && t - sights_.front().t > std::max(8.0, p_.car_sight_hold_s)) sights_.pop_front();
    for (auto it = trk_.begin(); it != trk_.end();) {
      if (t - it->second.last_t > p_.trk_track_timeout_s) it = trk_.erase(it);
      else ++it;
    }
  }
  trk_known_ = trk_last_t_ >= 0.0;
  out_.trk = trk_known_ ? "ok" : "unknown: no data";
  out_.trk_tracks = static_cast<int>(trk_.size());
  // 같은 자리가 나중에 '서 있음'으로 확인되면 앞선 미확인은 푼다
  for (const auto& q : sights_) {
    if (q.ok || trk_last_t_ - q.t > p_.car_sight_hold_s) continue;
    const bool settled = std::any_of(sights_.begin(), sights_.end(), [&](const Sight& z) {
      return z.ok && z.t > q.t && std::hypot(z.p.x - q.p.x, z.p.y - q.p.y) <= 2.0; });
    if (!settled) { out_.car_unsure = true; break; }
  }
  for (const auto& kv : trk_) {
    const TrkTrack& tr = kv.second;
    if (tr.hazard_hits < p_.car_confirm_hits) continue;
    // C7: 이번 프레임에 측정이 없던 확정 차(가림·코스팅)는 마지막 측정 위치 + BT 속도·경과로 민다(경과 ≤ trk_track_timeout_s,
    // 넘으면 위에서 지워짐). 멈춘 자리에 두면 다가오는 차가 실제보다 멀리 보인다. 생산자 코스팅 위치는 쓰지 않는다(D1).
    const double age = std::max(trk_last_t_ - tr.last_t, 0.0);
    const double v = tr.v + (tr.vel_ok ? tr.vel * age : 0.0);
    Car car;
    car.id = static_cast<int>(tr.id);
    car.src = "trk";
    car.vmin = v - 0.5 * tr.l;
    car.vmax = v + 0.5 * tr.l;
    const int mode = car.vmin > 0.0 ? 1 : (car.vmax < 0.0 ? -1 : 0);
    car.v = mode > 0 ? car.vmin : (mode < 0 ? car.vmax : v);
    car.speed = tr.vel;
    car.u0 = tr.u - 0.5 * tr.w;
    car.u1 = tr.u + 0.5 * tr.w;
    trk_cars_.push_back(car);
  }
}

bool CrosswalkMonitor::leadBlocks(const Input& in) const
{
  if (p_.lead_room_m < 0.0 || !p_.watch_vehicles || !in.lead || !in.pose || !road_) return false;
  const double ue = road_->u(*in.pose), r = p_.self_radius_m;
  if (ue + r + in.lead->gap >= road_->u1) return false;              // 앞사람이 이미 차도를 벗어났다
  const double dist = road_->u1 + r - ue;                            // 차체 뒤끝까지 차도를 벗어나는 거리
  if (dist <= 0.0) return false;
  return in.lead->gap + in.lead->speed * dist / std::max(p_.cross_speed, 0.1) < dist + p_.lead_room_m;
}

bool CrosswalkMonitor::isWalker(const Car& c) const
{
  if (std::fabs(c.speed) >= 2.5) return false;
  const double u = 0.5 * (c.u0 + c.u1), v = 0.5 * (c.vmin + c.vmax);
  return std::any_of(trk_.begin(), trk_.end(), [&](const auto& kv) {
    const TrkTrack& q = kv.second;
    return q.cls == xw::OBJ_PEDESTRIAN && (c.src == "trk" ? static_cast<int>(q.id) == c.id : std::hypot(q.u - u, q.v - v) <= 1.2);
  });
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
    const double te_in = (l0 - m - r - ue) / v_plan, te_out = (l1 + m + r - ue) / v_plan;
    const double front = ue + r + d_stop;                            // 지금 서면 차체 앞끝이 닿는 곳
    if (front > l0 - p_.car_commit_margin_m) {                       // 이미 차로 안 → 주행 우선
      const bool escapes = te_out + p_.car_escape_margin_s <= c.t_in;
      if (escapes || p_.car_intrude_max_m <= 0.0 || front > l0 + p_.car_intrude_max_m) { c.act = "go"; continue; }
      c.act = "stop";                                                // 못 빠져나가고 지금 서면 거의 안 막는다
      stop = true;
      continue;
    }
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
    std::snprintf(buf, sizeof(buf), "%s#%s%d %+.1fm %+.1fm/s", s.empty() ? "" : ", ", c.src == "trk" ? "t" : "", c.id,
                  c.v, c.speed);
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
  // 자가 진단 정지 등으로 한동안 불리지 않았으면 '연속으로 비어 있던 시간'을 처음부터 센다(그 사이는 본 적이 없다)
  if (now - last_update_t_ > 0.5) clear_since_.reset();
  last_update_t_ = now;
  out_.before_road = false;
  out_.road_quiet = false;
  out_.road_open = false;
  out_.lead_blocks = false;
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
  out_.road_src = (p_.road_source == "union" || p_.road_source == "perception") ? p_.road_source : "cloud";
  out_.trk = "off";
  out_.trk_tracks = 0;
  out_.trk_coast = 0;
  out_.car_unsure = false;
  out_.cars_shadow.clear();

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

  const bool perception = p_.road_source == "perception";
  if (!perception) updateRoad(in);   // 차도 물체 추적(APPROACH 부터 — 정지선에 서기 전에 속도가 잡히도록)
  updateTrk(in);    // 트래커 물체(GEN-1826): perception·union 이면 판정에 쓰고, cloud 면 기록(cars_shadow)만
  if (perception) {
    road_known_ = trk_known_;
    if (p_.watch_vehicles) out_.road = out_.trk == "off" ? "unknown: off" : out_.trk;
    out_.road_tracks = out_.trk_tracks;
    if (trk_known_) out_.cars = trk_cars_;
  } else if (p_.road_source == "union") {
    if (trk_known_) out_.cars.insert(out_.cars.end(), trk_cars_.begin(), trk_cars_.end());
    // 출발은 둘 다 살아 있을 때만: 인지 결과가 없거나 오래되면 점군에 차가 없어도 출발하지 않는다(perception 과 같은 규칙)
    if (p_.watch_vehicles && road_known_ && !trk_known_) out_.road = "perception " + (out_.trk == "off" ? std::string("unknown: off") : out_.trk);
    road_known_ = road_known_ && trk_known_;
  } else {
    out_.cars_shadow = trk_cars_;
  }
  // 출발 판단의 '차도 상태 앎': cloud 는 점군, perception 은 인지 결과, union 은 둘 다 신선한가. 인지 결과는 '못 봄'과 '없음'을
  // 구분해 주지 않으므로 탐지 거리 밖의 차는 없는 것으로 보인다(탐지 거리는 실차에서 확인할 것).
  const bool road_clear = !p_.watch_vehicles || (road_known_ && out_.cars.empty() && !(out_.car_unsure && p_.road_source != "cloud"));
  // 차도 위에서 사람 앞에 서도 되는가. 차량을 보지 않는 설정이면 알 수 없다(false).
  // 빠르게 걷는 사람이 '차량'으로 잡히면 바로 그 사람 앞에서 정지가 풀리므로, 추적기가 보행자로 보는 자리의 느린 물체는 뺀다.
  const bool unsure = out_.car_unsure && p_.road_source != "cloud";
  const bool no_car = p_.watch_vehicles && road_known_ &&
                    std::all_of(out_.cars.begin(), out_.cars.end(), [this](const Car& c) { return isWalker(c); });
  out_.road_quiet = no_car && !unsure;
  out_.road_open = no_car && (!unsure || p_.person_stop_when_unsure);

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
    out_.lead_blocks = leadBlocks(in);
    const bool clear = !in.depart_block.empty() ? false : sig == 3 ? true : (sig != 0 ? false
                       : (!p_.wait_pedestrians || (occ_clear && out_.peds.empty())) && road_clear && !out_.lead_blocks);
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
                    "crosswalk %s: waiting %.0f s (%s%ssignal=%s occ=%s peds=[%s] road=%s cars=[%s]); holding before entry, "
                    "operator attention requested",
                    polys_[target_].id.c_str(), out_.stopped_s, in.depart_block.c_str(), in.depart_block.empty() ? "" : " ", out_.signal.c_str(), occ.c_str(), ids.c_str(), out_.road.c_str(),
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
      for (const auto& c : out_.cars) {
        if (c.act == "go") go_ids += (go_ids.empty() ? "#" : ",#") + std::string(c.src == "trk" ? "t" : "") + std::to_string(c.id);
      }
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

  if (state_ == State::APPROACH) {
    out_.speed_cap = p_.approach_speed;
    out_.before_road = true;
  } else if (state_ == State::CROSSING && !entered_) {
    const auto c = findCandidate(in, target_);
    out_.before_road = c && c->s_entry - c->s_vehicle > 0.7;   // 앞끝이 아직 폴리곤 밖
  }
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
  auto carJson = [](const Car& c) {
    nlohmann::json cj = {{"id", c.id}, {"src", c.src}, {"v", std::round(c.v * 10.0) / 10.0},
                         {"speed", std::round(c.speed * 10.0) / 10.0}};
    if (!c.act.empty()) {
      cj["act"] = c.act;
      cj["lane"] = {std::round(c.u0 * 10.0) / 10.0, std::round(c.u1 * 10.0) / 10.0};
      cj["t_in"] = std::round(c.t_in * 10.0) / 10.0;
      cj["t_out"] = std::round(c.t_out * 10.0) / 10.0;
    }
    return cj;
  };
  nlohmann::json cars = nlohmann::json::array();
  for (const auto& c : out_.cars) cars.push_back(carJson(c));
  j["cars"] = cars;
  j["road_src"] = out_.road_src;
  j["trk"] = out_.trk;
  j["trk_tracks"] = out_.trk_tracks;
  j["trk_coast"] = out_.trk_coast;
  j["car_unsure"] = out_.car_unsure;
  j["road_open"] = out_.road_open;
  j["lead_blocks"] = out_.lead_blocks;
  nlohmann::json shadow = nlohmann::json::array();
  for (const auto& c : out_.cars_shadow) shadow.push_back(carJson(c));
  j["cars_shadow"] = shadow;
  j["yield"] = out_.yield;
  j["yield_s"] = std::round(out_.yield_s * 100.0) / 100.0;
  j["signal"] = out_.signal;
  return j.dump();
}

}  // namespace scv_bt_planner
