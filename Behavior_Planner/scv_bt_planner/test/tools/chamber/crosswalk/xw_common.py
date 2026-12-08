"""횡단보도 챔버 공용 기하 — 감독기·판정기·fake_pcdet 가 같이 쓴다(ROS 의존 없음, 단위 시험 가능)."""
import json
import math


def load_scenario(path):
    with open(path) as f:
        return json.load(f)


class Route:
    """경로 꺾은선. s = 시작 노드부터 경로를 따라 잰 진행거리."""

    def __init__(self, pts):
        self.p = [tuple(map(float, q)) for q in pts]
        self.cum = [0.0]
        for a, b in zip(self.p, self.p[1:]):
            self.cum.append(self.cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))

    def project(self, x, y):
        """(s, 부호 있는 횡오차[왼쪽 +]). 시작 전·끝 뒤는 첫·끝 선분 연장으로 잰다."""
        best = None
        n = len(self.p) - 1
        for i in range(n):
            (ax, ay), (bx, by) = self.p[i], self.p[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            if L2 < 1e-12:
                continue
            t = ((x - ax) * dx + (y - ay) * dy) / L2
            if i > 0:
                t = max(t, 0.0)
            if i < n - 1:
                t = min(t, 1.0)
            px, py = ax + t * dx, ay + t * dy
            d = math.hypot(x - px, y - py)
            if best is None or d < best[0]:
                L = math.sqrt(L2)
                lat = ((x - ax) * dy * -1 + (y - ay) * dx) / L
                best = (d, self.cum[i] + t * L, lat)
        return best[1], best[2]


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if xc > x:
                inside = not inside
    return inside


def seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_poly_dist(x, y, poly):
    """점-다각형 거리(안이면 0)."""
    if point_in_poly(x, y, poly):
        return 0.0
    n = len(poly)
    return min(seg_dist(x, y, *poly[i], *poly[(i + 1) % n]) for i in range(n))


def footprint(x, y, yaw, L, W):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + u * c - v * s, y + u * s + v * c)
            for u, v in ((L / 2, W / 2), (-L / 2, W / 2), (-L / 2, -W / 2), (L / 2, -W / 2))]


def _axes(poly):
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        yield (-(y1 - y0), x1 - x0)


def convex_intersect(a, b):
    """볼록 다각형 a, b 가 겹치는지(경계 접촉 포함) — 분리축 정리. 횡단보도·차체는 볼록이다."""
    for ax, ay in list(_axes(a)) + list(_axes(b)):
        pa = [px * ax + py * ay for px, py in a]
        pb = [px * ax + py * ay for px, py in b]
        if max(pa) < min(pb) - 1e-9 or max(pb) < min(pa) - 1e-9:
            return False
    return True


def poly_poly_dist(a, b):
    """두 다각형 사이 최소 거리(겹치면 0) — 볼록 가정."""
    if convex_intersect(a, b):
        return 0.0
    d = float("inf")
    for P, Q in ((a, b), (b, a)):
        n = len(Q)
        for px, py in P:
            for i in range(n):
                d = min(d, seg_dist(px, py, *Q[i], *Q[(i + 1) % n]))
    return d


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
