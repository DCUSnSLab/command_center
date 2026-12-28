#!/usr/bin/env python3
"""RealSense 깊이 영상 ↔ 라이다로 카메라 몸체 회전 보정값(pitch·yaw·roll) 탐색 — 사람·조명 없이도 되는 정합 시험.

  python3 depth_calib.py <extract_dir(bag_extract.py --depth 산출)> [--frames 60] [--boot 200] [--out r.json]

깊이 센서 원점은 camera_link 와 같다(RealSense TF). 라이다 점을 bag TF 로 깊이 광학 프레임에 옮긴 뒤 보정 회전
R(roll z, pitch x, yaw y — 노드 flip_correction 과 같은 축·부호)을 걸어 깊이 영상에 투영하고, 그 화소의 RealSense 깊이와
라이다 깊이가 max(0.10 m, 3 %) 안에 드는 비율을 점수로 쓴다(0.5~10 m 점만). 정렬이 어긋나면 물체 경계마다 앞·뒤 깊이가
섞여 점수가 떨어진다. 컬러 센서는 같은 몸체에 고정돼 있어 같은 회전을 받는다 → 노드 extrinsic_pitch_deg·_yaw_deg 값.
flip: 거꾸로 장착 가설(깊이 원점은 camera_link 라 주점만 바뀜)도 같은 방식으로 비교한다.
탐색: pitch·yaw 0.5° 격자(±--span, 기본 5°, --center 중심) → 최적 주변 0.1° 격자(±0.6°)·roll(±2°, 0.5°). 신뢰구간은 프레임 부트스트랩.
"""
import argparse
import glob
import json
import os

import numpy as np


def rot(roll, pitch, yaw):
    def R(axis, d):
        a = np.radians(d)
        c, s = np.cos(a), np.sin(a)
        return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
                "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
                "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]
    return R("y", yaw) @ R("x", pitch) @ R("z", roll)


def frame_scores(data, K, Rc):
    """프레임별 (일치 수, 비교 수)."""
    out = []
    for pts, dep in data:
        q = pts @ Rc.T
        z = q[:, 2]
        u = np.round(K[0, 0] * q[:, 0] / z + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * q[:, 1] / z + K[1, 2]).astype(int)
        H, W = dep.shape
        m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        d = dep[v[m], u[m]] * 1e-3
        zl = z[m]
        ok = (d > 0.3) & (d < 12)
        good = np.abs(d[ok] - zl[ok]) < np.maximum(0.10, 0.03 * zl[ok])
        out.append((int(good.sum()), int(ok.sum())))
    return np.array(out)


def agg(fs, idx=None):
    a = fs if idx is None else fs[idx]
    return a[:, 0].sum() / max(1, a[:, 1].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--span", type=float, default=5.0, help="거친 격자 범위 ±(°) — 11월 bag 처럼 TF 오차가 크면 15")
    ap.add_argument("--center", type=float, nargs=2, default=(0.0, 0.0), metavar=("PITCH", "YAW"))
    ap.add_argument("--no-flip", action="store_true", help="flip 가설 비교 생략")
    a = ap.parse_args()
    c = np.load(os.path.join(a.src, "calib.npz"))
    Kd, T_dl = c["Kd"], c["T_depth_lidar"]
    files = sorted(glob.glob(os.path.join(a.src, "frame_*.npz")))
    files = files[:: max(1, len(files) // a.frames)][: a.frames]
    data = []
    for f in files:
        d = np.load(f)
        if "depth" not in d:
            continue
        P = d["pts"].astype(float) @ T_dl[:3, :3].T + T_dl[:3, 3]
        r = np.linalg.norm(P, axis=1)
        keep = (P[:, 2] > 0.5) & (r < 10) & (np.abs(P[:, 0]) < 1.5 * P[:, 2]) & (np.abs(P[:, 1]) < 1.2 * P[:, 2])
        data.append((P[keep], d["depth"]))
    W, H = data[0][1].shape[1], data[0][1].shape[0]
    res = {"src": a.src, "frames": len(data)}
    for flip in ((False,) if a.no_flip else (False, True)):
        K = Kd.copy()
        if flip:
            K[0, 2], K[1, 2] = W - 1 - K[0, 2], H - 1 - K[1, 2]
        grid = {}
        cp, cy = a.center
        for p in np.arange(cp - a.span, cp + a.span + 0.01, 0.5):
            for y in np.arange(cy - a.span, cy + a.span + 0.01, 0.5):
                grid[(p, y, 0.0)] = frame_scores(data, K, rot(0, p, y))
        p0, y0, _ = max(grid, key=lambda k: agg(grid[k]))
        fine = {}
        for p in np.arange(p0 - 0.6, p0 + 0.61, 0.1):
            for y in np.arange(y0 - 0.6, y0 + 0.61, 0.1):
                for rl in np.arange(-2, 2.01, 0.5):
                    fine[(round(p, 2), round(y, 2), rl)] = frame_scores(data, K, rot(rl, p, y))
        keys = list(fine)
        best = max(keys, key=lambda k: agg(fine[k]))
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(a.boot):
            idx = rng.integers(0, len(data), len(data))
            bs.append(max(keys, key=lambda k: agg(fine[k], idx)))
        bs = np.array(bs)
        ci = lambda i: [float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))]  # noqa: E731
        nominal = agg(frame_scores(data, K, np.eye(3)))
        prof = {f"{p:+.1f}": round(agg(fine[(round(p, 2), best[1], best[2])]), 4)
                for p in np.arange(p0 - 0.6, p0 + 0.61, 0.1) if (round(p, 2), best[1], best[2]) in fine}
        r = dict(pitch=best[0], yaw=best[1], roll=best[2], score=round(agg(fine[best]), 4), nominal=round(nominal, 4),
                 pitch_ci=ci(0), yaw_ci=ci(1), roll_ci=ci(2), pitch_profile=prof)
        res["flip_on" if flip else "flip_off"] = r
        print(f"{os.path.basename(a.src)} flip={'on ' if flip else 'off'} pitch {best[0]:+.2f}° {r['pitch_ci']} "
              f"yaw {best[1]:+.2f}° {r['yaw_ci']} roll {best[2]:+.1f}° {r['roll_ci']} "
              f"score {r['score']:.3f} (공칭 {nominal:.3f})", flush=True)
        print("   pitch profile:", prof, flush=True)
    if a.out:
        with open(a.out, "w") as fo:
            json.dump(res, fo, indent=1)


if __name__ == "__main__":
    main()
