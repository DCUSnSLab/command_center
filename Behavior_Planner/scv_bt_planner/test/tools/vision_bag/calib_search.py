#!/usr/bin/env python3
"""카메라-라이다 장착 보정값(pitch·yaw) 탐색 — bag_extract.py 산출물 + YOLO 사람 박스 (ultralytics env).

  PYTHONNOUSERSITE=1 ~/miniconda3/envs/xw_yolo/bin/python calib_search.py <extract_dir> [--weights yolo11n.pt]
      [--flip both|on|off] [--boot 200] [--out result.json]

지표(사람 박스 일치도): 박스마다 노드와 같은 locate_in_box(크기 게이트 끔)로 라이다 깊이를 잡고, 박스 높이 깊이
(키 1.7 m 가정)와의 상대 오차 |rel| 을 본다. 정렬이 맞으면 박스 안 점이 사람 몸에 떨어져 |rel| 이 작아지고, 어긋나면 뒤
배경·지면을 잡아 커진다. 점수 = |rel| < 15 % 인 박스 비율(클수록 좋음), 보조로 |rel| 중앙값.
사람 키 편차는 모든 후보에 같게 들어가므로 최적값 위치에는 영향이 작다.
탐색: flip 마다 pitch(-6..6°, 0.5°) 거친 탐색 → 최적 주변 pitch ±0.75°(0.125°)·yaw ±1.5°(0.25°) 세밀 탐색.
신뢰구간: 프레임 단위 부트스트랩(--boot 회)으로 최적 pitch 의 2.5~97.5 % 구간.
YOLO 박스는 <extract_dir>/yolo_boxes.npz 에 캐시한다.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts"))
from xw_vision_fusion import flip_correction, locate_in_box, project  # noqa: E402


def yolo_boxes(src, weights, conf, min_h):
    cache = os.path.join(src, "yolo_boxes.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return list(d["frames"]), list(d["boxes"])
    from ultralytics import YOLO
    model = YOLO(weights)
    frames, boxes = [], []
    for f in sorted(glob.glob(os.path.join(src, "frame_*.npz"))):
        img = np.load(f)["img"]
        r = model.predict(np.ascontiguousarray(img[:, :, ::-1]), conf=conf, classes=[0], verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        H = img.shape[0]
        b = [x for x in b if (x[3] - x[1]) >= min_h and x[1] > 2 and x[3] < H - 2]   # 잘린 박스 제외
        if b:
            frames.append(os.path.basename(f))
            boxes.append(np.array(b))
    np.savez(cache, frames=np.array(frames), boxes=np.array(boxes, dtype=object))
    return frames, boxes


def rel_errors(data, T_lc, K0, W, H, flipped, pitch, yaw):
    C, K = flip_correction(T_lc, K0, W, H, flipped, pitch, yaw)
    out = []
    for pts, boxes in data:
        pc = pts @ C[:3, :3].T + C[:3, 3]
        u, v, f = project(pc, K)
        r = []
        for b in boxes:
            p = locate_in_box(tuple(b), u, v, f, pc)
            ds = K[1, 1] * 1.7 / (b[3] - b[1])
            r.append(np.inf if p is None else (p[2] - ds) / ds)
        out.append(np.array(r))
    return out   # 프레임별 배열(부트스트랩 단위)


def score(rels):
    a = np.concatenate(rels) if rels else np.zeros(0)
    if not len(a):
        return 0.0, np.inf
    return float(np.mean(np.abs(a) < 0.15)), float(np.median(np.abs(a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--weights", default=os.path.expanduser("~/scv_sim/yolo/yolo11n.pt"))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--min-h", type=float, default=30, help="이보다 작은 박스(먼 사람) 제외")
    ap.add_argument("--flip", default="both", choices=["both", "on", "off"])
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    c = np.load(os.path.join(a.src, "calib.npz"))
    K0, T_cl = c["K"], c["T_cam_lidar"]
    W, H = (int(x) for x in c["img_wh"])
    T_lc = c["T_link_cam"]
    frames, boxes = yolo_boxes(a.src, a.weights, a.conf, a.min_h)
    print(f"{a.src}: 사람 프레임 {len(frames)}, 박스 {sum(len(b) for b in boxes)}", flush=True)
    if not frames:
        return
    data = []
    for f, b in zip(frames, boxes):
        P = np.load(os.path.join(a.src, f))["pts"].astype(float)
        pc = P @ T_cl[:3, :3].T + T_cl[:3, 3]
        keep = (pc[:, 2] > 0.5) & (np.abs(pc[:, 0]) < 1.6 * pc[:, 2]) & (np.abs(pc[:, 1]) < 1.2 * pc[:, 2])
        data.append((pc[keep], b))
    flips = {"both": [False, True], "on": [True], "off": [False]}[a.flip]
    res = {"src": a.src, "frames": len(frames), "boxes": int(sum(len(b) for b in boxes)), "flip": {}}
    for fl in flips:
        coarse = []
        for p in np.arange(-6, 6.01, 0.5):
            s, med = score(rel_errors(data, T_lc, K0, W, H, fl, p, 0.0))
            coarse.append((p, s, med))
        p0 = max(coarse, key=lambda x: (x[1], -x[2]))[0]
        fine = {}
        for p in np.arange(p0 - 0.75, p0 + 0.76, 0.125):
            for y in np.arange(-1.5, 1.51, 0.25):
                fine[(round(p, 3), round(y, 2))] = rel_errors(data, T_lc, K0, W, H, fl, p, y)
        keys = list(fine)
        sc = {k: score(fine[k]) for k in keys}
        best = max(keys, key=lambda k: (sc[k][0], -sc[k][1]))
        # 프레임 부트스트랩: 최적 (pitch, yaw) 분포
        rng = np.random.default_rng(0)
        n = len(data)
        bp, by = [], []
        for _ in range(a.boot):
            idx = rng.integers(0, n, n)
            bk = max(keys, key=lambda k: (score([fine[k][i] for i in idx])[0], -score([fine[k][i] for i in idx])[1]))
            bp.append(bk[0])
            by.append(bk[1])
        nominal = score(rel_errors(data, T_lc, K0, W, H, False, 0.0, 0.0))
        r = dict(best_pitch=best[0], best_yaw=best[1], score=sc[best][0], median_rel=sc[best][1],
                 pitch_ci=[float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))],
                 yaw_ci=[float(np.percentile(by, 2.5)), float(np.percentile(by, 97.5))],
                 coarse=[[float(p), round(s, 3)] for p, s, _ in coarse], nominal_score=nominal[0],
                 yaw0_best_pitch=max([k for k in keys if k[1] == 0.0], key=lambda k: (sc[k][0], -sc[k][1]))[0])
        res["flip"]["on" if fl else "off"] = r
        print(f"  flip={'on ' if fl else 'off'} best pitch {best[0]:+.3f}° (95% {r['pitch_ci'][0]:+.2f}~"
              f"{r['pitch_ci'][1]:+.2f}) yaw {best[1]:+.2f}° ({r['yaw_ci'][0]:+.2f}~{r['yaw_ci'][1]:+.2f}) "
              f"score {sc[best][0]:.3f} med|rel| {sc[best][1]:.3f}  | 공칭 score {nominal[0]:.3f}", flush=True)
        print("    coarse pitch→score " + " ".join(f"{p:+.1f}:{s:.2f}" for p, s, _ in coarse), flush=True)
    if a.out:
        with open(a.out, "w") as fo:
            json.dump(res, fo, indent=1)


if __name__ == "__main__":
    main()
