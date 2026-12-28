#!/usr/bin/env python3
"""비전 판정 bag 검증 2단계(ultralytics env): bag_extract.py 산출물에 YOLO 사람 검출 + xw_vision_fusion 위치 추정.

  conda activate xw_yolo   (또는 PYTHONNOUSERSITE=1 ~/miniconda3/envs/xw_yolo/bin/python)
  python yolo_fuse.py <extract_dir> <out_dir> [--weights yolo11n.pt] [--conf 0.4]
                      [--flipped --pitch-deg -2.2] [--video out.mp4 [--compare]]
출력: out_dir/summary.csv (frame, t, box, 방식 lidar|ground|lost, base_link x,y, 거리, 박스 안 투영점 수,
                           size_dist = 키 1.7 m 가정 박스 높이 거리 — 라이다 거리와 대조용)
      out_dir/vis_XXXXX.jpg (사람이 있는 프레임, --max-vis 장까지)
      --video: 모든 프레임 mp4. --compare 면 위 = 기준(yaw 0, 크기 게이트 끔), 아래 = 설정값 2단 영상.
위치 추정은 노드와 같은 함수(scripts/xw_vision_fusion.py)를 그대로 import 한다.
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts"))
from xw_vision_fusion import flip_correction, ground_ray, locate_in_box, project, size_max_depth  # noqa: E402

COL = {"lidar": (0, 255, 0), "ground": (0, 200, 255), "lost": (0, 0, 255)}


def fuse(boxes, pc, K, R_bc, t_bc, img_h, size_gate):
    """노드 locate_all 과 같은 순서: 라이다(크기 게이트) → 지면 투영 → lost."""
    u, v, front = project(pc, K)
    out = []
    for b in boxes:
        dmax = size_max_depth(b, K[1, 1], img_h) if size_gate else None
        p = locate_in_box(b, u, v, front, pc, max_depth=dmax)
        how, pb = "lost", None
        if p is not None and np.linalg.norm(p) <= 25.0:
            how, pb = "lidar", R_bc @ p + t_bc
        else:
            g = ground_ray(b, K, R_bc, t_bc, 0.0)
            if g is not None and np.hypot(g[0] - t_bc[0], g[1] - t_bc[1]) <= 12.0:
                how, pb = "ground", g
        x1, y1, x2, y2 = b
        inbox = int((front & (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)).sum())
        out.append((how, pb, inbox))
    return out, (u, v, front)


def render(img_bgr, uvf, pc, boxes, res, title):
    vis = draw_points(img_bgr.copy(), *uvf, pc)
    for b, (how, pb, _) in zip(boxes, res):
        x1, y1, x2, y2 = (int(round(x)) for x in b)
        cv2.rectangle(vis, (x1, y1), (x2, y2), COL[how], 2)
        lab = f"{how} {np.hypot(pb[0], pb[1]):.1f}m" if pb is not None else how
        cv2.putText(vis, lab, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
        cv2.putText(vis, lab, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[how], 1)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(vis, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--max-vis", type=int, default=60)
    ap.add_argument("--flipped", action="store_true", help="거꾸로 장착 보정(노드 camera_flipped_180)")
    ap.add_argument("--pitch-deg", type=float, default=0.0, help="노드 extrinsic_pitch_deg")
    ap.add_argument("--yaw-deg", type=float, default=0.0, help="노드 extrinsic_yaw_deg")
    ap.add_argument("--no-size-gate", action="store_true", help="박스 크기 깊이 게이트 끔(노드 person_max_height_m:=0)")
    ap.add_argument("--video", default="", help="mp4 경로(모든 프레임)")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--compare", action="store_true", help="영상에 기준(공칭 TF·게이트 끔)을 위에 함께")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c = np.load(os.path.join(a.src, "calib.npz"))
    K0, T_cl, T_bc0 = c["K"], c["T_cam_lidar"], c["T_base_cam"]
    W, H = (int(x) for x in c["img_wh"]) if "img_wh" in c else (896, 504)
    Cfix, K = flip_correction(c["T_link_cam"] if "T_link_cam" in c else np.eye(4), K0, W, H,
                              a.flipped, a.pitch_deg, a.yaw_deg)
    T_bc = T_bc0 @ np.linalg.inv(Cfix)
    R_bc, t_bc = T_bc[:3, :3], T_bc[:3, 3]
    R_bc0, t_bc0 = T_bc0[:3, :3], T_bc0[:3, 3]
    gate = not a.no_size_gate
    model = YOLO(a.weights)
    rows, n_vis, vw = [], 0, None
    files = sorted(glob.glob(os.path.join(a.src, "frame_*.npz")))
    t0 = None
    for f in files:
        d = np.load(f)
        img, pts = d["img"], d["pts"].astype(float)
        bgr = np.ascontiguousarray(img[:, :, ::-1])
        t = float(d["t_img"])
        t0 = t if t0 is None else t0
        pc0 = pts @ T_cl[:3, :3].T + T_cl[:3, 3]
        pc = pc0 @ Cfix[:3, :3].T + Cfix[:3, 3]
        r = model.predict(bgr, conf=a.conf, classes=[0], verbose=False)[0]   # COCO 0 = person
        boxes = [tuple(float(x) for x in b) for b in (r.boxes.xyxy.cpu().numpy() if r.boxes is not None else [])]
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        res, uvf = fuse(boxes, pc, K, R_bc, t_bc, img.shape[0], gate)
        fr = os.path.basename(f)[6:11]
        for b, cf, (how, pb, inbox) in zip(boxes, confs, res):
            x1, y1, x2, y2 = b
            rows.append(dict(frame=fr, t=round(t, 2), conf=round(float(cf), 2),
                             x1=round(x1), y1=round(y1), x2=round(x2), y2=round(y2), how=how, pts_in_box=inbox,
                             x=None if pb is None else round(float(pb[0]), 2),
                             y=None if pb is None else round(float(pb[1]), 2),
                             dist=None if pb is None else round(float(np.hypot(pb[0], pb[1])), 2),
                             size_dist=round(float(K[1, 1] * 1.7 / max(1.0, y2 - y1)), 2)))
        if not boxes and not a.video:
            continue
        tag = (f"t+{t - t0:5.1f}s  flip {'on' if a.flipped else 'off'} pitch {a.pitch_deg:+.1f} yaw {a.yaw_deg:+.1f}"
               f"  size-gate {'on' if gate else 'off'}  persons {len(boxes)}")
        vis = render(bgr, uvf, pc, boxes, res, "NEW  " + tag)
        if boxes and n_vis < a.max_vis:
            cv2.imwrite(os.path.join(a.out, f"vis_{fr}.jpg"), vis)
            n_vis += 1
        if a.video:
            frame = vis
            if a.compare:
                res0, uvf0 = fuse(boxes, pc0, K0, R_bc0, t_bc0, img.shape[0], False)
                base = render(bgr, uvf0, pc0, boxes, res0,
                              f"BASE t+{t - t0:5.1f}s  nominal TF/camera_info, size-gate off")
                frame = np.vstack([base, vis])
            if vw is None:
                vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (frame.shape[1], frame.shape[0]))
            vw.write(frame)
    if vw is not None:
        vw.release()
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as fo:
        if rows:
            w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    hows = {k: sum(1 for r in rows if r["how"] == k) for k in ("lidar", "ground", "lost")}
    lid = [r for r in rows if r["how"] == "lidar"]
    rel = np.array([(r["dist"] - r["size_dist"]) / r["size_dist"] for r in lid]) if lid else np.zeros(0)
    print(f"frames {len(files)}, person boxes {len(rows)}, {hows}, vis {n_vis} -> {a.out}")
    if len(rel):
        print(f"lidar vs size(1.7 m): |rel|<15% {np.mean(abs(rel) < .15):.0%}, <30% {np.mean(abs(rel) < .3):.0%}, "
              f">50% {int((abs(rel) > .5).sum())} boxes, median {np.median(rel):+.2f}")


def draw_points(img, u, v, front, pc):
    H, W = img.shape[:2]
    m = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zc = np.clip((pc[m, 2] - 1.0) / 19.0, 0, 1)
    for uu, vv, cc in zip(u[m].astype(int), v[m].astype(int), zc):
        cv2.circle(img, (uu, vv), 1, (int(255 * cc), 0, int(255 * (1 - cc))), -1)   # 가까움 빨강 → 멂 파랑
    return img


if __name__ == "__main__":
    main()
