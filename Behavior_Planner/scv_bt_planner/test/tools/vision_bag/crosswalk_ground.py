#!/usr/bin/env python3
"""횡단보도 분할 마스크 → 지면 폴리곤(base_link·map) 투영 검증 (xw_yolo env, PYTHONNOUSERSITE=1).

  python crosswalk_ground.py <extract_dir>... --out DIR [--weights best.pt | --m2f] [--pitch-deg -10.6 --yaw-deg 3.4]
                             [--traj traj.npy --scenario scenario.json] [--video out.mp4]
입력: bag_extract.py 산출물(frame_*.npz: img, pts(라이다), t_img / calib.npz). 영상마다
  1) 분할: --weights = ultralytics YOLO-seg(클래스 0 = crosswalk), --m2f = Mask2Former Vistas(교사, 줄무늬+무표시 횡단보도)
  2) 지면 높이: 마스크 안에 투영되는 라이다 점(base_link)의 z 중앙값. 부족하면 전방 통로 라이다 z 하위 20% (지면 추정)
  3) 마스크 외곽 화소 광선 ∩ z = 지면 평면 → base_link 볼록 다각형. 가까운 끝(near_x) = 다각형 최소 x(전방 |y| < 2 m)
  4) --traj(t, x, y, yaw: map 의 base_link) 로 map 투영, --scenario 폴리곤(가상 횡단보도)과 IoU·가까운 끝 차이
출력: out/frames.csv, (선택) 영상: 왼쪽 마스크 + 마스크 안 라이다 점, 오른쪽 BEV(차량 기준) 투영 다각형 + 가상 폴리곤.
보정값은 노드(config/xw_vision_fusion_scv.yaml)와 같은 의미(flip_correction).
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts"))
from xw_vision_fusion import flip_correction, project  # noqa: E402

GRID = 0.05   # IoU 래스터 [m]


class Segmenter:
    def __init__(self, a):
        import torch
        self.torch = torch
        if a.m2f:
            from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
            mid = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
            self.proc = AutoImageProcessor.from_pretrained(mid)
            self.m = Mask2FormerForUniversalSegmentation.from_pretrained(mid).cuda().eval().half()
            self.kind = "m2f"
        else:
            from ultralytics import YOLO
            self.m = YOLO(a.weights)
            self.kind = "yolo"
        self.conf = a.conf

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        if self.kind == "m2f":
            x = self.proc(images=rgb, return_tensors="pt", size={"shortest_edge": 720, "longest_edge": 1281})
            with self.torch.no_grad():
                o = self.m(pixel_values=x["pixel_values"].cuda().half())
            seg = self.proc.post_process_semantic_segmentation(o, target_sizes=[(h, w)])[0].cpu().numpy()
            return (seg == 23) | (seg == 8)
        r = self.m.predict(np.ascontiguousarray(rgb[:, :, ::-1]), conf=self.conf, verbose=False, retina_masks=True)[0]
        if r.masks is None:
            return np.zeros((h, w), bool)
        return r.masks.data.cpu().numpy().any(axis=0)[:h, :w] > 0


def clean(mask, min_px):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = np.zeros_like(mask, bool)
    for i in range(1, n):
        if st[i, 4] >= min_px:
            keep |= lab == i
    return keep


def rays_to_plane(uv, K, R_bc, t_bc, gz, max_r):
    d = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1) @ R_bc.T
    ok = d[:, 2] < -1e-3
    s = np.where(ok, (gz - t_bc[2]) / np.where(ok, d[:, 2], -1), -1)
    p = t_bc + s[:, None] * d
    ok &= (s > 0) & (np.hypot(p[:, 0], p[:, 1]) < max_r)
    return p[ok, :2]


def hull_x_at(hull, y):
    """볼록 다각형과 가로선 y 의 교점 x 들(없으면 빈 목록)."""
    out = []
    for p, q in zip(hull, np.roll(hull, -1, 0)):
        if (p[1] - y) * (q[1] - y) <= 0 and p[1] != q[1]:
            out.append(p[0] + (y - p[1]) * (q[0] - p[0]) / (q[1] - p[1]))
    return out


def to_map(P, pose):
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    return np.stack([x + c * P[:, 0] - s * P[:, 1], y + s * P[:, 0] + c * P[:, 1]], 1)


def rect(p):
    c, s = math.cos(math.radians(p["heading_deg"])), math.sin(math.radians(p["heading_deg"]))
    a, b = p["along_m"] / 2, p["across_m"] / 2
    return np.array([(p["center"][0] + c * u - s * v, p["center"][1] + s * u + c * v)
                     for u, v in ((-a, -b), (a, -b), (a, b), (-a, b))])


def iou(A, B):
    lo = np.minimum(A.min(0), B.min(0)) - 1
    hi = np.maximum(A.max(0), B.max(0)) + 1
    sz = np.ceil((hi - lo) / GRID).astype(int) + 1
    ma, mb = np.zeros(sz[::-1], np.uint8), np.zeros(sz[::-1], np.uint8)
    cv2.fillPoly(ma, [np.round((A - lo) / GRID).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round((B - lo) / GRID).astype(np.int32)], 1)
    u = (ma | mb).sum()
    return float((ma & mb).sum() / u) if u else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--m2f", action="store_true")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--pitch-deg", type=float, default=-10.6)
    ap.add_argument("--yaw-deg", type=float, default=3.4)
    ap.add_argument("--min-px", type=int, default=600, help="이보다 작은 마스크 조각은 버림(896x504 기준)")
    ap.add_argument("--max-range", type=float, default=25.0)
    ap.add_argument("--ground-z", type=float, default=-0.35, help="라이다로 못 정할 때 base_link 지면 z")
    ap.add_argument("--corridor", type=float, default=1.0, help="경로 통로 반폭 [m] — 이 안 경계만 가까운 끝")
    ap.add_argument("--traj", default="")
    ap.add_argument("--scenario", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--fps", type=float, default=5.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seg = Segmenter(a)
    T = np.load(a.traj) if a.traj else None
    polys = {p["id"]: rect(p) for p in json.load(open(a.scenario))["polygons"]} if a.scenario else {}
    rows, vw = [], None
    for src in a.src:
        c = np.load(os.path.join(src, "calib.npz"))
        W, H = (int(x) for x in c["img_wh"])
        Cfix, K = flip_correction(c["T_link_cam"], c["K"], W, H, False, a.pitch_deg, a.yaw_deg)
        T_bc = c["T_base_cam"] @ np.linalg.inv(Cfix)
        R_bc, t_bc = T_bc[:3, :3], T_bc[:3, 3]
        T_cl = c["T_cam_lidar"]
        T_bl = c["T_base_cam"] @ T_cl                      # base ← 라이다(카메라 보정과 무관)
        for f in sorted(glob.glob(os.path.join(src, "frame_*.npz"))):
            d = np.load(f)
            img, pts, t = d["img"], d["pts"].astype(float), float(d["t_img"])
            mask = clean(seg(img), a.min_px)
            pc = (pts @ T_cl[:3, :3].T + T_cl[:3, 3]) @ Cfix[:3, :3].T + Cfix[:3, 3]
            pb = pts @ T_bl[:3, :3].T + T_bl[:3, 3]
            u, v, front = project(pc, K)
            inimg = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            inm = np.zeros(len(pts), bool)
            inm[inimg] = mask[v[inimg].astype(int), u[inimg].astype(int)]
            corr = (pb[:, 0] > 2) & (pb[:, 0] < 15) & (np.abs(pb[:, 1]) < 4)
            # 마스크에 투영되는 라이다 점에는 횡단보도 너머 물체(차·벽) 점도 섞인다 → 15 m 안, 하위 25 % + 0.1 m 안의 점만
            zin = pb[inm & (np.hypot(pb[:, 0], pb[:, 1]) < 15.0), 2]
            if len(zin) >= 5:
                zin = zin[zin <= np.percentile(zin, 25) + 0.1]
            if len(zin) >= 5:
                gz, gsrc = float(np.median(zin)), "mask"
            elif corr.sum() >= 20:
                gz, gsrc = float(np.percentile(pb[corr, 2], 20)), "corridor"
            else:
                gz, gsrc = a.ground_z, "nominal"
            hull, near = None, None
            row = dict(src=os.path.basename(src.rstrip("/")), frame=os.path.basename(f)[6:11], t=round(t, 3),
                       mask_px=int(mask.sum()), lidar_in_mask=int(inm.sum()), ground_z=round(gz, 3), ground_src=gsrc)
            if mask.any():
                cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                uv = np.concatenate([cc[:, 0, :] for cc in cs]).astype(float)
                P = rays_to_plane(uv, K, R_bc, t_bc, gz, a.max_range)
                if len(P) >= 3:
                    hull = cv2.convexHull(P.astype(np.float32))[:, 0, :].astype(float)
                    # 경로 통로(|y| < corridor) 안 경계만 '가까운 끝'으로 본다 — 옆 횡단보도는 on_path=0
                    ys = np.linspace(-a.corridor, a.corridor, 9)
                    xs = [x for y in ys for x in hull_x_at(hull, y)]
                    on = len(xs) > 0
                    near = float(min(xs)) if on else None
                    row.update(on_path=int(on), far_x=round(float(hull[:, 0].max()), 2),
                               area_m2=round(float(cv2.contourArea(hull.astype(np.float32))), 1))
                    if on:
                        row.update(near_x=round(near, 2))
            pose = None
            if T is not None and T[0, 0] <= t <= T[-1, 0]:
                pose = [float(np.interp(t, T[:, 0], T[:, i])) for i in (1, 2)] + [
                    float(np.arctan2(np.interp(t, T[:, 0], np.sin(T[:, 3])), np.interp(t, T[:, 0], np.cos(T[:, 3]))))]
            best = None
            if hull is not None and pose is not None:
                Hm = to_map(hull, pose)
                row.update(cx_map=round(float(Hm[:, 0].mean()), 2), cy_map=round(float(Hm[:, 1].mean()), 2))
                if near is not None:
                    nm = to_map(np.array([[near, 0.0]]), pose)[0]
                    row.update(near_mx=round(float(nm[0]), 2), near_my=round(float(nm[1]), 2))
                for pid, R in polys.items():
                    j = iou(Hm, R)
                    if best is None or j > best[1]:
                        best = (pid, j)
                if best and best[1] > 0:
                    row.update(poly=best[0], iou=round(best[1], 3))
            rows.append(row)
            if a.video:
                frame = render(img, mask, u, v, inimg, inm, hull, pose, polys, row, near)
                if vw is None:
                    vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), a.fps,
                                         (frame.shape[1], frame.shape[0]))
                vw.write(frame)
    if vw is not None:
        vw.release()
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(a.out, "frames.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    det = [r for r in rows if "near_x" in r]
    print(f"frames {len(rows)}, crosswalk {sum('on_path' in r for r in rows)} (on path {len(det)}), "
          f"lidar ground {sum(r['ground_src'] == 'mask' for r in det)}")
    if T is not None:
        visits, cur = [], []
        for r in det:
            if "near_mx" not in r or r["near_x"] > 12:
                continue
            if cur and r["t"] - cur[-1]["t"] > 3.0:
                visits.append(cur)
                cur = []
            cur.append(r)
        visits += [cur] if cur else []
        for vv in visits:
            if len(vv) < 5:
                continue
            P = np.array([[r["near_mx"], r["near_my"]] for r in vv])
            print(f"visit t {vv[0]['t']:.1f}~{vv[-1]['t']:.1f}: {len(vv)} frames, "
                  f"near_x {vv[0]['near_x']}->{vv[-1]['near_x']} m, "
                  f"near-edge map point std {P.std(0).round(2).tolist()} m, spread(max-min) "
                  f"{(P.max(0) - P.min(0)).round(2).tolist()} m")
    for pid in polys:
        rr = [r for r in det if r.get("poly") == pid]
        if rr:
            cx = np.array([[r["cx_map"], r["cy_map"]] for r in rr])
            print(f"{pid}: frames {len(rr)}, IoU median {np.median([r['iou'] for r in rr]):.2f}, "
                  f"map centroid std {cx.std(0).round(2).tolist()} m, centroid {cx.mean(0).round(2).tolist()}")


def render(img, mask, u, v, inimg, inm, hull, pose, polys, row, near):
    bgr = np.ascontiguousarray(img[:, :, ::-1]).copy()
    bgr[mask] = (0.5 * bgr[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    for i in np.where(inimg)[0][::2]:
        cv2.circle(bgr, (int(u[i]), int(v[i])), 2 if inm[i] else 1, (0, 255, 0) if inm[i] else (120, 120, 120), -1)
    H = bgr.shape[0]
    S, MW = 18.0, 420
    M = np.full((H, MW, 3), 25, np.uint8)

    def px(p):
        return int(MW / 2 - p[1] * S), int(H - 30 - p[0] * S)
    for x in range(0, 30, 5):
        cv2.line(M, (0, px((x, 0))[1]), (MW, px((x, 0))[1]), (60, 60, 60), 1)
        cv2.putText(M, f"{x}m", (4, px((x, 0))[1] - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
    if pose is not None:
        c, s = math.cos(-pose[2]), math.sin(-pose[2])
        for pid, R in polys.items():
            q = R - np.array(pose[:2])
            qb = np.stack([c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]], 1)
            cv2.polylines(M, [np.array([px(p) for p in qb], np.int32)], True, (200, 120, 200), 1)
            cv2.putText(M, pid, px(qb.mean(0)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 120, 200), 1)
    if hull is not None:
        cv2.polylines(M, [np.array([px(p) for p in hull], np.int32)], True, (0, 0, 255), 2)
    if near is not None:
        cv2.line(M, px((near, -1)), px((near, 1)), (0, 255, 255), 2)
    cv2.fillPoly(M, [np.array([px(p) for p in ((0.9, 0), (-0.5, 0.45), (-0.5, -0.45))], np.int32)], (255, 255, 255))
    side = " (side, off path)" if row.get("on_path") == 0 else ""
    txt = (f"t {row['t']:.1f}  near {row.get('near_x', '-')} m{side}  lidar-in-mask {row['lidar_in_mask']}  "
           f"ground {row['ground_src']} {row['ground_z']:+.2f}  IoU {row.get('poly', '')} {row.get('iou', '-')}")
    out = np.hstack([bgr, M])
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(out, "BEV base_link: red = projected crosswalk, yellow = near edge, magenta = virtual polygon",
                (bgr.shape[1] + 4, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)
    return out


if __name__ == "__main__":
    main()
