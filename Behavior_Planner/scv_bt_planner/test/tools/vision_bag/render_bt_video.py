#!/usr/bin/env python3
"""xw_bag_scenario.py 재생 결과로 횡단보도 BT 상태 변화 영상을 만든다 (시스템 파이썬 + ROS, cv2).

  python3 render_bt_video.py <run_dir> <traj.npy> <out.mp4> --bags bag_0.mcap bag_1.mcap
      [--t0 S] [--from 220] [--to 370] [--fps 10]
왼쪽: 컬러 영상 + YOLO 박스(dets.jsonl) + 융합 위치(vision.jsonl: lidar/ground, base_link 거리)
오른쪽: map 위 궤적·경로 노드·가상 횡단보도(활성 = 상태색)·정지선·차량·보행자(비전, map)
아래: 상태 타임라인(NONE/APPROACH/STOPPED/CROSSING) + 현재 시각, 상태 JSON 요약.
시각은 bag 시각(/clock). --t0 은 표시용 기준(기본 = bag_0 시작).
"""
import argparse
import bisect
import json
import math
import os

import cv2
import numpy as np

COL = {"NONE": (150, 150, 150), "APPROACH": (0, 200, 255), "STOPPED": (40, 40, 230), "CROSSING": (60, 200, 60)}


def read_images(bags, t_from, t_to, step):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CompressedImage
    nxt = t_from
    for bag in bags:
        r = rosbag2_py.SequentialReader()
        r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
        r.set_filter(rosbag2_py.StorageFilter(topics=["/camera/camera/color/image_raw/compressed"]))
        while r.has_next():
            try:
                _, d, _ = r.read_next()
            except RuntimeError:
                break
            m = deserialize_message(d, CompressedImage)
            ts = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if ts < nxt:
                continue
            if ts > t_to:
                return
            reps = 0
            while nxt <= ts:   # 고정 격자: 영상이 비면 같은 프레임을 반복해 실시간 재생 속도를 지킨다
                nxt += step
                reps += 1
            yield ts, cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR), reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("traj")
    ap.add_argument("out")
    ap.add_argument("--bags", nargs="+", required=True)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--from", dest="t_from", type=float, default=0.0)
    ap.add_argument("--to", type=float, default=1e9)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--fy", type=float, default=450.14)
    a = ap.parse_args()
    T = np.load(a.traj)
    t0 = a.t0 if a.t0 is not None else T[0, 0]
    sc = json.load(open(os.path.join(a.run, "scenario_resolved.json")))
    dets = {round(d["stamp"], 3): d["boxes"] for d in map(json.loads, open(os.path.join(a.run, "dets.jsonl")))}
    vis = {}
    for v in map(json.loads, open(os.path.join(a.run, "vision.jsonl"))):
        if v["stamp"]:
            vis[round(v["stamp"], 3)] = v["peds"]
    X = [(r["t"], json.loads(r["data"])) for r in map(json.loads, open(os.path.join(a.run, "bt_log.jsonl")))
         if r["topic"] == "/bt/crosswalk_state"]
    XT = [x[0] for x in X]
    pauses = [r["t"] for r in map(json.loads, open(os.path.join(a.run, "bt_log.jsonl"))) if r["topic"] == "/bt/pause_command"]
    # 보행자 map 위치(최근 1.5 s 잔상)

    def pose(t):
        return [float(np.interp(t, T[:, 0], T[:, i])) for i in (1, 2, 3)]
    ped_hist = []
    for st, peds in sorted(vis.items()):
        x, y, h = pose(st)
        for p in peds:
            ped_hist.append((st, x + math.cos(h) * p[1] - math.sin(h) * p[2], y + math.sin(h) * p[1] + math.cos(h) * p[2],
                             p[0].split()[-1].startswith("g")))
    PH = [p[0] for p in ped_hist]

    t_from, t_to = t0 + a.t_from, t0 + a.to
    # 상태 타임라인 구간
    segs = []
    for t, d in X:
        if t < t_from or t > t_to:
            continue
        if not segs or segs[-1][2] != d["state"]:
            segs.append([t, t, d["state"]])
        segs[-1][1] = t
    W, H = 896, 504
    MW = 504
    TL = 150
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W + MW, H + TL))
    nodes = np.array(sc["nodes"])
    for ts, img, reps in read_images(a.bags, t_from, t_to, 1.0 / a.fps):
        img = cv2.resize(img, (W, H)) if img.shape[1] != W else img
        k = round(ts, 3)
        boxes = dets.get(k, [])
        peds = vis.get(k, [])
        for b in boxes:
            x1, y1, x2, y2, c = b
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
        lab = "  ".join(f"{'G' if p[0].split()[-1].startswith('g') else 'L'} {math.hypot(p[1], p[2]):.1f}m" for p in peds)
        cv2.rectangle(img, (0, H - 26), (W, H), (0, 0, 0), -1)
        cv2.putText(img, f"YOLO {len(boxes)}  fused: {lab or '-'}", (6, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1)
        i = bisect.bisect_right(XT, ts) - 1
        st = X[i][1] if i >= 0 else {"state": "NONE"}
        state = st.get("state", "NONE")
        # 지도 패널
        x, y, h = pose(ts)
        scale = 8.0   # px/m
        M = np.full((H, MW, 3), 30, np.uint8)

        def px(q):
            qx, qy = q[0] - x, q[1] - y
            c, s = math.cos(-h + math.pi / 2), math.sin(-h + math.pi / 2)   # 차량 진행방향이 위
            rx, ry = c * qx - s * qy, s * qx + c * qy
            return int(MW / 2 + rx * scale), int(H * 0.7 - ry * scale)
        cv2.polylines(M, [np.array([px(q) for q in T[::20, 1:3]], np.int32)], False, (90, 90, 90), 1)
        for q in nodes:
            cv2.circle(M, px(q), 2, (160, 160, 160), -1)
        for pg in sc["polygons"]:
            active = st.get("poly_id") == pg["id"] and state != "NONE"
            col = COL[state] if active else (200, 120, 200)
            ring = np.array([px(q) for q in pg["ring"]], np.int32)
            cv2.polylines(M, [ring], True, col, 2 if active else 1)
            c = np.mean(pg["ring"], axis=0)
            cv2.putText(M, pg["id"], px(c), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        j0 = bisect.bisect_left(PH, ts - 1.5)
        j1 = bisect.bisect_right(PH, ts)
        for pt, qx, qy, g in ped_hist[j0:j1]:
            cv2.circle(M, px((qx, qy)), 4 if pt > ts - 0.3 else 2, (0, 160, 255) if g else (0, 255, 255), -1)
        car = np.array([px((x + math.cos(h) * dx - math.sin(h) * dy, y + math.sin(h) * dx + math.cos(h) * dy))
                        for dx, dy in ((0.9, 0), (-0.6, 0.45), (-0.6, -0.45))], np.int32)
        cv2.fillPoly(M, [car], (255, 255, 255))
        cv2.putText(M, "map (heading up, 8 px/m)  yellow=lidar  orange=ground", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (200, 200, 200), 1)
        # 속도
        jj = np.searchsorted(T[:, 0], ts)
        if 2 <= jj < len(T) - 2:
            v = math.hypot(T[jj + 2, 1] - T[jj - 2, 1], T[jj + 2, 2] - T[jj - 2, 2]) / max(1e-3, T[jj + 2, 0] - T[jj - 2, 0])
        else:
            v = 0.0
        # 타임라인
        Tl = np.full((TL, W + MW, 3), 20, np.uint8)
        span = t_to - t_from

        def tx(t):
            return int(10 + (t - t_from) / span * (W + MW - 20))
        for s0, s1, sname in segs:
            cv2.rectangle(Tl, (tx(s0), 12), (max(tx(s1), tx(s0) + 1), 40), COL.get(sname, (100, 100, 100)), -1)
        for pt in pauses:
            if t_from <= pt <= t_to:
                cv2.line(Tl, (tx(pt), 42), (tx(pt), 48), (40, 40, 230), 1)
        cv2.line(Tl, (tx(ts), 6), (tx(ts), 52), (255, 255, 255), 2)
        for nm, cc, xo in (("NONE", COL["NONE"], 10), ("APPROACH", COL["APPROACH"], 90), ("STOPPED", COL["STOPPED"], 200),
                           ("CROSSING", COL["CROSSING"], 310)):
            cv2.rectangle(Tl, (xo, 58), (xo + 12, 70), cc, -1)
            cv2.putText(Tl, nm, (xo + 16, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
        cv2.putText(Tl, "red ticks = /bt/pause_command (shadow: not sent to vehicle)", (430, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (200, 200, 200), 1)
        d = st.get("dist_to_stop")
        info = (f"t={ts - t0:6.1f}s  BT crosswalk: {state:8s} poly={st.get('poly_id') or '-'}  "
                f"dist_to_stop={'-' if d is None else f'{d:+.1f} m'}  occ={st.get('occ_points')}  "
                f"peds={len(st.get('peds', []))}  vision={st.get('vision')}  still={st.get('still_s', 0):.1f}s  "
                f"vehicle {v:.1f} m/s")
        cv2.putText(Tl, info, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COL.get(state, (255, 255, 255)), 1)
        note = ("vehicle under RC: BT runs in shadow, the real vehicle did not obey stop commands"
                if state == "STOPPED" and v > 0.3 else "")
        cv2.putText(Tl, note, (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 230), 1)
        cv2.rectangle(img, (0, 0), (W, 26), (0, 0, 0), -1)
        cv2.putText(img, f"D555 color  t={ts - t0:6.1f}s   state {state}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    COL.get(state, (255, 255, 255)), 1)
        frame = np.vstack([np.hstack([img, M]), Tl])
        for _ in range(reps):
            vw.write(frame)
    vw.release()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
