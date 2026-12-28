#!/usr/bin/env python3
"""graph.json 에 구역(Zone) 속성을 넣은 사본을 만든다 — 10/19 챔버 Zone 시험용(그때의 구조).

지금은 경로 노드(sequential_global_planner)가 Zone 을 보내지 않고 scv_bt_planner 도 읽지 않는다.
그래서 이 사본을 써도 차량 동작은 바뀌지 않는다.

    make_zone_graph.py <in.json> <out.json> ID=zone [ID=zone ...] [--design <in.design.json> <out.design.json>]

- Zone 값은 다음만 허용: sidewalk | road | crosswalk | shared_road | gps_denied.
- 지정하지 않은 노드는 손대지 않는다.
- --design 을 주면 챔버 design.json 을 복사하면서 "graph" 경로만 out.json 으로 바꾼다(하니스 run_field_sequence_bt.sh 가
  design 의 graph 를 sequential_global_planner 의 map_file 로 넘긴다).

예) 챔버 C03 횡단보도, C05·C06 보행자 공유 도로:
    make_zone_graph.py chamber_20260803_graph.json chamber_20260803_graph_zones.json \
        C03=crosswalk C05=shared_road C06=shared_road \
        --design chamber_20260803.pod.design.json chamber_20260803_zones.pod.design.json
"""
import json
import sys

KNOWN = ("sidewalk", "road", "crosswalk", "shared_road", "gps_denied")


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    src, dst = argv[1], argv[2]
    rest = argv[3:]
    design_in = design_out = None
    if "--design" in rest:
        i = rest.index("--design")
        design_in, design_out = rest[i + 1], rest[i + 2]
        rest = rest[:i] + rest[i + 3:]
    assign = {}
    for a in rest:
        nid, _, zone = a.partition("=")
        if zone not in KNOWN:
            print(f"unknown zone '{zone}' for {nid} (allowed: {', '.join(KNOWN)})")
            return 2
        assign[nid] = zone

    g = json.load(open(src))
    nodes = g.get("Node") or g.get("nodes")
    if nodes is None:
        print("no Node/nodes array")
        return 2
    ids = {n.get("ID") or n.get("id") for n in nodes}
    missing = sorted(set(assign) - ids)
    if missing:
        print(f"node id not in graph: {missing}")
        return 2
    changed = 0
    for n in nodes:
        nid = n.get("ID") or n.get("id")
        if nid in assign:
            n["Zone"] = assign[nid]
            changed += 1
    json.dump(g, open(dst, "w"), indent=2, ensure_ascii=False)
    print(f"{dst}: {changed} node(s) zoned of {len(nodes)} -> {assign}")

    if design_in:
        d = json.load(open(design_in))
        d["graph"] = dst if dst.startswith("/") else d["graph"].rsplit("/", 1)[0] + "/" + dst.rsplit("/", 1)[-1]
        json.dump(d, open(design_out, "w"), indent=2, ensure_ascii=False)
        print(f"{design_out}: graph -> {d['graph']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
