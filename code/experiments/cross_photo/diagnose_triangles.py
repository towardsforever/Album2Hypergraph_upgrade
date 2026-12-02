#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnose triangle factor coverage in the local train split."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
sys.path[:0] = [str(ROOT), str(EXP), str(ROOT / "experiments" / "cross_photo")]

import bayes_proto as bp  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402


def gt_label(row):
    gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
    return gts[0] if gts and len(set(gts)) == 1 else None


def main():
    data = bp.E.rpc._setup()
    rows = data["train"]
    paths = chc.enumerate_cycle_paths(rows, max_hops=3)
    print("train edges", len(rows))
    print("targets with paths", sum(bool(paths.get(k)) for k in rows))
    by_order = Counter()
    for k, plist in paths.items():
        for p in plist:
            by_order[int(p["order"])] += 1
    print("paths by order", dict(by_order))

    body_counts = Counter()
    body_targets = defaultdict(Counter)
    body_edges = defaultdict(set)
    inst = 0
    valid = 0
    for key, row in rows.items():
        c = gt_label(row)
        if c is None:
            continue
        for p in paths.get(key, []):
            if int(p["order"]) != 3:
                continue
            s1, s2 = p.get("support_keys") or []
            r1, r2 = rows.get(tuple(s1)), rows.get(tuple(s2))
            if not r1 or not r2:
                continue
            inst += 1
            a, b = gt_label(r1), gt_label(r2)
            if a is None or b is None:
                continue
            valid += 1
            body_counts[(a, b)] += 1
            body_targets[(a, b)][c] += 1
            body_edges[(a, b)].update([tuple(s1), tuple(s2), tuple(key)])

    print("triangle instances", inst, "valid", valid)
    print("unique ordered bodies", len(body_counts))
    print("unique unordered bodies", len({tuple(sorted(b)) for b in body_counts}))
    print("support distribution", Counter(
        ">=20" if n >= 20 else "10-19" if n >= 10 else "5-9" if n >= 5 else "1-4"
        for n in body_counts.values()))
    print("top bodies")
    for body, n in body_counts.most_common(15):
        dist = body_targets[body]
        top, topn = dist.most_common(1)[0]
        print(body, "support", n, "target", top, "purity", round(topn / n, 3),
              "dist", dict(dist.most_common(4)))

    # all closed triangles in the train graph, independent of target paths
    by_album = defaultdict(dict)
    for (album, pair), row in rows.items():
        by_album[str(album)][tuple(pair)] = row
    all_tri = 0
    labeled_tri = 0
    for album, graph in by_album.items():
        adj = defaultdict(set)
        for a, b in graph:
            adj[a].add(b)
            adj[b].add(a)
        seen = set()
        for a in adj:
            for b in adj[a]:
                for c in adj[a] & adj[b]:
                    tri = tuple(sorted((a, b, c)))
                    if tri in seen:
                        continue
                    seen.add(tri)
                    if all(tuple(sorted(e)) in graph for e in ((a, b), (a, c), (b, c))):
                        all_tri += 1
                        if all(gt_label(graph[tuple(sorted(e))]) is not None
                               for e in ((a, b), (a, c), (b, c))):
                            labeled_tri += 1
    print("closed triangles all", all_tri, "fully labeled", labeled_tri)

    # body purity / entropy
    purities = []
    for body, dist in body_targets.items():
        n = sum(dist.values())
        purities.append(max(dist.values()) / n)
    print("mean body top1 purity", round(sum(purities) / max(1, len(purities)), 3))
    print("bodies purity>=0.8", sum(p >= 0.8 for p in purities),
          "purity>=0.6", sum(p >= 0.6 for p in purities),
          "purity<0.5", sum(p < 0.5 for p in purities))


if __name__ == "__main__":
    main()
