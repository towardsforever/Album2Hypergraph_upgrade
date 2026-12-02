#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnose triangle constraints on the OFFICIAL PIPA train split.

Uses the 12,057 unique candidate edges available in the legacy official-train
artifact (official train has 13,729 pairs), because cycle paths need edge keys
with person identities.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402


def gt_label(row):
    gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
    return Counter(gts).most_common(1)[0][0] if gts else None


def main():
    recs = common.load_train_candidates()
    rows = {}
    duplicates = 0
    for r in recs:
        key = (str(r["album"]), tuple(sorted(str(x) for x in r["persons"])))
        if key in rows:
            duplicates += 1
            rows[key].setdefault("gt", []).append(int(r["gt"]))
        else:
            rows[key] = {"gt": [int(r["gt"])], "edge_id": r.get("edge_id")}
    print("official train candidate records", len(recs), "unique edges", len(rows),
          "duplicate records", duplicates)
    print("official train edges total 13,729; candidate coverage %.2f%%" % (100 * len(rows) / 13729))

    paths = chc.enumerate_cycle_paths(rows, max_hops=3)
    by_order = Counter()
    for plist in paths.values():
        for p in plist:
            by_order[int(p["order"])] += 1
    print("targets with paths", sum(bool(paths.get(k)) for k in rows))
    print("paths by order", dict(by_order))

    body_counts = Counter()
    body_targets = defaultdict(Counter)
    inst = valid = 0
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

    print("triangle instances", inst, "valid", valid)
    print("unique ordered bodies", len(body_counts))
    print("unique unordered bodies", len({tuple(sorted(b)) for b in body_counts}))
    print("support distribution", Counter(
        ">=100" if n >= 100 else "20-99" if n >= 20 else "10-19" if n >= 10
        else "5-9" if n >= 5 else "1-4"
        for n in body_counts.values()))
    print("top bodies")
    for body, n in body_counts.most_common(20):
        dist = body_targets[body]
        top, topn = dist.most_common(1)[0]
        print(body, "support", n, "target", top,
              "purity", round(topn / n, 3), "dist", dict(dist.most_common(4)))

    purities = []
    for body, dist in body_targets.items():
        n = sum(dist.values())
        purities.append(max(dist.values()) / n)
    print("mean body top1 purity", round(sum(purities) / max(1, len(purities)), 3))
    print("bodies purity>=0.8", sum(p >= 0.8 for p in purities),
          "purity>=0.6", sum(p >= 0.6 for p in purities),
          "purity<0.5", sum(p < 0.5 for p in purities))

    # closed triangles independent of target paths
    by_album = defaultdict(dict)
    for (album, pair), row in rows.items():
        by_album[album][pair] = row
    all_tri = labeled_tri = 0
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

    out = {
        "records": len(recs), "unique_edges": len(rows), "duplicates": duplicates,
        "official_train_pairs": 13729,
        "candidate_coverage": len(rows) / 13729,
        "paths_by_order": dict(by_order),
        "targets_with_paths": sum(bool(paths.get(k)) for k in rows),
        "triangle_instances": inst, "valid_instances": valid,
        "unique_ordered_bodies": len(body_counts),
        "unique_unordered_bodies": len({tuple(sorted(b)) for b in body_counts}),
        "closed_triangles": all_tri, "fully_labeled_triangles": labeled_tri,
        "mean_body_purity": sum(purities) / max(1, len(purities)),
        "bodies_purity_ge_08": sum(p >= 0.8 for p in purities),
        "bodies_purity_ge_06": sum(p >= 0.6 for p in purities),
        "bodies_purity_lt_05": sum(p < 0.5 for p in purities),
        "support_distribution": dict(Counter(
            ">=100" if n >= 100 else "20-99" if n >= 20 else "10-19" if n >= 10
            else "5-9" if n >= 5 else "1-4" for n in body_counts.values())),
        "top_bodies": [{"body": list(b), "support": n,
                        "target": body_targets[b].most_common(1)[0][0],
                        "purity": body_targets[b].most_common(1)[0][1] / n,
                        "dist": dict(body_targets[b].most_common(6))}
                       for b, n in body_counts.most_common(20)],
    }
    p = ROOT / "analysis" / "official_split" / "official_triangle_diagnosis.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
