#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GoH without pooling: candidate q-only vs q * hyperedge gain.

Compares:
- pooling (scene-weighted top-3)
- production GoH (pooling * gain)
- q_only (candidate nodes, no pooling, rho=1)
- q_gain (candidate nodes * hyperedge candidate gain, no pooling)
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
import run_official_goh_gohc as R  # noqa: E402
from graph.evidence_filter import aggregate_pair  # noqa: E402
from graph.hypergraph_builder import (  # noqa: E402
    aggregate_pair_with_hypergraph, build_higher_order_hyperedges,
    build_pair_hyperedge_index, hypergraph_candidate_gains,
)


def eval_preds(preds, pair_records):
    correct = total = 0
    for key, pred in preds.items():
        for rec in pair_records.get(key, []):
            gt = rec.get("gt")
            if isinstance(gt, int):
                total += 1
                correct += int(pred == gt)
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total}


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    duals = {str(a): build_higher_order_hyperedges(
        p, min_order=3, max_order=12, evidence_mode="top3",
        admission_policy="legacy") for a, p in graphs.items()}
    index = {a: build_pair_hyperedge_index(d) for a, d in duals.items()}
    nodes = data["nodes"]

    preds = {name: {} for name in ("pooling", "prod_goh", "q_only", "q_gain")}
    for key, recs in pair_records.items():
        album, pair = str(key[0]), tuple(key[1])
        incident = index.get(album, {}).get(tuple(sorted(str(x) for x in pair)), [])
        pool = aggregate_pair(recs, mode="top3")
        prod = aggregate_pair_with_hypergraph(
            recs, pair, incident, mode="top3") if incident else pool
        if pool:
            preds["pooling"][key] = pool["pred"]
        if prod:
            preds["prod_goh"][key] = prod["pred"]

        ids = data["by_album_pair"].get((album, pair), [])
        q_score = Counter()
        qg_score = Counter()
        gains = hypergraph_candidate_gains(recs, pair, incident, mode="top3") if incident else []
        gain_by_photo = {str(r.get("photo")): g for r, g in zip(recs, gains)}
        for nid in ids:
            node = nodes[nid]
            q_score[node.label] += node.q
            g = gain_by_photo.get(str(node.photo))
            gain = g.get(node.label, 1.0) if isinstance(g, dict) else 1.0
            qg_score[node.label] += node.q * gain
        if q_score:
            preds["q_only"][key] = max(q_score, key=lambda l: (q_score[l], -l))
        if qg_score:
            preds["q_gain"][key] = max(qg_score, key=lambda l: (qg_score[l], -l))

    out = {"pairs": len(pair_records),
           "hyperedges": {"evidence": sum(len(d["evidence"]) for d in duals.values()),
                          "conflict": sum(len(d["conflict"]) for d in duals.values())}}
    for name, p in preds.items():
        out[name] = eval_preds(p, pair_records)
        print(name, out[name])
    p = ROOT / "analysis" / "official_split" / "official_goh_no_pooling.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
