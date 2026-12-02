#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the production GoH path on official test: pooling + hyperedge gains.

This is the path in graph/memory_store.py:
  aggregate_pair_weighted(records, candidate_gains=hypergraph_candidate_gains(...))
It is different from the official ablation's selective._pair_trace path.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
from graph.evidence_filter import aggregate_pair  # noqa: E402
from graph.hypergraph_builder import (  # noqa: E402
    aggregate_pair_with_hypergraph, build_higher_order_hyperedges,
    build_pair_hyperedge_index,
)


def main():
    records = common.load_split_candidates("test")
    graphs = common.build_graphs(records)
    pair_records = {}
    for album, photos in graphs.items():
        for photo, pdata in photos.items():
            for pair, rec in pdata["pairs"].items():
                pair_records.setdefault((str(album), tuple(pair)), []).append(
                    dict(rec, photo=str(photo)))
    split_pairs = common.split_pairs_from_records(records)

    duals = {}
    for album, photos in graphs.items():
        duals[str(album)] = build_higher_order_hyperedges(
            photos, min_order=3, max_order=12, evidence_mode="top3",
            admission_policy="legacy",
        )
    index = {aid: build_pair_hyperedge_index(dual) for aid, dual in duals.items()}

    out = {"pairs": len(pair_records), "pooling": {}, "goh_hypergraph": {}}
    preds_pool, preds_goh = {}, {}
    for (album, pair), recs in pair_records.items():
        key = (str(album), tuple(pair))
        agg_pool = aggregate_pair(recs, mode="top3")
        incident = index.get(str(album), {}).get(tuple(sorted(str(x) for x in pair)), [])
        agg_goh = aggregate_pair_with_hypergraph(
            recs, pair, incident, mode="top3", topology_beta=0.5,
        ) if incident else agg_pool
        if agg_pool:
            preds_pool[key] = agg_pool["pred"]
        if agg_goh:
            preds_goh[key] = agg_goh["pred"]
    out["hypergraph_stats"] = {
        "albums": len(duals),
        "evidence_hyperedges": sum(len(d["evidence"]) for d in duals.values()),
        "conflict_hyperedges": sum(len(d["conflict"]) for d in duals.values()),
        "pairs_with_incident": sum(
            1 for (album, pair), _ in pair_records.items()
            if index.get(str(album), {}).get(tuple(sorted(str(x) for x in pair)))
        ),
    }
    for name, preds in (("pooling", preds_pool), ("goh_hypergraph", preds_goh)):
        correct = total = 0
        for key, pred in preds.items():
            for gt in split_pairs.get(key, {}).get("edges") or []:
                total += 1
                correct += int(pred == gt)
        out[name] = {"accuracy": 100.0 * correct / total if total else 0.0,
                     "correct": correct, "total": total}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    p = ROOT / "analysis" / "official_split" / "official_goh_production.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
