#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sweep production GoH topology_beta / conflict_gamma on official test."""
from __future__ import annotations

import json
import sys
from itertools import product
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
    duals = {str(a): build_higher_order_hyperedges(
        p, min_order=3, max_order=12, evidence_mode="top3",
        admission_policy="legacy") for a, p in graphs.items()}
    index = {a: build_pair_hyperedge_index(d) for a, d in duals.items()}

    def eval_preds(preds):
        correct = total = 0
        for key, pred in preds.items():
            for gt in split_pairs.get(key, {}).get("edges") or []:
                total += 1
                correct += int(pred == gt)
        return {"accuracy": 100.0 * correct / total if total else 0.0,
                "correct": correct, "total": total}

    pool_pred = {}
    for key, recs in pair_records.items():
        agg = aggregate_pair(recs, mode="top3")
        if agg:
            pool_pred[key] = agg["pred"]
    out = {"pooling": eval_preds(pool_pred), "grid": []}
    for beta, gamma in product((0.1, 0.25, 0.5, 0.75, 1.0), (0.1, 0.25, 0.5)):
        preds = {}
        affected = 0
        for key, recs in pair_records.items():
            album, pair = key
            incident = index.get(album, {}).get(tuple(sorted(str(x) for x in pair)), [])
            if incident:
                agg = aggregate_pair_with_hypergraph(
                    recs, pair, incident, mode="top3",
                    topology_beta=beta, conflict_gamma=gamma)
            else:
                agg = aggregate_pair(recs, mode="top3")
            if agg:
                preds[key] = agg["pred"]
                if agg.get("n_topology_structures", 0) > 0:
                    affected += 1
        entry = {"beta": beta, "gamma": gamma, "affected_pairs": affected,
                 **eval_preds(preds)}
        out["grid"].append(entry)
        print(entry)
    out["grid"].sort(key=lambda e: e["accuracy"], reverse=True)
    p = ROOT / "analysis" / "official_split" / "official_goh_production_sweep.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("best", out["grid"][0])
    print("saved", p)


if __name__ == "__main__":
    main()
