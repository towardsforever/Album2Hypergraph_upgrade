#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Logical violation on the official PIPA test set (5,104 edges)."""
from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]
import common, run_official_goh_gohc as R
from experiments import experiment_candidate_hypergraph_selective as selective
from experiments import experiment_candidate_hypergraph_reliability as ch
from models import cycle_hyperedge_constraint as chc
import official_gohc_v3_coverage as Cv
import official_gohc_v3_icm as Ic
from logical_inconsistency import constraint_violation

MERGED = ROOT / "data" / "PIPA" / "official_candidates_test_glm-5.3-flash_merged_v4.jsonl"

def main():
    common.TEST_CANDIDATES = MERGED
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    Xtr, ytr, _ = ch._feature_matrix(data, "hypergraph", albums["train"])
    Xva, yva, _ = ch._feature_matrix(data, "hypergraph", albums["val"])
    clf, cfg, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    rho_test = ch._node_reliability_map(clf, data, "hypergraph", albums["test"])
    rows_proxy = selective._pair_trace(data, rho_test, pair_records, split_pairs["test"])
    rows_rank = selective._pair_trace(data, {n.node_id: 1.0 for n in data["nodes"]}, pair_records, split_pairs["test"])
    rows_tr = selective._pair_trace(data, {n.node_id: 1.0 for n in data["nodes"]}, pair_records, split_pairs["train"])
    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=4)
    table, _ = Cv.build_table(rows_tr, paths_tr, list(rows_tr), orders=(3, 4), min_support=5)
    paths_te = chc.enumerate_cycle_paths(rows_proxy, max_hops=4)
    goh_pred = {k: v.get("hyper_pred") for k, v in rows_proxy.items()}
    fg_pred, _, _ = Ic.icm(rows_proxy, paths_te, table, 0.10, 2.0, orders=(3, 4), limit=4)
    out = {"records": len(rows_proxy), "table_bodies": len(table.posterior)}
    for name, pred in (("goh", goh_pred), ("factor_gohc", fg_pred)):
        total, viol, details = constraint_violation(rows_proxy, paths_te, table, pred)
        out[name] = {"constrained_targets": total, "violations": viol,
                     "violation_rate": 100 * viol / total if total else 0.0}
        out[name + "_details"] = details
    p = ROOT / "analysis" / "official_split" / "logical_inconsistency_official.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("goh", "factor_gohc")}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
