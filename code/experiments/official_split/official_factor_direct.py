#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Direct-GoH factor graph: no pooling anywhere in the base distribution.

Base = Eq.5 q_e(c) = sum_n q_n rho_n 1[r_n=c], with trained 58-feature scorer.
Factor graph = train-mined composition factors + ICM.
mu selected on official val; official test evaluated once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from experiments import experiment_candidate_hypergraph_reliability as ch  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
import official_gohc_v3_coverage as Cv  # noqa: E402
import official_gohc_v3_icm as Ic  # noqa: E402


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    Xtr, ytr, _ = ch._feature_matrix(data, "hypergraph", albums["train"])
    Xva, yva, _ = ch._feature_matrix(data, "hypergraph", albums["val"])
    clf, cfg, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    rho_rank = {n.node_id: 1.0 for n in data["nodes"]}
    rho_val = ch._node_reliability_map(clf, data, "hypergraph", albums["val"])
    rho_test = ch._node_reliability_map(clf, data, "hypergraph", albums["test"])
    rows_val = selective._pair_trace(data, rho_val, pair_records, split_pairs["val"])
    rows_test = selective._pair_trace(data, rho_test, pair_records, split_pairs["test"])
    rows_tr = selective._pair_trace(data, rho_rank, pair_records, split_pairs["train"])

    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=4)
    paths_val = chc.enumerate_cycle_paths(rows_val, max_hops=4)
    paths_test = chc.enumerate_cycle_paths(rows_test, max_hops=4)
    table, raw = Cv.build_table(rows_tr, paths_tr, list(rows_tr), orders=(3, 4), min_support=5)
    out = {"scorer": cfg, "table": {"bodies": len(table.posterior), "raw": raw},
           "pairs": len(rows_test)}
    out["goh_proxy_val"] = R.eval_preds({k: v.get("hyper_pred") for k, v in rows_val.items()}, split_pairs["val"])
    out["goh_proxy_test"] = R.eval_preds({k: v.get("hyper_pred") for k, v in rows_test.items()}, split_pairs["test"])

    val_grid = []
    for mu in (0.05, 0.075, 0.10, 0.15, 0.20):
        pred, nf, chg = Ic.icm(rows_val, paths_val, table, mu, 2.0, orders=(3, 4), limit=4)
        m = R.eval_preds(pred, split_pairs["val"])
        m["mu"] = mu
        val_grid.append(m)
    best = max(val_grid, key=lambda x: (x["accuracy"], x["correct"]))
    out["val_grid"] = val_grid
    out["selected_mu"] = best["mu"]

    pred_test, nf, chg = Ic.icm(rows_test, paths_test, table, best["mu"], 2.0,
                                orders=(3, 4), limit=4)
    m = R.eval_preds(pred_test, split_pairs["test"])
    m["shift"] = R.shift_metrics(
        {k: v.get("hyper_pred") for k, v in rows_test.items()}, pred_test, split_pairs["test"])
    m["factors"] = nf
    m["iter_changes"] = chg
    m["mu"] = best["mu"]
    out["factor_test"] = m
    p = R.OUT / "official_factor_direct.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
