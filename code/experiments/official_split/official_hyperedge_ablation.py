#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GoG and per-family hyperedge ablations on merged official 5,104."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from experiments import experiment_candidate_hypergraph_reliability as ch  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
import official_gohc_v3_coverage as Cv  # noqa: E402
import official_gohc_v3_icm as Ic  # noqa: E402

MERGED = ROOT / "data" / "PIPA" / "official_candidates_test_glm-5.3-flash_merged_v4.jsonl"

# _base_features: 0..15 scalar, 16..18 rank, 19..34 label; hypergraph: 35..57
FAMILIES = {
    "w/o pair": [4, 5, 6, 7, 8, 9, 10, 35, 36, 37, 38, 39, 40, 41, 42],
    "w/o pair-relation": [43, 44, 45, 46],
    "w/o context": [11, 12, 13, 47, 48, 49, 50],
    "w/o triad": [51, 52, 53, 54],
}


def fit_eval(Xtr, ytr, Xva, yva, Xte, data, pair_records, split_pairs, albums,
             feature_set="hypergraph", zero_cols=None):
    clf = HistGradientBoostingClassifier(learning_rate=0.10, max_leaf_nodes=15,
                                         max_iter=220, l2_regularization=0.02,
                                         early_stopping=True, validation_fraction=0.15,
                                         random_state=42)
    clf.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    rho = {}
    ids = []
    Xall, _, all_ids = ch._feature_matrix(data, feature_set, albums["test"], require_gt=False)
    if zero_cols:
        Xall = Xall.copy()
        Xall[:, zero_cols] = 0.0
    prob = clf.predict_proba(Xall)[:, 1]
    rho = {i: float(p) for i, p in zip(all_ids, prob)}
    rows = selective._pair_trace(data, rho, pair_records, split_pairs["test"])
    goh = {k: v.get("hyper_pred") for k, v in rows.items()}
    return R.eval_preds(goh, split_pairs["test"]), rows


def main():
    common.TEST_CANDIDATES = MERGED
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    Xtr0, ytr, _ = ch._feature_matrix(data, "hypergraph", albums["train"])
    Xva0, yva, _ = ch._feature_matrix(data, "hypergraph", albums["val"])
    # train rows/paths/table
    rows_tr = selective._pair_trace(data, {n.node_id: 1.0 for n in data["nodes"]},
                                    pair_records, split_pairs["train"])
    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=4)
    table, _ = Cv.build_table(rows_tr, paths_tr, list(rows_tr), orders=(3, 4), min_support=5)

    out = {"records": len(records["test"])}
    variants = {}
    # GoG: base + graph features
    Xtrg, ytrg, _ = ch._feature_matrix(data, "graph", albums["train"])
    Xvag, yvag, _ = ch._feature_matrix(data, "graph", albums["val"])
    goh_m, rows = fit_eval(Xtrg, ytrg, Xvag, yvag, None, data, pair_records,
                           split_pairs, albums, feature_set="graph")
    variants["GoG"] = {"goh": goh_m}
    # full / family ablated
    for name, cols in [("Full GoH", [])] + list(FAMILIES.items()):
        Xtr = Xtr0.copy(); Xva = Xva0.copy()
        if cols:
            Xtr[:, cols] = 0.0; Xva[:, cols] = 0.0
        goh_m, rows = fit_eval(Xtr, ytr, Xva, yva, None, data, pair_records,
                               split_pairs, albums, zero_cols=cols or None)
        paths = chc.enumerate_cycle_paths(rows, max_hops=4)
        pred, _, _ = Ic.icm(rows, paths, table, 0.10, 2.0, orders=(3, 4), limit=4)
        variants[name] = {"goh": goh_m,
                          "factor": R.eval_preds(pred, split_pairs["test"]),
                          "shift": R.shift_metrics({k: v.get("hyper_pred") for k, v in rows.items()},
                                                   pred, split_pairs["test"])}
    out["variants"] = variants
    p = R.OUT / "official_hyperedge_ablation.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
