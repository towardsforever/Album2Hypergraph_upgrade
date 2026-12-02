#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Structural GoG / hyperedge-family ablation on merged official 5,104.

Unlike zero-feature masking, each variant rebuilds the hypergraph index with
only the selected edge families.  Pair/photo base statistics are also masked
when their family is removed, so the model cannot recover the deleted
structure from a stale base feature.
"""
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
ALL = {"pair", "same_relation", "context", "triad"}
PAIR_BASE = [4, 5, 6, 7, 8, 9, 10]
PHOTO_BASE = [11, 12, 13]


def load():
    common.TEST_CANDIDATES = MERGED
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    return records, graphs, data, pair_records, split_pairs, albums


def matrix(data, albums, families, feature_set="hypergraph"):
    data["_index"] = ch._prepare_index(data, include_families=families)
    Xtr, ytr, _ = ch._feature_matrix(data, feature_set, albums["train"])
    Xva, yva, _ = ch._feature_matrix(data, feature_set, albums["val"])
    Xte, _, ids = ch._feature_matrix(data, feature_set, albums["test"], require_gt=False)
    return Xtr, ytr, Xva, yva, Xte, ids


def fit(Xtr, ytr, Xva, yva):
    clf = HistGradientBoostingClassifier(learning_rate=0.10, max_leaf_nodes=15,
                                         max_iter=220, l2_regularization=0.02,
                                         early_stopping=True, validation_fraction=0.15,
                                         random_state=42)
    clf.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    return clf


def run_variant(data, pair_records, split_pairs, albums, families,
                feature_set="hypergraph", zero_base=None):
    Xtr, ytr, Xva, yva, Xte, ids = matrix(data, albums, families, feature_set)
    if zero_base:
        for X in (Xtr, Xva, Xte):
            X[:, zero_base] = 0.0
    clf = fit(Xtr, ytr, Xva, yva)
    rho = {i: float(p) for i, p in zip(ids, clf.predict_proba(Xte)[:, 1])}
    rows = selective._pair_trace(data, rho, pair_records, split_pairs["test"])
    base = {k: v.get("hyper_pred") for k, v in rows.items()}
    return base, rows


def main():
    records, graphs, data, pair_records, split_pairs, albums = load()
    # train rows for the composition table (full graph; table is independent)
    data["_index"] = ch._prepare_index(data)
    rows_tr = selective._pair_trace(data, {n.node_id: 1.0 for n in data["nodes"]},
                                    pair_records, split_pairs["train"])
    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=4)
    table, _ = Cv.build_table(rows_tr, paths_tr, list(rows_tr), orders=(3, 4), min_support=5)

    out = {"records": len(records["test"]), "variants": {}}
    specs = [
        ("GoG", ALL, "graph", None),
        ("Full GoH", ALL, "hypergraph", None),
        ("w/o pair", ALL - {"pair"}, "hypergraph", PAIR_BASE),
        ("w/o pair-relation", ALL - {"same_relation"}, "hypergraph", None),
        ("w/o context", ALL - {"context"}, "hypergraph", PHOTO_BASE),
        ("w/o triad", ALL - {"triad"}, "hypergraph", None),
    ]
    for name, fams, fs, zero_base in specs:
        print("RUN", name, sorted(fams), fs, zero_base, flush=True)
        base, rows = run_variant(data, pair_records, split_pairs, albums,
                                 fams, fs, zero_base)
        paths = chc.enumerate_cycle_paths(rows, max_hops=4)
        pred, _, _ = Ic.icm(rows, paths, table, 0.10, 2.0, orders=(3, 4), limit=4)
        out["variants"][name] = {
            "families": sorted(fams),
            "feature_set": fs,
            "goh": R.eval_preds(base, split_pairs["test"]),
            "factor": R.eval_preds(pred, split_pairs["test"]),
            "shift": R.shift_metrics(base, pred, split_pairs["test"]),
        }
        print(name, out["variants"][name]["goh"], out["variants"][name]["factor"], flush=True)

    p = R.OUT / "official_structural_ablation.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
