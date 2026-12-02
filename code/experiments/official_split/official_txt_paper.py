#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Paper-version GoH (trained 58-feature scorer) + GoHC on txt split."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from experiments import experiment_candidate_hypergraph_reliability as ch  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
import official_txt_eval as E  # noqa: E402
import official_gohc_v3_coverage as Cv  # noqa: E402
import official_gohc_v3_icm as Ic  # noqa: E402


def main():
    records = E.build_records()
    graphs = common.build_graphs(records)
    data = ch._build_nodes(graphs, mode="top3")
    data["_index"] = ch._prepare_index(data)
    pair_records = ch._records_by_pair(graphs)
    split_pairs = common.split_pairs_from_records(records)
    albums_te = {r["album"] for r in records}

    tr_records, tr_graphs, tr_data, tr_pairs, tr_splits, tr_albums = R.build_arrays()
    Xtr, ytr, _ = ch._feature_matrix(tr_data, "hypergraph", tr_albums["train"])
    Xva, yva, _ = ch._feature_matrix(tr_data, "hypergraph", tr_albums["val"])
    clf, cfg, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    print("scorer", cfg, "train/val", len(ytr), len(yva))
    rho = ch._node_reliability_map(clf, data, "hypergraph", albums_te)
    rows_proxy = selective._pair_trace(data, rho, pair_records, split_pairs)
    rows_rank = selective._pair_trace(data, {n.node_id: 1.0 for n in data["nodes"]},
                                      pair_records, split_pairs)

    out = {"records": len(records), "pairs": len(rows_rank),
           "scorer": cfg, "train_nodes": int(len(ytr)), "val_nodes": int(len(yva))}
    out["pooling"] = R.eval_preds({k: v.get("base_pred") for k, v in rows_rank.items()}, split_pairs)
    out["goh_rank"] = R.eval_preds({k: v.get("hyper_pred") for k, v in rows_rank.items()}, split_pairs)
    out["goh_proxy"] = R.eval_preds({k: v.get("hyper_pred") for k, v in rows_proxy.items()}, split_pairs)

    paths = chc.enumerate_cycle_paths(rows_rank, max_hops=3)
    tr_rows = selective._pair_trace(tr_data, {n.node_id: 1.0 for n in tr_data["nodes"]},
                                    tr_pairs, tr_splits["train"])
    paths_tr = chc.enumerate_cycle_paths(tr_rows, max_hops=3)
    rules, prior = chc.mine_composition_rules(tr_rows, paths_tr)
    profiles = chc.build_cycle_profile(rows_rank, paths, rules, prior, **R.FROZEN_PROFILE)
    corrected = chc.rerank(rows_rank, profiles, **R.FROZEN_RERANK)
    path_pred = {k: v.get("cycle_pred") for k, v in corrected.items()}
    out["goh_rank_path_gohc"] = R.eval_preds(path_pred, split_pairs)
    out["goh_rank_path_gohc"]["shift"] = R.shift_metrics(
        {k: v.get("hyper_pred") for k, v in rows_rank.items()}, path_pred, split_pairs)

    paths_proxy = chc.enumerate_cycle_paths(rows_proxy, max_hops=3)
    profiles_proxy = chc.build_cycle_profile(rows_proxy, paths_proxy, rules, prior,
                                             **R.FROZEN_PROFILE)
    corrected_proxy = chc.rerank(rows_proxy, profiles_proxy, **R.FROZEN_RERANK)
    path_proxy = {k: v.get("cycle_pred") for k, v in corrected_proxy.items()}
    out["goh_proxy_path_gohc"] = R.eval_preds(path_proxy, split_pairs)
    out["goh_proxy_path_gohc"]["shift"] = R.shift_metrics(
        {k: v.get("hyper_pred") for k, v in rows_proxy.items()}, path_proxy, split_pairs)

    # Confidence-gated GoHC: apply path replacement only on low-margin GoH pairs.
    out["gated_path"] = []
    for tau in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        pred = {}
        for k, row in rows_proxy.items():
            margin = float(row.get("hyper_margin", 1.0) or 0.0)
            pred[k] = path_proxy[k] if margin < tau else row.get("hyper_pred")
        m = R.eval_preds(pred, split_pairs)
        m["shift"] = R.shift_metrics(
            {k: v.get("hyper_pred") for k, v in rows_proxy.items()}, pred, split_pairs)
        m["tau"] = tau
        out["gated_path"].append(m)

    # Select tau on official val, then apply to txt test once.
    rho_val = ch._node_reliability_map(clf, tr_data, "hypergraph", tr_albums["val"])
    rows_val = selective._pair_trace(tr_data, rho_val, tr_pairs, tr_splits["val"])
    paths_val = chc.enumerate_cycle_paths(rows_val, max_hops=3)
    profiles_val = chc.build_cycle_profile(rows_val, paths_val, rules, prior,
                                           **R.FROZEN_PROFILE)
    corrected_val = chc.rerank(rows_val, profiles_val, **R.FROZEN_RERANK)
    path_val = {k: v.get("cycle_pred") for k, v in corrected_val.items()}
    val_grid = []
    for tau in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        pred = {}
        for k, row in rows_val.items():
            margin = float(row.get("hyper_margin", 1.0) or 0.0)
            pred[k] = path_val.get(k, row.get("hyper_pred")) if margin < tau else row.get("hyper_pred")
        m = R.eval_preds(pred, tr_splits["val"])
        m["tau"] = tau
        val_grid.append(m)
    best_val = max(val_grid, key=lambda x: (x["accuracy"], x["correct"]))
    out["val_gate"] = val_grid
    out["selected_tau"] = best_val["tau"]
    pred_test = {}
    for k, row in rows_proxy.items():
        margin = float(row.get("hyper_margin", 1.0) or 0.0)
        pred_test[k] = path_proxy[k] if margin < best_val["tau"] else row.get("hyper_pred")
    out["gated_test"] = R.eval_preds(pred_test, split_pairs)
    out["gated_test"]["shift"] = R.shift_metrics(
        {k: v.get("hyper_pred") for k, v in rows_proxy.items()}, pred_test, split_pairs)

    # Per-source breakdown: original full-image rows vs the 564 txt fallback rows.
    source_by_key = {}
    for r in records:
        k = (str(r["album"]), tuple(r["persons"]))
        source_by_key.setdefault(k, set()).add(r.get("source", "unknown"))
    for source in ("full_image", "txt_fallback"):
        keys = [k for k, s in source_by_key.items() if s == {source}]
        if not keys:
            continue
        sp = {k: split_pairs[k] for k in keys if k in split_pairs}
        out[f"by_source_{source}"] = {
            "pairs": len(keys),
            "goh_proxy": R.eval_preds({k: rows_proxy[k].get("hyper_pred") for k in keys}, sp),
            "proxy_path_gohc": R.eval_preds({k: path_proxy[k] for k in keys}, sp),
        }
        out[f"by_source_{source}"]["proxy_path_gohc"]["shift"] = R.shift_metrics(
            {k: rows_proxy[k].get("hyper_pred") for k in keys},
            {k: path_proxy[k] for k in keys}, sp)
    out["rules"] = len(rules)

    # Factor-graph graft: GoH proxy unary + train-mined composition factors.
    table, _ = Cv.build_table(tr_rows, paths_tr, list(tr_rows),
                              orders=(3, 4), min_support=5)
    out["factor_graph"] = []
    for mu in (0.05, 0.10, 0.20):
        fg_pred, nf, chg = Ic.icm(rows_proxy, paths_proxy, table, mu, 2.0,
                                  orders=(3, 4), limit=4)
        m = R.eval_preds(fg_pred, split_pairs)
        m["shift"] = R.shift_metrics(
            {k: v.get("hyper_pred") for k, v in rows_proxy.items()}, fg_pred, split_pairs)
        m["mu"] = mu
        m["factors"] = nf
        m["iter_changes"] = chg
        out["factor_graph"].append(m)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    p = ROOT / "analysis" / "official_split" / "txt_split_paper_version.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
