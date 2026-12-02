#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Factor-graph GoHC on merged official test 5,104 (full-image + pair fallback)."""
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
import official_gohc_v3_coverage as Cv  # noqa: E402
import official_gohc_v3_icm as Ic  # noqa: E402

MERGED = ROOT / "data" / "PIPA" / "official_candidates_test_glm-5.3-flash_merged_v4.jsonl"


def main():
    common.TEST_CANDIDATES = MERGED
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    print("test records", len(records["test"]), "pairs", len(split_pairs["test"]), flush=True)
    Xtr, ytr, _ = ch._feature_matrix(data, "hypergraph", albums["train"])
    Xva, yva, _ = ch._feature_matrix(data, "hypergraph", albums["val"])
    clf, cfg, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    print("scorer", cfg, flush=True)
    rho_rank = {n.node_id: 1.0 for n in data["nodes"]}
    rho_test = ch._node_reliability_map(clf, data, "hypergraph", albums["test"])
    rows_rank = selective._pair_trace(data, rho_rank, pair_records, split_pairs["test"])
    rows_proxy = selective._pair_trace(data, rho_test, pair_records, split_pairs["test"])
    rows_tr = selective._pair_trace(data, rho_rank, pair_records, split_pairs["train"])

    out = {"records": len(records["test"]), "pairs": len(split_pairs["test"]),
           "scorer": cfg,
           "mllm_top1": R.eval_mllm_top1(split_pairs["test"]),
           "pooling": R.ch._predict_album_aggregate(pair_records, split_pairs["test"], mode="top3")}
    out["goh_rank"] = R.eval_preds({k: v.get("hyper_pred") for k, v in rows_rank.items()}, split_pairs["test"])
    out["goh_proxy"] = R.eval_preds({k: v.get("hyper_pred") for k, v in rows_proxy.items()}, split_pairs["test"])

    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=4)
    paths_te = chc.enumerate_cycle_paths(rows_proxy, max_hops=4)
    table, raw = Cv.build_table(rows_tr, paths_tr, list(rows_tr), orders=(3, 4), min_support=5)
    out["table"] = {"bodies": len(table.posterior), "raw": raw}
    out["factor_graph"] = []
    for mu in (0.05, 0.10, 0.20):
        pred, nf, chg = Ic.icm(rows_proxy, paths_te, table, mu, 2.0,
                               orders=(3, 4), limit=4)
        m = R.eval_preds(pred, split_pairs["test"])
        m["shift"] = R.shift_metrics(
            {k: v.get("hyper_pred") for k, v in rows_proxy.items()}, pred, split_pairs["test"])
        m["mu"] = mu
        m["factors"] = nf
        m["iter_changes"] = chg
        out["factor_graph"].append(m)
    p = R.OUT / "official_factor_merged.json"

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o

    p.write_text(json.dumps(clean(out), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
