#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage ablation: MLLM -> +GoH -> +GoHC -> full."""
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
    Xtr, ytr, _ = ch._feature_matrix(data, "hypergraph", albums["train"])
    Xva, yva, _ = ch._feature_matrix(data, "hypergraph", albums["val"])
    clf, cfg, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    rho_rank = {n.node_id: 1.0 for n in data["nodes"]}
    rho_test = ch._node_reliability_map(clf, data, "hypergraph", albums["test"])
    rows_rank = selective._pair_trace(data, rho_rank, pair_records, split_pairs["test"])
    rows_proxy = selective._pair_trace(data, rho_test, pair_records, split_pairs["test"])
    rows_tr = selective._pair_trace(data, rho_rank, pair_records, split_pairs["train"])
    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=4)
    table, raw = Cv.build_table(rows_tr, paths_tr, list(rows_tr), orders=(3, 4), min_support=5)
    out = {"scorer": cfg, "table": {"bodies": len(table.posterior), "raw": raw},
           "mllm_top1": R.eval_mllm_top1(split_pairs["test"]),
           "mllm_goH": R.eval_preds({k: v.get("hyper_pred") for k, v in rows_proxy.items()},
                                    split_pairs["test"])}
    # GoHC applied to raw MLLM candidate rows (no learned GoH reliability)
    paths_rank = chc.enumerate_cycle_paths(rows_rank, max_hops=4)
    pred_rank, nf_rank, _ = Ic.icm(rows_rank, paths_rank, table, 0.10, 2.0, orders=(3, 4), limit=4)
    out["mllm_gohc"] = R.eval_preds(pred_rank, split_pairs["test"])
    out["mllm_gohc"]["shift"] = R.shift_metrics(
        {k: v.get("hyper_pred") for k, v in rows_rank.items()}, pred_rank, split_pairs["test"])
    # full
    paths_proxy = chc.enumerate_cycle_paths(rows_proxy, max_hops=4)
    pred_full, nf_full, _ = Ic.icm(rows_proxy, paths_proxy, table, 0.10, 2.0, orders=(3, 4), limit=4)
    out["full"] = R.eval_preds(pred_full, split_pairs["test"])
    out["full"]["shift"] = R.shift_metrics(
        {k: v.get("hyper_pred") for k, v in rows_proxy.items()}, pred_full, split_pairs["test"])
    out["goh_rank_only"] = R.eval_preds({k: v.get("hyper_pred") for k, v in rows_rank.items()},
                                        split_pairs["test"])
    p = R.OUT / "official_stage_ablation.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    # --- audit dump: per-pair predictions and per-photo MLLM records ---
    import json as _json
    trace = []
    for key, row in rows_proxy.items():
        trace.append({
            "key": key,
            "pair": row["key"][1],
            "gt": row["gt"],
            "base_pred": row.get("base_pred"),
            "goh_pred": row.get("hyper_pred"),
            "full_pred": pred_full.get(key),
            "base_scores": row.get("base_scores", {}),
            "goh_scores": row.get("hyper_scores", {}),
            "n_photos": row.get("n_photos"),
        })
    (R.OUT / "official_stage_traces.jsonl").write_text(
        "".join(_json.dumps(x, ensure_ascii=False) + "\n" for x in trace),
        encoding="utf-8")
    photo_rows = []
    for key, recs in pair_records.items():
        for rec in recs:
            photo_rows.append({"key": key, "photo": rec.get("photo"),
                               "rel": rec.get("rel"), "cands": rec.get("cands"),
                               "gt": rec.get("gt")})
    (R.OUT / "official_stage_photo_mllm.jsonl").write_text(
        "".join(_json.dumps(x, ensure_ascii=False) + "\n" for x in photo_rows),
        encoding="utf-8")
    print("saved traces", len(trace), "photo rows", len(photo_rows))
    print("saved", p)


if __name__ == "__main__":
    main()

