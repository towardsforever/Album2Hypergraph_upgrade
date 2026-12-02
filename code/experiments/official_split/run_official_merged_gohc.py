#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate GoH/GoHC on the merged 5,106 official test candidates.

Full-image rows (4,318) + pair-image fallback rows (788, 786 valid) = 5,104
usable rows (99.96% of 5,106). The two input kinds are reported separately;
the merged number is a coverage-complete sensitivity analysis, not a
same-input result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
import run_official_goh_gohc as R  # noqa: E402
import run_official_gohc_v2 as V2  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402

MERGED = ROOT / "data" / "PIPA" / "official_candidates_test_glm-5.3-flash_merged_v4.jsonl"


def main():
    common.TEST_CANDIDATES = MERGED
    logger = lambda m: print(m, flush=True)
    records, graphs, data, pair_records, split_pairs, album_sets = R.build_arrays()
    logger(f"test records: {len(records['test'])}; official pairs: {len(split_pairs['test'])}")

    rho_uniform = {node.node_id: 1.0 for node in data["nodes"]}
    rows = {}
    for split in ("train", "val", "test"):
        rows[split] = selective._pair_trace(data, rho_uniform, pair_records, split_pairs[split])

    base_pred = {k: v.get("hyper_pred") for k, v in rows["test"].items()}
    top1 = R.eval_mllm_top1(split_pairs["test"])
    pooling = R.ch._predict_album_aggregate(pair_records, split_pairs["test"], mode="top3")
    base_metric = R.eval_preds(base_pred, split_pairs["test"])
    out = {
        "coverage": {
            "official_instances": 5106,
            "candidate_records": len(records["test"]),
            "coverage": len(records["test"]) / len(split_pairs["test"]),
        },
        "mllm_top1": top1,
        "pooling": {k: pooling[k] for k in ("accuracy", "correct", "total")},
        "goh_rank_only": base_metric,
    }
    logger(json.dumps(out, ensure_ascii=False, indent=1))

    cycle = R.cycle_stage(rows["val"], rows["test"], rows["train"], logger)
    old_pred = cycle["test"]["_preds"]
    out["old_path_gohc"] = {
        "metrics": R.eval_preds(old_pred, split_pairs["test"]),
        "shift": R.shift_metrics(base_pred, old_pred, split_pairs["test"]),
    }

    profiles = cycle["_profiles_test"]
    v2_pred = {}
    for key, row in rows["test"].items():
        v2_pred[key] = V2.combine(row, profiles.get(key) or {}, (3, 4), 0.3)
    out["gohc_v2_both_alpha030"] = {
        "metrics": R.eval_preds(v2_pred, split_pairs["test"]),
        "shift": R.shift_metrics(base_pred, v2_pred, split_pairs["test"]),
    }

    out_path = R.OUT / "official_merged_gohc_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("saved", out_path)


if __name__ == "__main__":
    main()
