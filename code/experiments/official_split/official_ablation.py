#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Official-test ablation: pure MLLM, GoH, GoH+GoHC, MLLM+GoHC."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
import official_gohc_v3_coverage as C  # noqa: E402
import official_gohc_v3_icm as I  # noqa: E402


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    rho = {n.node_id: 1.0 for n in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=4)
             for s in ("train", "val", "test")}
    table, _ = C.build_table(rows["train"], paths["train"], list(rows["train"]),
                             orders=(3, 4), min_support=5)

    out = {}
    # 1) pure MLLM top-1
    mllm = R.eval_mllm_top1(split_pairs["test"])
    out["pure_mllm"] = mllm

    # 2) GoH rank-only
    goh_pred = {k: r.get("hyper_pred") for k, r in rows["test"].items()}
    out["goh"] = I.eval_preds(rows["test"], goh_pred)

    # 3) GoH + GoHC
    gohc_pred, nf, ch = I.icm(rows["test"], paths["test"], table,
                              mu=0.05, temp=2.0, orders=(3, 4), limit=4)
    out["goh_gohc"] = I.eval_preds(rows["test"], gohc_pred)
    out["goh_gohc"].update({"factors": nf, "iter_changes": ch})

    # 4) MLLM top-3 pooling + GoHC (no GoH aggregation)
    pooled_rows = {}
    for key, row in rows["test"].items():
        r = dict(row)
        r["hyper_scores"] = dict(row.get("base_scores") or {})
        pooled_rows[key] = r
    pooled_pred = {k: max(C.qdist(r), key=lambda l: (C.qdist(r)[l], -l))
                   for k, r in pooled_rows.items() if C.qdist(r)}
    out["mllm_pooling"] = I.eval_preds(pooled_rows, pooled_pred)
    pooled_gohc, nf2, ch2 = I.icm(pooled_rows, paths["test"], table,
                                  mu=0.05, temp=2.0, orders=(3, 4), limit=4)
    out["mllm_gohc"] = I.eval_preds(pooled_rows, pooled_gohc)
    out["mllm_gohc"].update({"factors": nf2, "iter_changes": ch2})

    p = R.OUT / "official_ablation.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
