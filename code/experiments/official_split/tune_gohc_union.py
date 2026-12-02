#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnose related-branch / union degradation on official split.

Path-only is the stable component. This sweep asks whether any
related+union strategy beats path-only on val without degrading test.
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from models import gohc as gohc_mod  # noqa: E402


def eval_bundle(rows, preds, sp):
    return {"metric": R.eval_preds(preds, sp),
            "shift": R.shift_metrics({k: r.get("hyper_pred") for k, r in rows.items()}, preds, sp)}


def main():
    records, graphs, data, pair_records, split_pairs, album_sets = R.build_arrays()
    rho = {node.node_id: 1.0 for node in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    cycle = R.cycle_stage(rows["val"], rows["test"], rows["train"], lambda m: print(m, flush=True))
    cycle_pred = {"val": cycle["val"]["_preds"], "test": cycle["test"]["_preds"]}
    base = {s: {k: r.get("hyper_pred") for k, r in rows[s].items()} for s in ("val", "test")}

    related = {s: gohc_mod.related_evidence(rows[s], retrieval_limit=4) for s in ("val", "test")}
    results = []
    for gamma, margin in product((0.0, 0.02, 0.05, 0.10, 0.20), (0.10, 0.20, 0.30)):
        rel_pred = {s: R.related_apply(rows[s], related[s], gamma, margin) for s in ("val", "test")}
        for strategy in R.STRATEGIES:
            entry = {"gamma": gamma, "margin": margin, "strategy": strategy}
            for s in ("val", "test"):
                preds = {k: R.choose(base[s].get(k), cycle_pred[s].get(k),
                                     rel_pred[s].get(k), strategy) for k in rows[s]}
                entry[s] = eval_bundle(rows[s], preds, split_pairs[s])
            results.append(entry)

    base_m = {s: eval_bundle(rows[s], base[s], split_pairs[s]) for s in ("val", "test")}
    path_m = {s: eval_bundle(rows[s], cycle_pred[s], split_pairs[s]) for s in ("val", "test")}
    # Safe selection: val at least base, precision >= path-only, break <= path-only.
    p = path_m["val"]
    safe = [e for e in results
            if e["val"]["metric"]["accuracy"] >= base_m["val"]["metric"]["accuracy"]
            and e["val"]["shift"]["attempt_precision"] >= p["shift"]["attempt_precision"]
            and e["val"]["shift"]["break_edges"] <= p["shift"]["break_edges"]]
    safe.sort(key=lambda e: (e["val"]["metric"]["accuracy"],
                             e["val"]["shift"]["attempt_precision"],
                             -e["val"]["shift"]["break_edges"]), reverse=True)
    results.sort(key=lambda e: (e["val"]["metric"]["accuracy"], e["val"]["shift"]["attempt_precision"]),
                 reverse=True)

    out = {"base": base_m, "path_only": path_m, "n": len(results), "n_safe": len(safe),
           "top_safe": safe[:12], "top_val": results[:12]}
    path = R.OUT / "official_gohc_union_tuning.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "base": base_m["test"],
        "path_only": path_m,
        "n_safe": len(safe),
        "top_safe": [{k: e[k] for k in ("gamma", "margin", "strategy", "val", "test")}
                     for e in safe[:8]],
        "top_val": [{k: e[k] for k in ("gamma", "margin", "strategy", "val", "test")}
                    for e in results[:8]],
    }, ensure_ascii=False, indent=1)[:8000])
    print("saved", path)


if __name__ == "__main__":
    main()
