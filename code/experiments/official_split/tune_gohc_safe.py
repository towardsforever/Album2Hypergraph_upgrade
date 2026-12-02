#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Safe GoHC path tuning on the official split.

Goal: find configs that improve val over the GoH base without a large break
increase, then report the corresponding test behaviour (test is not used for
selection). This diagnoses why the old frozen config degrades on some bases.
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
import run_official_goh_gohc as R  # noqa: E402
import experiment_candidate_hypergraph_reliability as ch  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402


def metrics(rows, preds, split_pairs):
    return {
        "metric": R.eval_preds(preds, split_pairs),
        "shift": R.shift_metrics({k: r.get("hyper_pred") for k, r in rows.items()},
                                 preds, split_pairs),
    }


def main():
    records, graphs, data, pair_records, split_pairs, album_sets = R.build_arrays()
    rho = {node.node_id: 1.0 for node in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=3) for s in ("train", "val", "test")}
    rules, prior = chc.mine_composition_rules(rows["train"], paths["train"])
    print("rules", len(rules))

    profiles = {}
    for profile_cfg in (
        {"min_support": 3, "min_album_support": 2, "min_confidence": 0.60,
         "top_labels": 2, "max_branches": 4},
        {"min_support": 5, "min_album_support": 2, "min_confidence": 0.60,
         "top_labels": 2, "max_branches": 4},
    ):
        key = json.dumps(profile_cfg, sort_keys=True)
        profiles[key] = {
            "cfg": profile_cfg,
            "val": chc.build_cycle_profile(rows["val"], paths["val"], rules, prior, **profile_cfg),
            "test": chc.build_cycle_profile(rows["test"], paths["test"], rules, prior, **profile_cfg),
        }

    base = {s: {k: r.get("hyper_pred") for k, r in rows[s].items()} for s in ("val", "test")}
    base_m = {s: metrics(rows[s], base[s], split_pairs[s]) for s in ("val", "test")}
    print("base", json.dumps(base_m, ensure_ascii=False)[:800])

    results = []
    for key, prof in profiles.items():
        for alpha, repl, conf, mind, margin in product(
                (0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
                (0.50, 0.75, 0.90),
                (0.05, 0.10),
                (2, 3),
                (0.02, 0.05, 0.10)):
            cfg = {"alpha": alpha, "replacement_alpha": repl,
                   "confirmation_alpha": conf, "min_independent": mind,
                   "structural_margin": margin}
            entry = {"profile": prof["cfg"], **cfg}
            for split in ("val", "test"):
                corrected = chc.rerank(rows[split], prof[split], **cfg)
                preds = {k: v.get("cycle_pred") for k, v in corrected.items()}
                entry[split] = metrics(rows[split], preds, split_pairs[split])
            results.append(entry)

    # Safe selection on val: accuracy >= base, precision >= 0.70, break <= 2x base.
    val_base = base_m["val"]["metric"]["accuracy"]
    safe = [e for e in results
            if e["val"]["metric"]["accuracy"] >= val_base
            and e["val"]["shift"]["attempt_precision"] >= 0.70
            and e["val"]["shift"]["break_edges"] <= max(3, 2 * base_m["val"]["shift"]["break_edges"])]
    safe.sort(key=lambda e: (e["val"]["metric"]["accuracy"],
                             e["val"]["shift"]["attempt_precision"],
                             -e["val"]["shift"]["break_edges"]), reverse=True)
    results.sort(key=lambda e: (e["val"]["metric"]["accuracy"],
                                e["val"]["shift"]["attempt_precision"]), reverse=True)

    out = {
        "base": base_m,
        "n_configs": len(results),
        "n_safe": len(safe),
        "top_safe": safe[:10],
        "top_val": results[:10],
    }
    path = R.OUT / "official_gohc_safe_tuning.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "n_configs": len(results), "n_safe": len(safe),
        "top_safe": [{k: e[k] for k in ("profile", "alpha", "replacement_alpha",
                                        "confirmation_alpha", "min_independent",
                                        "structural_margin", "val", "test")}
                     for e in safe[:5]],
        "top_val": [{k: e[k] for k in ("alpha", "replacement_alpha", "val", "test")}
                    for e in results[:5]],
    }, ensure_ascii=False, indent=1)[:8000])
    print("saved", path)


if __name__ == "__main__":
    main()
