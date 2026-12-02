#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GoHC v2 on the official PIPA split.

Reuses the official candidate/identity/path pipeline from
run_official_goh_gohc.py, then replaces the hand-tuned path gate with
variable-order closure experts:

  p(c) proportional to q(c) * prod_k p_k(c)^(alpha / (1 + H(p_k)))

where k is the closure order (3 = triangle, 4 = 3-hop path / quad).
No test tuning: alpha and order set are selected on official val only.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import run_official_goh_gohc as R  # noqa: E402
import common  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402


def softmax(scores, labels):
    vals = {int(l): float((scores or {}).get(l, 0.0)) for l in labels}
    if not vals:
        return {}
    peak = max(vals.values())
    exps = {k: math.exp(min(30.0, v - peak)) for k, v in vals.items()}
    z = sum(exps.values()) or 1.0
    return {k: v / z for k, v in exps.items()}


def entropy(dist):
    return -sum(p * math.log(max(p, 1e-12)) for p in (dist or {}).values() if p > 0)


def kl(p, q):
    return sum(pk * math.log(max(pk, 1e-12) / max((q or {}).get(k, 1e-12), 1e-12))
               for k, pk in (p or {}).items() if pk > 0)


def order_experts(profile, labels):
    groups = defaultdict(list)
    for b in (profile or {}).get("branches") or []:
        groups[int(b.get("order", 0))].append(b)
    experts = {}
    for order, branches in groups.items():
        acc = {l: 0.0 for l in labels}
        wsum = 0.0
        for b in branches:
            w = max(float(b.get("strength", 0.0)), 1e-3)
            for l in labels:
                acc[l] += w * float((b.get("scores") or {}).get(l, 0.0))
            wsum += w
        if wsum:
            experts[order] = softmax({l: acc[l] / wsum for l in labels}, labels)
    return experts


def combine(row, profile, orders, alpha):
    labels = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    q = {int(k): float(v) for k, v in (row.get("hyper_scores") or {}).items()
         if int(k) in labels}
    total = sum(q.values()) or 1.0
    q = {k: v / total for k, v in q.items()}
    if not q:
        return row.get("hyper_pred")
    experts = order_experts(profile, labels)
    logits = {l: math.log(max(q.get(l, 0.0), 1e-9)) for l in labels}
    for order in orders:
        p = experts.get(order)
        if not p:
            continue
        h = entropy(p)
        logits = {l: logits[l] + (alpha / (1.0 + h)) * math.log(max(p.get(l, 0.0), 1e-9))
                  for l in labels}
    post = softmax(logits, labels)
    return max(post, key=lambda l: (post[l], -l))


def metric_bundle(preds, split_pairs):
    base = {k: v.get("hyper_pred") for k, v in R._rows_for_eval.items()}
    return preds


def main():
    logger = lambda m: print(m, flush=True)
    records, graphs, data, pair_records, split_pairs, album_sets = R.build_arrays()
    logger(f"records: train {len(records['train'])}, val {len(records['val'])}, test {len(records['test'])}")

    rho_uniform = {node.node_id: 1.0 for node in data["nodes"]}
    rows = {}
    for split in ("train", "val", "test"):
        rows[split] = selective._pair_trace(data, rho_uniform, pair_records, split_pairs[split])

    logger("running official cycle_stage for frozen path profile ...")
    cycle = R.cycle_stage(rows["val"], rows["test"], rows["train"], logger)
    profiles = {"val": cycle["_profiles_val"], "test": cycle["_profiles_test"]}
    old_preds = {"val": cycle["val"]["_preds"], "test": cycle["test"]["_preds"]}

    R._rows_for_eval = rows  # helper for shift if needed
    results = {"base": {}, "old_path_gohc": {}, "v2": {}, "grid": []}
    for split in ("val", "test"):
        base_pred = {k: v.get("hyper_pred") for k, v in rows[split].items()}
        base_metric = R.eval_preds(base_pred, split_pairs[split])
        results["base"][split] = {
            "metrics": base_metric,
            "coverage": R.full_denominator_metrics(split, base_metric),
        }
        old_metric = R.eval_preds(old_preds[split], split_pairs[split])
        results["old_path_gohc"][split] = {
            "metrics": old_metric,
            "coverage": R.full_denominator_metrics(split, old_metric),
            "shift": R.shift_metrics(base_pred, old_preds[split], split_pairs[split]),
        }

    order_sets = {
        "only3": (3,),
        "only4": (4,),
        "both": (3, 4),
    }
    grid = []
    for name, orders in order_sets.items():
        for alpha in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0):
            entry = {"order_set": name, "orders": list(orders), "alpha": alpha,
                     "val": {}, "test": {}}
            for split in ("val", "test"):
                preds = {}
                for key, row in rows[split].items():
                    preds[key] = combine(row, profiles[split].get(key) or {}, orders, alpha)
                metric = R.eval_preds(preds, split_pairs[split])
                entry[split] = {
                    "metrics": metric,
                    "coverage": R.full_denominator_metrics(split, metric),
                    "shift": R.shift_metrics(
                        {k: v.get("hyper_pred") for k, v in rows[split].items()},
                        preds, split_pairs[split]),
                }
            grid.append(entry)
    results["grid"] = grid

    # select on val: primary accuracy, tie-break by precision then smaller alpha
    best = max(grid, key=lambda e: (
        e["val"]["metrics"]["accuracy"],
        e["val"]["shift"]["attempt_precision"],
        -e["alpha"],
    ))
    results["selected"] = best
    results["v2"] = {"val": best["val"], "test": best["test"]}

    # order coverage on test
    cov = defaultdict(int)
    for key, profile in profiles["test"].items():
        labels = sorted({int(x) for x in (rows["test"][key].get("candidate_labels") or [])})
        for order in order_experts(profile, labels):
            cov[order] += 1
    results["order_coverage_test"] = dict(cov)

    out = R.OUT / "official_gohc_v2_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "base": results["base"],
        "old_path_gohc": results["old_path_gohc"],
        "selected": {k: best[k] for k in ("order_set", "alpha", "val", "test")},
        "order_coverage_test": results["order_coverage_test"],
    }, ensure_ascii=False, indent=1)[:8000])
    print("saved", out)


if __name__ == "__main__":
    main()
