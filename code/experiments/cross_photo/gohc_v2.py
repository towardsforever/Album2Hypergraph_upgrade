#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GoHC v2 prototype: variable-order closure experts + uncertainty weighting.

Old GoHC: hand-tuned gate over path/neighborhood scores.
V2: treat each closure order (3-cycle, 4-cycle) as an expert distribution,
weight it by inverse entropy and information gain (KL to base), and combine
with the GoH base by a product of experts. No hand-tuned replacement gate.

Output: analysis/cross_photo/gohc_v2_results.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT.parents[1]
WORKSPACE = ROOT.parents[2]
EXP = ROOT / "experiments"
sys.path[:0] = [str(ROOT), str(EXP), str(ROOT / "experiments" / "cross_photo")]

import bayes_proto as bp  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402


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
    total = 0.0
    for k, pk in (p or {}).items():
        if pk <= 0:
            continue
        qk = max(q.get(k, 1e-12), 1e-12)
        total += pk * math.log(pk / qk)
    return total


def base_dist(row):
    labels = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    return softmax(row.get("hyper_scores") or {}, labels)


def order_experts(profile, labels):
    """One soft distribution per closure order, weighted by branch strength."""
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


def combine(row, profile, alpha=0.5, min_gain=0.0, entropy_gate=True):
    labels = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    q = base_dist(row)
    if not q:
        return None, {}
    experts = order_experts(profile, labels)
    logits = {l: math.log(max(q.get(l, 0.0), 1e-9)) for l in labels}
    used = {}
    for order, p in sorted(experts.items()):
        h = entropy(p)
        gain = kl(p, q)
        if gain < min_gain:
            continue
        # uncertainty weighting: confident experts speak louder, but cap.
        w = alpha / (1.0 + h)
        if entropy_gate and h > math.log(len(labels)) * 0.9:
            continue
        for l in labels:
            logits[l] += w * math.log(max(p.get(l, 0.0), 1e-9))
        used[order] = {"entropy": h, "kl": gain, "weight": w}
    post = softmax(logits, labels)
    pred = max(post, key=lambda l: (post[l], -l))
    return pred, {"post": post, "used": used, "base": q}


def evaluate(rows, preds):
    out = bp.eval_pred(rows, preds)
    out.update(bp.shift(rows, preds))
    return out


def main():
    data = bp.E.rpc._setup()
    splits = json.loads((bp.E.settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        _, cache = bp.E._load_cache(splits[split])
        for key, row in data[split].items():
            raw = cache.get(key) or {}
            view = raw.get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []

    paths = {s: chc.enumerate_cycle_paths(data[s], max_hops=3) for s in ("train", "val", "test")}
    rules, prior = chc.mine_composition_rules(data["train"], paths["train"])
    cfg = bp.SELECTED["profile_config"]
    profiles = {s: chc.build_cycle_profile(data[s], paths[s], rules, prior, **cfg)
                for s in ("val", "test")}

    out = {"old_gohc": {}, "v2": {}, "grid": []}

    # base + old GoHC reference
    for split in ("val", "test"):
        rows = data[split]
        base_pred = {k: r.get("hyper_pred") for k, r in rows.items()}
        out["old_gohc"].setdefault("base", {})[split] = evaluate(rows, base_pred)
        cycle_rows = chc.rerank(rows, profiles[split], **bp.SELECTED["rerank_config"])
        cycle_pred = {k: v.get("cycle_pred") for k, v in cycle_rows.items()}
        out["old_gohc"].setdefault("cycle", {})[split] = evaluate(rows, cycle_pred)

    # v2 grid on val (alpha, min_gain); test evaluated for reporting only
    for alpha, min_gain in product((0.25, 0.5, 1.0), (0.0, 0.02, 0.05, 0.10)):
        entry = {"alpha": alpha, "min_gain": min_gain, "val": {}, "test": {}}
        for split in ("val", "test"):
            rows = data[split]
            preds = {}
            used_orders = defaultdict(int)
            for key, row in rows.items():
                pred, trace = combine(row, profiles[split].get(key) or {},
                                      alpha=alpha, min_gain=min_gain)
                preds[key] = pred if pred is not None else row.get("hyper_pred")
                for order in (trace.get("used") or {}):
                    used_orders[order] += 1
            entry[split] = evaluate(rows, preds)
            entry[split]["used_orders"] = dict(used_orders)
        out["grid"].append(entry)

    best = max(out["grid"], key=lambda e: (e["val"]["accuracy"], -e["alpha"], -e["min_gain"]))
    out["selected"] = best
    out["v2"]["val"] = best["val"]
    out["v2"]["test"] = best["test"]

    # coverage of closure orders on test
    order_counts = defaultdict(int)
    for key, prof in profiles["test"].items():
        for order in order_experts(prof, sorted({int(x) for x in (data["test"][key].get("candidate_labels") or [])})):
            order_counts[order] += 1
    out["order_coverage"] = dict(order_counts)

    outp = WORKSPACE / "analysis" / "cross_photo" / "gohc_v2_results.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"old": out["old_gohc"], "selected": out["selected"],
                      "order_coverage": out["order_coverage"]}, ensure_ascii=False, indent=1)[:5000])
    print("saved", outp)


if __name__ == "__main__":
    main()
