#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Minimal local ICM on triangle factors for the custom album split.

Variables: one relation label per test edge.
Unary: GoH hyper_scores.
Factors: order-3 paths (triangle) with R(c|a,b) mined from train GT.
Inference: coordinate ascent (ICM) over candidate labels; accept only if the
factor-graph objective increases.

Output: analysis/cross_photo/icm_triangle_results.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT.parents[1]
WORKSPACE = ROOT.parents[2]
EXP = ROOT / "experiments"
sys.path[:0] = [str(ROOT), str(EXP), str(ROOT / "experiments" / "cross_photo")]

import bayes_proto as bp  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402


def normalize(scores, labels):
    vals = {int(l): max(0.0, float((scores or {}).get(l, 0.0))) for l in labels}
    z = sum(vals.values())
    return {l: v / z for l, v in vals.items()} if z else {l: 0.0 for l in labels}


def safe_pred(row):
    value = row.get("hyper_pred")
    return int(value) if value is not None else None


def gt_label(row):
    gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
    return gts[0] if gts and len(set(gts)) == 1 else None


def load_data():
    data = bp.E.rpc._setup()
    splits = json.loads((bp.E.settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        _, cache = bp.E._load_cache(splits[split])
        for key, row in data[split].items():
            raw = cache.get(key) or {}
            view = raw.get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []
    return data


def build_counts(data, paths):
    counts = Counter()
    total = Counter()
    targets = Counter()
    for key, row in data["train"].items():
        c = gt_label(row)
        if c is None:
            continue
        targets[c] += 1
        for path in paths["train"].get(key, []):
            if int(path.get("order", 0)) != 3:
                continue
            s1, s2 = path.get("support_keys") or []
            r1, r2 = data["train"].get(tuple(s1)), data["train"].get(tuple(s2))
            if not r1 or not r2:
                continue
            a, b = gt_label(r1), gt_label(r2)
            if a is None or b is None:
                continue
            counts[(a, b, c)] += 1
            total[(a, b)] += 1
    prior_total = sum(targets.values()) or 1
    prior = {c: targets.get(c, 0.0) / prior_total for c in range(16)}
    return counts, total, prior


def rtable(counts, total, prior, lam, min_support):
    table = {}
    for (a, b), n in total.items():
        if n < min_support:
            continue
        row = {}
        for c in range(16):
            row[c] = (counts.get((a, b, c), 0.0) + lam * prior[c]) / (n + lam)
        table[(a, b)] = row
    return table


def build_factors(data, paths, split, table):
    factors = []
    for key, row in data[split].items():
        cands = sorted({int(x) for x in (row.get("candidate_labels") or [])})
        if not cands:
            continue
        for path in paths[split].get(key, []):
            if int(path.get("order", 0)) != 3:
                continue
            s1, s2 = path.get("support_keys") or []
            k1, k2 = tuple(s1), tuple(s2)
            if k1 not in data[split] or k2 not in data[split]:
                continue
            factors.append({"target": key, "vars": (k1, k2),
                            "weight": None, "table_key": None})
    # resolve table key by current support labels at inference time; skip here
    return factors


def objective(edge, cand, y, factors_by_edge, factors, table, unary, w_scale):
    score = unary[edge].get(cand, 0.0)
    for fi in factors_by_edge.get(edge, []):
        f = factors[fi]
        a = y[f["vars"][0]]
        b = y[f["vars"][1]]
        row = table.get((a, b))
        if row is None:
            continue
        w = min(1.0, max(0.0, w_scale * math.log1p(len(row)) / 4.0))
        score += w * math.log(max(row.get(cand, 1e-6), 1e-6))
    return score


def icm(data, paths, split, table, unary, w_scale=0.5, max_iter=8):
    y = {k: safe_pred(r) for k, r in data[split].items()}
    factors = []
    index = defaultdict(list)
    for key, r in data[split].items():
        for path in paths[split].get(key, []):
            if int(path.get("order", 0)) != 3:
                continue
            s1, s2 = path.get("support_keys") or []
            k1, k2 = tuple(s1), tuple(s2)
            if k1 not in y or k2 not in y:
                continue
            i = len(factors)
            factors.append({"target": key, "vars": (k1, k2)})
            for e in (key, k1, k2):
                index[e].append(i)
    changes = 0
    for it in range(max_iter):
        changed = 0
        for key, row in data[split].items():
            if key not in index or y.get(key) is None or key not in unary:
                continue
            cands = sorted({int(x) for x in (row.get("candidate_labels") or [])})
            if not cands:
                continue
            base_score = objective(key, y[key], y, index, factors, table, unary, w_scale)
            best, best_score = y[key], base_score
            for c in cands:
                sc = objective(key, c, y, index, factors, table, unary, w_scale)
                if sc > best_score + 1e-9:
                    best, best_score = c, sc
            if best != y[key]:
                y[key] = best
                changed += 1
        changes += changed
        if not changed:
            break
    return y, changes, len(factors)


def evaluate(rows, preds):
    correct = total = 0
    for key, row in rows.items():
        for gt in row.get("gt") or []:
            total += 1
            correct += int(preds.get(key) == gt)
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total}


def shift(rows, preds):
    fixed = broken = changed = 0
    for key, row in rows.items():
        old, new = safe_pred(row), preds.get(key)
        if old is None or new is None or old == new:
            continue
        changed += 1
        for gt in row.get("gt") or []:
            fixed += int(old != gt and new == gt)
            broken += int(old == gt and new != gt)
    n = fixed + broken
    return {"fix_edges": fixed, "break_edges": broken, "net_edges": fixed - broken,
            "changed_pairs": changed,
            "attempt_precision": fixed / n if n else 0.0,
            "risk": broken / n if n else 1.0}


def main():
    data = load_data()
    paths = {s: chc.enumerate_cycle_paths(data[s], max_hops=3) for s in ("train", "val", "test")}
    counts, total, prior = build_counts(data, paths)
    print("triangles with GT", len(total), "bodies", len(total))

    base = {s: {k: safe_pred(r) for k, r in data[s].items()} for s in ("val", "test")}
    base_metrics = {s: evaluate(data[s], base[s]) for s in ("val", "test")}
    print("base", base_metrics)

    results = []
    for lam, min_support, w_scale in product((1.0, 2.0, 5.0), (3, 5, 10), (0.25, 0.5, 1.0)):
        table = rtable(counts, total, prior, lam, min_support)
        if not table:
            continue
        out = {"lambda": lam, "min_support": min_support, "w_scale": w_scale}
        for split in ("val", "test"):
            unary = {}
            for k, r in data[split].items():
                cands = sorted({int(x) for x in (r.get("candidate_labels") or [])})
                q = normalize(r.get("hyper_scores"), cands)
                unary[k] = {c: math.log(max(q.get(c, 0.0), 1e-9)) for c in cands}
            preds, changes, nf = icm(data, paths, split, table, unary, w_scale)
            out[split] = {"metrics": evaluate(data[split], preds),
                          "shift": shift(data[split], preds),
                          "iter_changes": changes, "factors": nf}
        results.append(out)

    results.sort(key=lambda e: (e["val"]["metrics"]["accuracy"],
                                e["test"]["metrics"]["accuracy"]), reverse=True)
    best = results[0]
    outp = WORKSPACE / "analysis" / "cross_photo" / "icm_triangle_results.json"
    outp.write_text(json.dumps({"base": base_metrics, "n_bodies": len(total),
                                "best": best, "grid": results},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"base": base_metrics,
                      "best": {k: best[k] for k in ("lambda", "min_support", "w_scale",
                                                    "val", "test")},
                      "top": [{k: e[k] for k in ("lambda", "min_support", "w_scale",
                                                 "val", "test")} for e in results[:5]]},
                     ensure_ascii=False, indent=1)[:6000])
    print("saved", outp)


if __name__ == "__main__":
    main()
