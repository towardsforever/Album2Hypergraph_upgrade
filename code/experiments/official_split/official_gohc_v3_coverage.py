#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Coverage-oriented v3 sweep on the official split.

Compare order-3 only vs order-3+4 factors, and sweep mu/T to see the
coverage-precision trade-off. This is an analysis script: selection still has
to be done on official-train album CV.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
from models import gohc_v3 as v3  # noqa: E402


def gt_label(row):
    gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
    return Counter(gts).most_common(1)[0][0] if gts else None


def qdist(row):
    labels = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    vals = {l: max(0.0, float((row.get("hyper_scores") or {}).get(l, 0.0))) for l in labels}
    z = sum(vals.values())
    return {l: v / z for l, v in vals.items()} if z else {}


def build_table(rows, paths, keys, orders=(3, 4), min_support=5):
    counts = Counter()
    total = Counter()
    target = Counter()
    for key in keys:
        row = rows.get(key)
        c = gt_label(row) if row else None
        if c is None:
            continue
        target[c] += 1
        for p in paths.get(key, []):
            if int(p.get("order", 0)) not in orders:
                continue
            support = [tuple(s) for s in (p.get("support_keys") or [])]
            if not support or any(s not in rows for s in support):
                continue
            body = tuple(gt_label(rows[s]) for s in support)
            if None in body:
                continue
            counts[body + (c,)] += 1
            total[body] += 1
    n = sum(target.values()) or 1
    prior = {c: target.get(c, 0) / n for c in range(16)}
    posterior, support, purity = {}, {}, {}
    for body, cnt in total.items():
        if cnt < min_support:
            continue
        posterior[body] = {c: (counts.get(body + (c,), 0.0) + 2.0 * prior[c])
                           / (cnt + 2.0) for c in range(16)}
        support[body] = cnt
        purity[body] = max(posterior[body].values())
    return v3.FactorTable(posterior=posterior, prior=prior, support=support,
                          purity=purity, min_support=min_support), len(total)


def closures(rows, paths, key, orders, limit=4):
    out = []
    for p in paths.get(key, []):
        if int(p.get("order", 0)) not in orders:
            continue
        support = [tuple(s) for s in (p.get("support_keys") or [])]
        if any(s not in rows for s in support):
            continue
        dists = [qdist(rows[s]) for s in support]
        if all(dists):
            out.append(dists)
        if len(out) >= limit:
            break
    return out


def evaluate(rows, paths, keys, table, mu, temp, orders, limit=4):
    correct = total = changed = fix = brk = factor_rows = 0
    for key in keys:
        row = rows.get(key)
        gts = [int(x) for x in (row.get("gt") or [])] if row else []
        base = qdist(row) if row else {}
        if not gts or not base:
            continue
        cls = closures(rows, paths, key, orders, limit)
        if cls:
            factor_rows += 1
            out = v3.infer_edge(base, cls, table,
                                v3.ConstraintWeights(global_weight=mu),
                                temperature=temp)
            pred = out["pred"]
        else:
            pred = max(base, key=lambda l: (base[l], -l))
        base_pred = max(base, key=lambda l: (base[l], -l))
        if pred != base_pred:
            changed += 1
        for gt in gts:
            total += 1
            correct += int(pred == gt)
            if pred != base_pred:
                fix += int(base_pred != gt and pred == gt)
                brk += int(base_pred == gt and pred != gt)
    n = fix + brk
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total, "factor_rows": factor_rows,
            "changed_pairs": changed,
            "coverage_changed": 100.0 * changed / max(1, len(keys)),
            "fix": fix, "break": brk,
            "precision": fix / n if n else 0.0}


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    rho = {n.node_id: 1.0 for n in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=4)
             for s in ("train", "val", "test")}
    out = {"order3": [], "order34": []}
    for name, orders in (("order3", (3,)), ("order34", (3, 4))):
        table, n_bodies = build_table(rows["train"], paths["train"], list(rows["train"]), orders)
        print(name, "bodies", len(table.posterior), "raw bodies", n_bodies)
        for mu, temp in product((0.05, 0.1, 0.2, 0.3, 0.5, 0.75), (0.75, 1.0, 1.5, 2.0)):
            entry = {"mu": mu, "temp": temp, "n_bodies": len(table.posterior)}
            for split in ("val", "test"):
                entry[split] = evaluate(rows[split], paths[split], list(rows[split]),
                                        table, mu, temp, orders)
            out[name].append(entry)
            print(f"{name} mu={mu:.2f} T={temp:.2f} "
                  f"test_acc={entry['test']['accuracy']:.2f} "
                  f"cov={entry['test']['coverage_changed']:.2f}% "
                  f"fix/brk={entry['test']['fix']}/{entry['test']['break']} "
                  f"prec={entry['test']['precision']:.2f}")
    p = R.OUT / "official_gohc_v3_coverage_sweep.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
