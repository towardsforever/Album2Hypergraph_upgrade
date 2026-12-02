#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Learn GoHC v3 weights on official-train album-level CV, then evaluate val/test.

Protocol:
- 5-fold CV by album (photoset) on official train.
- Factor table for each fold is mined only from the other folds.
- Grid global weight mu and temperature T; select by mean held-out accuracy.
- Final table/weights frozen from full official train; evaluate official val/test.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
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


def build_table(rows, paths, keys, min_support=5):
    counts = Counter()
    total = Counter()
    target = Counter()
    for key in keys:
        row = rows.get(key)
        if row is None:
            continue
        c = gt_label(row)
        if c is None:
            continue
        target[c] += 1
        for p in paths.get(key, []):
            if int(p.get("order", 0)) != 3:
                continue
            s1, s2 = p.get("support_keys") or []
            r1, r2 = rows.get(tuple(s1)), rows.get(tuple(s2))
            if not r1 or not r2:
                continue
            a, b = gt_label(r1), gt_label(r2)
            if a is None or b is None:
                continue
            counts[(a, b, c)] += 1
            total[(a, b)] += 1
    n = sum(target.values()) or 1
    prior = {c: target.get(c, 0) / n for c in range(16)}
    posterior, support, purity = {}, {}, {}
    for body, cnt in total.items():
        if cnt < min_support:
            continue
        posterior[body] = {c: (counts.get((body[0], body[1], c), 0.0) + 2.0 * prior[c])
                           / (cnt + 2.0) for c in range(16)}
        support[body] = cnt
        purity[body] = max(posterior[body].values())
    return v3.FactorTable(posterior=posterior, prior=prior, support=support,
                          purity=purity, min_support=min_support, min_purity=0.0), len(total)


def closures(rows, paths, key):
    out = []
    for p in paths.get(key, []):
        if int(p.get("order", 0)) != 3:
            continue
        s1, s2 = p.get("support_keys") or []
        k1, k2 = tuple(s1), tuple(s2)
        if k1 in rows and k2 in rows:
            q1, q2 = qdist(rows[k1]), qdist(rows[k2])
            if q1 and q2:
                out.append([q1, q2])
    return out


def evaluate(rows, paths, keys, table, mu, temp, risk_alpha=None):
    correct = total = changed = fix = brk = 0
    for key in keys:
        row = rows.get(key)
        if row is None:
            continue
        gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
        if not gts:
            continue
        base = qdist(row)
        if not base:
            continue
        cls = closures(rows, paths, key)
        if cls:
            out = v3.infer_edge(base, cls, table, v3.ConstraintWeights(global_weight=mu),
                                risk_alpha=risk_alpha, temperature=temp)
            pred = out["pred"]
        else:
            pred = max(base, key=lambda l: (base[l], -l))
        base_pred = max(base, key=lambda l: (base[l], -l))
        for gt in gts:
            total += 1
            correct += int(pred == gt)
            if pred != base_pred:
                fix += int(base_pred != gt and pred == gt)
                brk += int(base_pred == gt and pred != gt)
        if pred != base_pred:
            changed += 1
    n = fix + brk
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total,
            "changed": changed, "fix": fix, "break": brk,
            "precision": fix / n if n else 0.0}


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    rho = {n.node_id: 1.0 for n in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=3)
             for s in ("train", "val", "test")}
    train_keys = list(rows["train"])
    albums_train = sorted({k[0] for k in train_keys})
    rng = random.Random(42)
    rng.shuffle(albums_train)
    folds = [set(albums_train[i::5]) for i in range(5)]
    print("train rows", len(train_keys), "albums", len(albums_train),
          "fold sizes", [sum(1 for k in train_keys if k[0] in f) for f in folds])

    grid = []
    for mu, temp in product((0.05, 0.1, 0.2, 0.3, 0.5), (0.75, 1.0, 1.5, 2.0)):
        vals = []
        for fi, held_albums in enumerate(folds):
            held = [k for k in train_keys if k[0] in held_albums]
            train = [k for k in train_keys if k[0] not in held_albums]
            table, _ = build_table(rows["train"], paths["train"], train)
            vals.append(evaluate(rows["train"], paths["train"], held, table, mu, temp))
        entry = {"mu": mu, "temp": temp,
                 "mean_acc": sum(v["accuracy"] for v in vals) / len(vals),
                 "mean_fix": sum(v["fix"] for v in vals) / len(vals),
                 "mean_break": sum(v["break"] for v in vals) / len(vals),
                 "folds": vals}
        grid.append(entry)
        print(f"mu={mu:.2f} T={temp:.2f} cv_acc={entry['mean_acc']:.2f} "
              f"fix={entry['mean_fix']:.1f} break={entry['mean_break']:.1f}")
    grid.sort(key=lambda e: (e["mean_acc"], -e["mean_break"]), reverse=True)
    best = grid[0]
    print("selected", best["mu"], best["temp"], best["mean_acc"])

    table_full, n_bodies = build_table(rows["train"], paths["train"], train_keys)
    out = {"selected": {"mu": best["mu"], "temp": best["temp"],
                        "cv_acc": best["mean_acc"], "n_bodies": n_bodies},
           "cv_top": grid[:10], "splits": {}}
    for split in ("val", "test"):
        base = {}
        for key, row in rows[split].items():
            q = qdist(row)
            if q:
                base[key] = max(q, key=lambda l: (q[l], -l))
        base_correct = base_total = 0
        for key, p in base.items():
            for gt in (rows[split][key].get("gt") or []):
                base_total += 1
                base_correct += int(p == gt)
        base_metric = {"accuracy": 100.0 * base_correct / max(1, base_total),
                       "correct": base_correct, "total": base_total}
        out["splits"][split] = {
            "base": base_metric,
            "v3": evaluate(rows[split], paths[split], list(rows[split]),
                           table_full, best["mu"], best["temp"]),
        }
        print(split, out["splits"][split])

    p = R.OUT / "official_gohc_v3_cv_results.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
