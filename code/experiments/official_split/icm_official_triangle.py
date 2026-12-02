#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Official-split triangle factor ICM (target-only).

- Variables: test/val target edges.
- Unary: log GoH q_e over top-3.
- Factors: order-3 paths with R(c|a,b) mined from official train GT.
- Support edges are NOT updated; their top-3 GoH distributions are used to
  marginalize the factor (3x3 combinations).
- Only target labels are updated, by coordinate ascent.

Output: analysis/official_split/official_icm_triangle_results.json
"""
from __future__ import annotations

import json
import math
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


def gt_label(row):
    gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
    return Counter(gts).most_common(1)[0][0] if gts else None


def qdist(row):
    labels = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    vals = {l: max(0.0, float((row.get("hyper_scores") or {}).get(l, 0.0))) for l in labels}
    z = sum(vals.values())
    return {l: v / z for l, v in vals.items()} if z else {}


def topk(dist, k=3):
    return sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def build_train_table(rows, paths, min_support=5):
    counts = Counter()
    total = Counter()
    target = Counter()
    for key, row in rows.items():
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
    prior_total = sum(target.values()) or 1
    prior = {c: target.get(c, 0) / prior_total for c in range(16)}
    table = {}
    purity = {}
    for (a, b), n in total.items():
        if n < min_support:
            continue
        row = {c: (counts.get((a, b, c), 0.0) + 2.0 * prior[c]) / (n + 2.0)
               for c in range(16)}
        table[(a, b)] = row
        purity[(a, b)] = max(row.values())
    return table, purity, prior, len(total)


def build_factors(rows, paths):
    by_target = defaultdict(list)
    for key, row in rows.items():
        for p in paths.get(key, []):
            if int(p.get("order", 0)) != 3:
                continue
            s1, s2 = p.get("support_keys") or []
            k1, k2 = tuple(s1), tuple(s2)
            if k1 in rows and k2 in rows:
                by_target[key].append((k1, k2))
    return by_target


def expected_logR(c, q1, q2, table, min_purity):
    total = 0.0
    seen = 0
    for a, pa in topk(q1, 3):
        for b, pb in topk(q2, 3):
            row = table.get((a, b))
            if row is None:
                continue
            total += pa * pb * math.log(max(row.get(c, 1e-6), 1e-6))
            seen += 1
    return total if seen else None


def icm(rows, paths, table, purity, *, factor_scale=0.25,
        min_purity=0.8, max_iter=5):
    factors = build_factors(rows, paths)
    unary = {}
    qs = {}
    for key, row in rows.items():
        q = qdist(row)
        qs[key] = q
        unary[key] = {c: math.log(max(p, 1e-9)) for c, p in q.items()}
    y = {key: int(row.get("hyper_pred")) if row.get("hyper_pred") is not None else None
         for key, row in rows.items()}
    for it in range(max_iter):
        changed = 0
        for key, row in rows.items():
            if key not in factors or y.get(key) is None:
                continue
            cands = sorted({int(x) for x in (row.get("candidate_labels") or [])})
            if not cands:
                continue
            def score(c):
                s = unary[key].get(c, -1e9)
                for k1, k2 in factors[key]:
                    q1, q2 = qs.get(k1), qs.get(k2)
                    if not q1 or not q2:
                        continue
                    # one factor; weight uses its support/purity once
                    vals = []
                    for a, pa in topk(q1, 3):
                        for b, pb in topk(q2, 3):
                            r = table.get((a, b))
                            pur = purity.get((a, b), 0.0)
                            if r is None or pur < min_purity:
                                continue
                            vals.append((pa * pb * pur,
                                         math.log(max(r.get(c, 1e-6), 1e-6))))
                    if not vals:
                        continue
                    mass = sum(p for p, _ in vals) or 1.0
                    exp = sum(p * v for p, v in vals) / mass
                    s += factor_scale * exp
                return s
            base_s = score(y[key])
            best, best_s = y[key], base_s
            for c in cands:
                sc = score(c)
                if sc > best_s + 1e-9:
                    best, best_s = c, sc
            if best != y[key]:
                y[key] = best
                changed += 1
        if not changed:
            break
    return y, factors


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
        old, new = row.get("hyper_pred"), preds.get(key)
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
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    rho = {node.node_id: 1.0 for node in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=3)
             for s in ("train", "val", "test")}
    print("rows", {s: len(rows[s]) for s in rows})
    table, purity, prior, n_bodies = build_train_table(rows["train"], paths["train"], min_support=5)
    print("bodies", n_bodies, "table", len(table))
    base = {s: {k: (int(r.get("hyper_pred")) if r.get("hyper_pred") is not None else None)
                for k, r in rows[s].items()} for s in ("val", "test")}
    print("base", {s: evaluate(rows[s], base[s]) for s in ("val", "test")})

    out = {"base": {s: evaluate(rows[s], base[s]) for s in ("val", "test")},
           "grid": []}
    for scale, minp in product((0.05, 0.1, 0.2, 0.3), (0.7, 0.8, 0.9)):
        entry = {"factor_scale": scale, "min_purity": minp}
        for s in ("val", "test"):
            preds, factors = icm(rows[s], paths[s], table, purity,
                                 factor_scale=scale, min_purity=minp)
            entry[s] = {"metrics": evaluate(rows[s], preds),
                        "shift": shift(rows[s], preds),
                        "n_factor_targets": sum(1 for k in factors if factors[k])}
        out["grid"].append(entry)
    out["grid"].sort(key=lambda e: e["val"]["metrics"]["accuracy"], reverse=True)
    out["best"] = out["grid"][0]
    p = R.OUT / "official_icm_triangle_results.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"base": out["base"], "best": {
        k: out["best"][k] for k in ("factor_scale", "min_purity", "val", "test")}},
        ensure_ascii=False, indent=1)[:6000])
    print("saved", p)


if __name__ == "__main__":
    main()
