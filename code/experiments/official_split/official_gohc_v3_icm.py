#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GoHC v3 local ICM on the official split (train-mined factors; test evaluated once).

Same factors as v3:
  phi_C(c) = log R(c | body) - log prior(c)
  score(c) = log q_e(c)/T + sum_C w_C * phi_C(c; current neighbours)
We run coordinate ascent over target edges (support labels are current state),
then compare against the per-edge v3 posterior and base.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
from models import gohc_v3 as v3  # noqa: E402
import official_gohc_v3_coverage as C  # noqa: E402


def build_factors(rows, paths, orders=(3,), limit=4):
    factors = []          # (target_key, support_keys)
    by_edge = defaultdict(list)
    for target, row in rows.items():
        count = 0
        for p in paths.get(target, []):
            if int(p.get("order", 0)) not in orders:
                continue
            support = tuple(tuple(s) for s in (p.get("support_keys") or []))
            if not support or any(s not in rows for s in support):
                continue
            idx = len(factors)
            factors.append((target, support))
            for e in (target,) + support:
                by_edge[e].append(idx)
            count += 1
            if count >= limit:
                break
    return factors, by_edge


def factor_weight(table, body, mu):
    n = float(table.support.get(body, 0))
    purity = float(table.purity.get(body, 0.0))
    return mu * (n / (n + 10.0)) * purity


def phi(table, body, target_label):
    if body not in table.posterior or not table.usable(body):
        return None
    p = table.posterior[body].get(int(target_label), 0.0)
    q = table.prior.get(int(target_label), 0.0)
    return math.log((p + 1e-9) / (q + 1e-9))


def icm(rows, paths, table, mu, temp, orders=(3,), limit=4, max_iter=4):
    factors, by_edge = build_factors(rows, paths, orders, limit)
    base_q, y = {}, {}
    for key, row in rows.items():
        q = C.qdist(row)
        if not q:
            continue
        base_q[key] = q
        y[key] = max(q, key=lambda l: (q[l], -l))
    changes = 0
    for it in range(max_iter):
        changed = 0
        for e, row in rows.items():
            if e not in by_edge or e not in base_q:
                continue
            cands = sorted(base_q[e])
            def score(c):
                s = math.log(max(base_q[e].get(c, 0.0), 1e-9)) / max(1e-3, temp)
                for fi in by_edge[e]:
                    target, support = factors[fi]
                    if target not in y or any(s not in y for s in support):
                        continue
                    if e == target:
                        body = tuple(y[s] for s in support)
                        t = c
                    else:
                        body = tuple(c if s == e else y[s] for s in support)
                        t = y[target]
                    val = phi(table, body, t)
                    if val is None:
                        continue
                    s += factor_weight(table, body, mu) * val
                return s
            best, best_s = y[e], score(y[e])
            for c in cands:
                sc = score(c)
                if sc > best_s + 1e-9:
                    best, best_s = c, sc
            if best != y[e]:
                y[e] = best
                changed += 1
        changes += changed
        if not changed:
            break
    return y, len(factors), changes


def eval_preds(rows, preds):
    correct = total = changed = fix = brk = 0
    for key, row in rows.items():
        gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
        if not gts or key not in preds:
            continue
        base_q = C.qdist(row)
        if not base_q:
            continue
        base_pred = max(base_q, key=lambda l: (base_q[l], -l))
        pred = preds[key]
        if pred != base_pred:
            changed += 1
        for gt in gts:
            total += 1
            correct += int(pred == gt)
            if pred != base_pred:
                fix += int(base_pred != gt and pred == gt)
                brk += int(base_pred == gt and pred != gt)
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total,
            "changed_pairs": changed,
            "coverage_changed": 100.0 * changed / max(1, len(rows)),
            "fix": fix, "break": brk,
            "precision": fix / (fix + brk) if (fix + brk) else 0.0}


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    rho = {n.node_id: 1.0 for n in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=4)
             for s in ("train", "val", "test")}
    table, raw = C.build_table(rows["train"], paths["train"], list(rows["train"]),
                               orders=(3, 4), min_support=5)
    print("bodies", len(table.posterior), "raw", raw)

    out = {"table": {"bodies": len(table.posterior), "raw": raw}, "configs": {}}
    for name, orders, mu, temp in (
            ("order3_mu005_T2", (3,), 0.05, 2.0),
            ("order34_mu005_T2", (3, 4), 0.05, 2.0),
            ("order3_mu01_T2", (3,), 0.10, 2.0),
    ):
        preds, nf, changes = icm(rows["test"], paths["test"], table,
                                 mu, temp, orders=orders, limit=4)
        m = eval_preds(rows["test"], preds)
        out["configs"][name] = {"factors": nf, "iter_changes": changes, **m}
        print(name, out["configs"][name])

    p = R.OUT / "official_gohc_v3_icm.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
