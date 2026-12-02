#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Coverage upper-bound sweep for GoHC v3 ICM (official train -> test).

This is an exploratory Pareto scan, not a selection protocol. The main result
remains the frozen mu=0.05/T=2/order34 configuration.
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
    results = []
    for orders_name, orders in (("order3", (3,)), ("order34", (3, 4))):
        table, raw = C.build_table(rows["train"], paths["train"], list(rows["train"]),
                                   orders, min_support=5)
        print(orders_name, "bodies", len(table.posterior), "raw", raw)
        for mu, temp in product((0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0),
                                (0.75, 1.0, 1.5, 2.0)):
            preds, nf, changes = I.icm(rows["test"], paths["test"], table,
                                       mu, temp, orders=orders, limit=4)
            m = I.eval_preds(rows["test"], preds)
            m.update({"orders": orders_name, "mu": mu, "temp": temp,
                      "factors": nf, "iter_changes": changes})
            results.append(m)
            print(f"{orders_name} mu={mu:.2f} T={temp:.2f} "
                  f"acc={m['accuracy']:.2f} cov={m['coverage_changed']:.2f}% "
                  f"fix/brk={m['fix']}/{m['break']} prec={m['precision']:.2f}")

    pareto = {}
    for floor in (0.75, 0.70, 0.60, 0.50, 0.40, 0.30):
        cand = [r for r in results if r["precision"] >= floor]
        pareto[str(floor)] = max(cand, key=lambda r: r["coverage_changed"]) if cand else None
    bins = {}
    for lo in range(0, 31, 5):
        cand = [r for r in results if lo <= r["coverage_changed"] < lo + 5]
        if cand:
            bins[f"{lo}-{lo+5}"] = max(cand, key=lambda r: (r["accuracy"], r["precision"]))
    out = {"top_coverage": sorted(results, key=lambda r: -r["coverage_changed"])[:12],
           "top_accuracy": sorted(results, key=lambda r: -r["accuracy"])[:12],
           "pareto_by_precision": pareto, "coverage_bins": bins}
    p = R.OUT / "official_gohc_v3_icm_upper.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "pareto": {k: ({kk: v[kk] for kk in ("orders", "mu", "temp", "accuracy",
                                             "coverage_changed", "fix", "break",
                                             "precision")} if v else None)
                   for k, v in pareto.items()},
        "top_coverage": [{k: r[k] for k in ("orders", "mu", "temp", "accuracy",
                                            "coverage_changed", "fix", "break",
                                            "precision")} for r in out["top_coverage"][:6]],
    }, ensure_ascii=False, indent=1)[:8000])
    print("saved", p)


if __name__ == "__main__":
    main()
