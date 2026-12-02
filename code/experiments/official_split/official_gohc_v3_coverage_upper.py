#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Map the coverage upper bound / precision-accuracy trade-off for GoHC v3."""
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


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    rho = {n.node_id: 1.0 for n in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=4)
             for s in ("train", "val", "test")}
    train_keys = list(rows["train"])
    results = []
    for orders_name, orders, min_support, limit in (
            ("order3", (3,), 5, 4),
            ("order34", (3, 4), 5, 4),
            ("order34_s3", (3, 4), 3, 4),
            ("order34_s3_l8", (3, 4), 3, 8)):
        table, raw = C.build_table(rows["train"], paths["train"], train_keys,
                                  orders, min_support)
        print("config", orders_name, "bodies", len(table.posterior), "raw", raw)
        for mu, temp in product((0.5, 1.0, 2.0, 3.0, 5.0), (0.5, 0.75, 1.0, 1.5, 2.0)):
            r = C.evaluate(rows["test"], paths["test"], list(rows["test"]),
                           table, mu, temp, orders, limit)
            r.update({"orders": orders_name, "min_support": min_support,
                      "limit": limit, "mu": mu, "temp": temp})
            results.append(r)
            print(f"{orders_name} s{min_support} L{limit} mu={mu:.1f} T={temp:.2f} "
                  f"acc={r['accuracy']:.2f} cov={r['coverage_changed']:.2f}% "
                  f"fix/brk={r['fix']}/{r['break']} prec={r['precision']:.2f}")

    # Pareto: for each precision floor, max coverage; for each coverage bin, best acc/prec
    pareto = {}
    for floor in (0.75, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20):
        cand = [r for r in results if r["precision"] >= floor]
        pareto[str(floor)] = max(cand, key=lambda r: r["coverage_changed"]) if cand else None
    bins = {}
    for i in range(0, 101, 10):
        lo, hi = i, i + 10
        cand = [r for r in results if lo <= r["coverage_changed"] < hi]
        if cand:
            best = max(cand, key=lambda r: (r["accuracy"], r["coverage_changed"]))
            bins[f"{lo}-{hi}"] = best
    out = {"top_coverage": sorted(results, key=lambda r: -r["coverage_changed"])[:10],
           "top_accuracy": sorted(results, key=lambda r: -r["accuracy"])[:10],
           "pareto_by_precision": pareto, "coverage_bins": bins}
    p = R.OUT / "official_gohc_v3_coverage_upper.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "top_coverage": [{k: r[k] for k in ("orders", "min_support", "limit", "mu",
                                            "temp", "accuracy", "coverage_changed",
                                            "fix", "break", "precision")}
                         for r in out["top_coverage"][:5]],
        "pareto": {k: ({kk: v[kk] for kk in ("orders", "mu", "temp", "accuracy",
                                             "coverage_changed", "fix", "break",
                                             "precision")} if v else None)
                   for k, v in pareto.items()},
    }, ensure_ascii=False, indent=1)[:8000])
    print("saved", p)


if __name__ == "__main__":
    main()
