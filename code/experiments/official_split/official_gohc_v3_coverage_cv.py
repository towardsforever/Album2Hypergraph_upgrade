#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Coverage-aware CV selection for GoHC v3 (order-3 + order-4 factors)."""
from __future__ import annotations

import json
import random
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
    albums_train = sorted({k[0] for k in train_keys})
    rng = random.Random(42)
    rng.shuffle(albums_train)
    folds = [set(albums_train[i::5]) for i in range(5)]

    def base_acc(keys):
        correct = total = 0
        for key in keys:
            row = rows["train"].get(key)
            gts = [int(x) for x in (row.get("gt") or [])] if row else []
            q = C.qdist(row) if row else {}
            if not gts or not q:
                continue
            pred = max(q, key=lambda l: (q[l], -l))
            for gt in gts:
                total += 1
                correct += int(pred == gt)
        return 100.0 * correct / total if total else 0.0

    grid = []
    for orders_name, orders in (("order3", (3,)), ("order34", (3, 4))):
        for mu, temp in product((0.1, 0.2, 0.3, 0.5), (0.75, 1.0, 1.5, 2.0)):
            vals = []
            for held_albums in folds:
                held = [k for k in train_keys if k[0] in held_albums]
                train = [k for k in train_keys if k[0] not in held_albums]
                table, _ = C.build_table(rows["train"], paths["train"], train, orders)
                vals.append(C.evaluate(rows["train"], paths["train"], held, table,
                                       mu, temp, orders))
            entry = {"orders": orders_name, "mu": mu, "temp": temp,
                     "cv_acc": sum(v["accuracy"] for v in vals) / 5,
                     "cv_cov": sum(v["coverage_changed"] for v in vals) / 5,
                     "cv_prec": sum(v["precision"] for v in vals) / 5,
                     "cv_fix": sum(v["fix"] for v in vals) / 5,
                     "cv_break": sum(v["break"] for v in vals) / 5}
            grid.append(entry)
            print(entry)
    b = base_acc(train_keys)
    print("base cv acc", b)
    # coverage-aware selection: precision >= 0.70, accuracy >= base; max coverage
    safe = [e for e in grid if e["cv_prec"] >= 0.70 and e["cv_acc"] >= b]
    safe.sort(key=lambda e: (e["cv_cov"], e["cv_acc"], e["cv_prec"]), reverse=True)
    selected = safe[0] if safe else max(grid, key=lambda e: e["cv_acc"])
    print("selected", selected)

    orders = (3,) if selected["orders"] == "order3" else (3, 4)
    table, _ = C.build_table(rows["train"], paths["train"], train_keys, orders)
    out = {"base_cv": b, "selected": selected, "safe_top": safe[:10],
           "splits": {}}
    for split in ("val", "test"):
        out["splits"][split] = C.evaluate(rows[split], paths[split], list(rows[split]),
                                          table, selected["mu"], selected["temp"], orders)
    p = R.OUT / "official_gohc_v3_coverage_cv.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])
    print("saved", p)


if __name__ == "__main__":
    main()
