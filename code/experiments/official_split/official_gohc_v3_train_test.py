#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Clean train -> test evaluation of GoHC v3 (no CV, no test tuning).

Protocol:
- Factor table: mined from ALL official train pairs only.
- Weights: frozen conservative setting mu=0.05, T=2.0 (from prior run;
  not tuned on official test here).
- Official test: evaluated once.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
import official_gohc_v3_coverage as C  # noqa: E402


def base_eval(rows, keys):
    correct = total = changed = 0
    for key in keys:
        row = rows.get(key)
        gts = [int(x) for x in (row.get("gt") or [])] if row else []
        q = C.qdist(row) if row else {}
        if not gts or not q:
            continue
        pred = max(q, key=lambda l: (q[l], -l))
        for gt in gts:
            total += 1
            correct += int(pred == gt)
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total}


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    rho = {n.node_id: 1.0 for n in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=3)
             for s in ("train", "val", "test")}
    train_keys = list(rows["train"])
    test_keys = list(rows["test"])
    table, raw_bodies = C.build_table(rows["train"], paths["train"], train_keys,
                                     orders=(3,), min_support=5)
    base = base_eval(rows["test"], test_keys)
    v3 = C.evaluate(rows["test"], paths["test"], test_keys, table,
                    mu=0.05, temp=2.0, orders=(3,), limit=4)
    out = {
        "protocol": "official train only for factor table; official test evaluated once; "
                    "no CV, no test tuning",
        "table": {"orders": [3], "min_support": 5,
                  "raw_bodies": raw_bodies, "used_bodies": len(table.posterior),
                  "train_pairs": len(train_keys)},
        "weights": {"mu": 0.05, "temperature": 2.0},
        "test": {"base": base, "v3": v3},
    }
    p = R.OUT / "official_gohc_v3_train_test.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
