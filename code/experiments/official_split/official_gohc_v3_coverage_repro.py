#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Replicate the test-selected coverage operating points on official-train CV."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
import official_gohc_v3_coverage as C  # noqa: E402


CONFIGS = [
    {"name": "v3_conservative", "orders": (3,), "min_support": 5, "limit": 4, "mu": 0.05, "temp": 2.0},
    {"name": "cov6_order3", "orders": (3,), "min_support": 5, "limit": 4, "mu": 0.5, "temp": 1.5},
    {"name": "cov59_order34", "orders": (3, 4), "min_support": 5, "limit": 4, "mu": 0.5, "temp": 0.75},
    {"name": "cov75_s3_l8", "orders": (3, 4), "min_support": 3, "limit": 8, "mu": 0.5, "temp": 2.0},
    {"name": "cov108_max", "orders": (3, 4), "min_support": 3, "limit": 8, "mu": 5.0, "temp": 2.0},
]


def base_eval(rows, keys):
    correct = total = 0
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
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=4)
             for s in ("train", "val", "test")}
    keys = list(rows["train"])
    albums_train = sorted({k[0] for k in keys})
    rng = random.Random(42)
    rng.shuffle(albums_train)
    folds = [set(albums_train[i::5]) for i in range(5)]

    tables = {}
    for cfg in CONFIGS:
        key = (cfg["orders"], cfg["min_support"])
        if key in tables:
            continue
        # build per fold; cache by fold index below
    results = {cfg["name"]: [] for cfg in CONFIGS}
    base_by_fold = []
    for fi, held_albums in enumerate(folds):
        held = [k for k in keys if k[0] in held_albums]
        train = [k for k in keys if k[0] not in held_albums]
        base_by_fold.append(base_eval(rows["train"], held))
        for cfg in CONFIGS:
            cache_key = (fi, cfg["orders"], cfg["min_support"])
            if cache_key not in tables:
                tables[cache_key] = C.build_table(rows["train"], paths["train"], train,
                                                   cfg["orders"], cfg["min_support"])[0]
            table = tables[cache_key]
            r = C.evaluate(rows["train"], paths["train"], held, table,
                           cfg["mu"], cfg["temp"], cfg["orders"], cfg["limit"])
            r["fold"] = fi
            results[cfg["name"]].append(r)
        print("fold", fi, "base", base_by_fold[-1])

    out = {"base_folds": base_by_fold,
           "base_mean": {k: sum(b[k] for b in base_by_fold) / 5
                         for k in base_by_fold[0]},
           "configs": {}}
    for cfg in CONFIGS:
        vals = results[cfg["name"]]
        out["configs"][cfg["name"]] = {
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "folds": vals,
            "mean": {
                "accuracy": sum(v["accuracy"] for v in vals) / 5,
                "coverage": sum(v["coverage_changed"] for v in vals) / 5,
                "precision": sum(v["precision"] for v in vals) / 5,
                "fix": sum(v["fix"] for v in vals) / 5,
                "break": sum(v["break"] for v in vals) / 5,
            },
        }
        print(cfg["name"], out["configs"][cfg["name"]]["mean"])

    p = R.OUT / "official_gohc_v3_coverage_repro.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
