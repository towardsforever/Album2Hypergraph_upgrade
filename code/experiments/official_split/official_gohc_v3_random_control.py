#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Random-factor control for GoHC v3 ICM.

If the gain is from the base MLLM rather than the graph, permuting the factor
table's target distribution should not change the result. If the graph matters,
the randomized table should lose the gain.
"""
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
import official_gohc_v3_icm as I  # noqa: E402


def randomise_table(table, seed=42):
    rng = random.Random(seed)
    labels = list(range(16))
    post = {}
    for body, row in table.posterior.items():
        perm = labels[:]
        rng.shuffle(perm)
        post[body] = {perm[c]: row.get(c, 0.0) for c in labels}
    return C.v3.FactorTable(posterior=post, prior=table.prior,
                            support=table.support, purity=table.purity,
                            min_support=table.min_support, min_purity=table.min_purity)


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    rho = {n.node_id: 1.0 for n in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=4)
             for s in ("train", "val", "test")}
    table, _ = C.build_table(rows["train"], paths["train"], list(rows["train"]),
                             orders=(3, 4), min_support=5)
    out = {}
    for name, tab in (("real", table), ("random", randomise_table(table))):
        preds, nf, changes = I.icm(rows["test"], paths["test"], tab,
                                   mu=0.05, temp=2.0, orders=(3, 4), limit=4)
        out[name] = I.eval_preds(rows["test"], preds)
        out[name]["factors"] = nf
        out[name]["iter_changes"] = changes
        print(name, out[name])
    p = R.OUT / "official_gohc_v3_random_control.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
