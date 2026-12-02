#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Structure-drop curve on merged 5,104: 0/5/10/20/25/30% paths removed, 3 seeds."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from experiments import experiment_candidate_hypergraph_reliability as ch  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
import official_gohc_v3_coverage as Cv  # noqa: E402
import official_gohc_v3_icm as Ic  # noqa: E402

MERGED = ROOT / "data" / "PIPA" / "official_candidates_test_glm-5.3-flash_merged_v4.jsonl"
RATES = [0.0, 0.05, 0.10, 0.20, 0.25, 0.30]
SEEDS = [11, 22, 33]


def main():
    common.TEST_CANDIDATES = MERGED
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    Xtr, ytr, _ = ch._feature_matrix(data, "hypergraph", albums["train"])
    Xva, yva, _ = ch._feature_matrix(data, "hypergraph", albums["val"])
    clf, _, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    rho = ch._node_reliability_map(clf, data, "hypergraph", albums["test"])
    rows = selective._pair_trace(data, rho, pair_records, split_pairs["test"])
    rows_tr = selective._pair_trace(data, {n.node_id: 1.0 for n in data["nodes"]},
                                    pair_records, split_pairs["train"])
    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=4)
    paths = chc.enumerate_cycle_paths(rows, max_hops=4)
    table, _ = Cv.build_table(rows_tr, paths_tr, list(rows_tr), orders=(3, 4), min_support=5)

    # 0% reference is the full-structure prediction.
    base, _, _ = Ic.icm(rows, paths, table, 0.10, 2.0, orders=(3, 4), limit=4)
    base_acc = R.eval_preds(base, split_pairs["test"])["accuracy"]

    points = []
    for rate in RATES:
        accs = []
        for seed in SEEDS:
            rng = random.Random(seed)
            kept = {}
            for key, ps in paths.items():
                kept[key] = [p for p in ps if rng.random() >= rate]
            pred, _, _ = Ic.icm(rows, kept, table, 0.10, 2.0, orders=(3, 4), limit=4)
            accs.append(R.eval_preds(pred, split_pairs["test"])["accuracy"])
        points.append({"rate": rate, "accs": accs,
                       "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1))})
    out = {"baseline": base_acc, "points": points, "seeds": SEEDS,
           "protocol": "merged official 5,104; GoHC mu=0.10; paths removed independently"}
    (ROOT / "analysis" / "official_split" / "structure_drop_curve.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    xs = [p["rate"] * 100 for p in points]
    ys = [p["mean"] for p in points]
    err = [p["std"] for p in points]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.errorbar(xs, ys, yerr=err, marker="o", linewidth=2, capsize=3)
    offsets = {0: (0, 13), 5: (-34, -18), 10: (0, 13), 20: (24, 8), 25: (-34, -18), 30: (10, 13)}
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=offsets.get(int(x), (0, 10)),
                    ha="center", fontsize=7.5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("Removed paths (%)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Structure-drop curve (mean $\\pm$ std, 3 seeds)")
    ax.grid(alpha=0.3)
    ax.set_xticks(xs)
    ax.set_ylim(82.2, 83.95)
    fig.tight_layout()
    png = ROOT / "analysis" / "official_split" / "structure_drop_curve.png"
    fig.savefig(png, dpi=200)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", png)


if __name__ == "__main__":
    main()
