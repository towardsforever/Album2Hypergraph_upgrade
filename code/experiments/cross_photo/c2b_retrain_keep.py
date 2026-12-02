# -*- coding: utf-8 -*-
"""C2b: retrain-on-keep-1 control for the keep-1 ablation.

C2 applied the full-evidence model to keep-1 inputs, which confounds
"less multi-image evidence" with "train/test feature-distribution shift".
C2b retrains the same GoH model on keep-1 *training* albums and evaluates on
keep-1 *test* albums:

  full        : full train -> full test
  keep_full   : full train -> keep-1 test      (C2)
  keep_retrain: keep-1 train -> keep-1 test    (distribution matched)

If keep_retrain recovers most of the full accuracy, the drop in C2 was mostly
distribution shift; if it stays low, multi-image evidence is genuinely used.

Run:
    python Album2Hypergraph_v2/experiments/cross_photo/c2b_retrain_keep.py --seeds 42,0,1
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import defaultdict

import numpy as np

from common import OUT_DIR, load_all, pair_gt_majority, write_json
import experiment_candidate_hypergraph_reliability as base
from c1c2_cross_image import _fast_fit, _pair_photos, _select_one_photo_per_pair


def _group_keys(pp, test_pairs):
    groups = {"2": [], "3": [], "4+": []}
    for key in test_pairs:
        nph = len(pp.get(key, ()))
        if nph == 2:
            groups["2"].append(key)
        elif nph == 3:
            groups["3"].append(key)
        elif nph >= 4:
            groups["4+"].append(key)
    return groups


def _acc(preds, keys, pair_gt):
    c = t = 0
    for k in keys:
        gt = pair_gt.get(k)
        if gt is None:
            continue
        t += 1
        c += int(preds.get(k) == gt)
    return (c / t if t else None), c, t


def _fit_predict(data, graphs, train_albums, test_albums, split_pairs,
                 keep_seed=None, seed=42):
    """Build features on data, fit on train albums, predict test pairs."""
    Xtr, ytr, _ = base._feature_matrix(data, "hypergraph", train_albums, require_gt=True)
    clf = _fast_fit(Xtr, ytr, seed=seed)
    Xte, _, ids = base._feature_matrix(data, "hypergraph", test_albums, require_gt=False)
    rho = {int(i): float(p) for i, p in zip(ids, clf.predict_proba(Xte)[:, 1])}
    pred = base._infer_from_hypergraph(data, rho, split_pairs)["preds"]
    return pred


def main(seeds):
    t0 = time.time()
    loaded = load_all()
    data = loaded["data"]
    graphs = loaded["graphs"]
    splits = loaded["splits"]
    test_pairs = loaded["test_pairs"]
    train_albums = {str(a) for a in splits["train"]}
    test_albums = {str(a) for a in splits["test"]}
    pair_gt = pair_gt_majority(test_pairs)
    pp = _pair_photos(data)
    groups = _group_keys(pp, test_pairs)

    # split_pairs for inference/eval is the full test dict; keys not in data are skipped
    test_split = {k: v for k, v in test_pairs.items()}

    print("[C2b] full train -> full test ...", flush=True)
    full_pred = _fit_predict(data, graphs, train_albums, test_albums, test_split)
    out = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "seeds": seeds,
        "groups": {},
        "per_seed": [],
    }
    for g, keys in groups.items():
        a, c, t = _acc(full_pred, keys, pair_gt)
        out["groups"][g] = {"full": a, "full_correct": c, "n": t}

    for seed in seeds:
        print(f"[C2b] seed={seed}: keep-1 train + keep-1 test ...", flush=True)
        keep_train_graphs = _select_one_photo_per_pair(graphs, train_albums, seed)
        keep_test_graphs = _select_one_photo_per_pair(graphs, test_albums, seed)
        combined_graphs = {**keep_train_graphs, **keep_test_graphs}
        combined_data = base._build_nodes(combined_graphs, mode="top3")
        combined_data["_index"] = base._prepare_index(combined_data)
        keep_keys = {k for k in combined_data["by_album_pair"]
                     if str(k[0]) in test_albums}
        keep_split = {k: {"edges": [pair_gt[k]]} for k in test_pairs
                      if k in keep_keys and k in pair_gt}
        keep_pred = _fit_predict(combined_data, combined_graphs, train_albums, test_albums,
                                 keep_split, seed=seed)
        row = {"seed": seed, "groups": {}}
        for g, keys in groups.items():
            a, c, t = _acc(keep_pred, keys, pair_gt)
            row["groups"][g] = {"keep_retrain": a, "correct": c, "n": t}
        out["per_seed"].append(row)
        print("  " + "  ".join(f"{g}: {row['groups'][g]['keep_retrain']:.4f}"
                               for g in groups), flush=True)

    for g in groups:
        vals = [r["groups"][g]["keep_retrain"] for r in out["per_seed"]]
        out["groups"][g]["keep_retrain_mean"] = float(np.mean(vals))
        out["groups"][g]["keep_retrain_std"] = float(np.std(vals))
        out["groups"][g]["delta_vs_full"] = out["groups"][g]["full"] - float(np.mean(vals))
        out["groups"][g]["keep_full_model"] = out["groups"][g].get("keep_full_model")

    out["runtime_sec"] = round(time.time() - t0, 1)
    write_json("C2b_results.json", out)

    print("\n=== C2b (pair-level accuracy) ===")
    print("%-5s %8s %14s %10s" % ("group", "full", "keep_retrain", "delta"))
    for g in ("2", "3", "4+"):
        r = out["groups"][g]
        print("%-5s %8.4f %8.4f±%.4f %10.4f" % (
            g, r["full"], r["keep_retrain_mean"], r["keep_retrain_std"], r["delta_vs_full"]))
    print("output:", OUT_DIR / "C2b_results.json")
    print("runtime %.1fs" % out["runtime_sec"])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,0,1")
    args = parser.parse_args()
    main([int(x) for x in args.seeds.split(",") if x.strip()])
