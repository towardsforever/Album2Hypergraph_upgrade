# -*- coding: utf-8 -*-
"""B1: promote cross-photo higher-order hyperedges into L1.

Compares, under the frozen 84.77 protocol:
    L1_58          : mainline candidate-hypergraph features (58 dims)
    L1_76          : + 18 cross-photo features
    L1_76_shuffled : + the same 18 features, shuffled within album (structure control)
    L1_58_rand18   : + 18 random features (feature-count control)

Run:
    python Album2Hypergraph_v2/experiments/cross_photo/b1_promote.py --seeds 42
    python Album2Hypergraph_v2/experiments/cross_photo/b1_promote.py --seeds 42,0,1,2,3
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import defaultdict

import numpy as np

from common import (
    OUT_DIR, build_xphoto_maps, compute_xphoto_features, evaluate_predictions,
    load_all, paired_stats, pair_gt_majority, write_json,
)
import experiment_candidate_hypergraph_reliability as base


def _shuffle_within_album(x, ids, data, seed):
    out = np.array(x, copy=True)
    by_album = defaultdict(list)
    nodes = data["nodes"]
    for i, nid in enumerate(ids):
        by_album[nodes[nid].album].append(i)
    rng = np.random.default_rng(seed)
    for album, idx in by_album.items():
        if len(idx) <= 1:
            continue
        perm = rng.permutation(idx)
        out[idx] = np.asarray(x)[perm]
    return out


def _rho_from(clf, X, ids):
    prob = clf.predict_proba(X)[:, 1]
    return {int(nid): float(p) for nid, p in zip(ids, prob)}


def _fit_variant(name, Xtr, ytr, Xva, yva, Xte, ids_te, data, test_pairs, seed, fast=False):
    if fast:
        # The mainline grid selected lr=0.06, max_leaf_nodes=31 for the
        # hypergraph feature set; fixing it gives a fast, comparable first pass.
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(
            learning_rate=0.06, max_leaf_nodes=31, max_iter=220,
            l2_regularization=0.02, early_stopping=True,
            validation_fraction=0.15, random_state=seed,
        )
        clf.fit(Xtr, ytr)
        selected = {"learning_rate": 0.06, "max_leaf_nodes": 31, "mode": "fast_fixed"}
        grid = []
    else:
        clf, selected, grid = base._fit_reliability(
            Xtr, ytr, Xva, yva, seed=seed
        )
    rho_te = _rho_from(clf, Xte, ids_te)
    test_pred = base._infer_from_hypergraph(data, rho_te, test_pairs)
    return {
        "name": name,
        "selected": selected,
        "test_pred": test_pred,
        "clf": clf,
    }


def _pair_meta(data):
    photos = defaultdict(set)
    gts = defaultdict(set)
    for n in data["nodes"]:
        k = (n.album, n.pair)
        photos[k].add(n.photo)
        if isinstance(n.gt, int):
            gts[k].add(n.gt)
    return photos, gts


def _strata_accuracy(preds, test_pairs, photos, gts, covered):
    pair_gt = pair_gt_majority(test_pairs)
    groups = {
        "1_photo": lambda k, nph, cf, cv: nph == 1,
        "2_3_photos": lambda k, nph, cf, cv: 2 <= nph <= 3,
        "ge4_photos": lambda k, nph, cf, cv: nph >= 4,
        "gt_conflict": lambda k, nph, cf, cv: cf,
        "gt_consistent": lambda k, nph, cf, cv: not cf,
        "xphoto_covered": lambda k, nph, cf, cv: cv,
        "xphoto_uncovered": lambda k, nph, cf, cv: not cv,
    }
    out = {}
    for name, fn in groups.items():
        c = t = 0
        for key, gt in pair_gt.items():
            nph = len(photos.get(key, ()))
            cf = len(gts.get(key, ())) > 1
            cv = key in covered
            if not fn(key, nph, cf, cv):
                continue
            t += 1
            c += int(preds.get(key) == gt)
        out[name] = {"n": t, "correct": c, "accuracy": 100.0 * c / t if t else None}
    return out


def main(seeds, fast=False, bootstrap=2000):
    t0 = time.time()
    loaded = load_all()
    data = loaded["data"]
    splits = loaded["splits"]
    val_pairs = loaded["val_pairs"]
    test_pairs = loaded["test_pairs"]
    pair_records = data["_pair_records"]

    train_ids = {str(x) for x in splits["train"]}
    val_ids = {str(x) for x in splits["val"]}
    test_ids = {str(x) for x in splits["test"]}

    maps = build_xphoto_maps(data)
    X18, _ = compute_xphoto_features(data, maps)

    print("[1/4] building base features ...", flush=True)
    X58_tr, ytr, ids_tr = base._feature_matrix(data, "hypergraph", train_ids, require_gt=True)
    X58_va, yva, ids_va = base._feature_matrix(data, "hypergraph", val_ids, require_gt=True)
    X58_te, _yte, ids_te = base._feature_matrix(data, "hypergraph", test_ids, require_gt=False)
    X35_tr, _, _ = base._feature_matrix(data, "base", train_ids, require_gt=True)
    X35_va, _, _ = base._feature_matrix(data, "base", val_ids, require_gt=True)
    X35_te, _, _ = base._feature_matrix(data, "base", test_ids, require_gt=False)
    print("  shapes:", X58_tr.shape, X58_va.shape, X58_te.shape, flush=True)

    X18_tr = X18[ids_tr]
    X18_va = X18[ids_va]
    X18_te = X18[ids_te]
    rng = np.random.default_rng(123)
    R18_tr = rng.normal(size=X18_tr.shape)
    R18_va = rng.normal(size=X18_va.shape)
    R18_te = rng.normal(size=X18_te.shape)

    variants = {
        "L1_58": (X58_tr, X58_va, X58_te),
        "L1_76": (
            np.hstack([X58_tr, X18_tr]),
            np.hstack([X58_va, X18_va]),
            np.hstack([X58_te, X18_te]),
        ),
        "L1_76_shuffled": (
            np.hstack([X58_tr, _shuffle_within_album(X18_tr, ids_tr, data, 7)]),
            np.hstack([X58_va, _shuffle_within_album(X18_va, ids_va, data, 7)]),
            np.hstack([X58_te, _shuffle_within_album(X18_te, ids_te, data, 7)]),
        ),
        "L1_58_rand18": (
            np.hstack([X58_tr, R18_tr]),
            np.hstack([X58_va, R18_va]),
            np.hstack([X58_te, R18_te]),
        ),
        "L1_66_ev": (
            np.hstack([X58_tr, X18_tr[:, :10]]),
            np.hstack([X58_va, X18_va[:, :10]]),
            np.hstack([X58_te, X18_te[:, :10]]),
        ),
        "L1_66_cf": (
            np.hstack([X58_tr, X18_tr[:, 10:]]),
            np.hstack([X58_va, X18_va[:, 10:]]),
            np.hstack([X58_te, X18_te[:, 10:]]),
        ),
        "base_35": (X35_tr, X35_va, X35_te),
        "base_53": (
            np.hstack([X35_tr, X18_tr]),
            np.hstack([X35_va, X18_va]),
            np.hstack([X35_te, X18_te]),
        ),
    }

    # L0 pooling (no graph) and MLLM top-1
    album_test = base._predict_album_aggregate(pair_records, test_pairs, mode="top3")
    album_val = base._predict_album_aggregate(pair_records, val_pairs, mode="top3")
    l0_test = evaluate_predictions(data, album_test["preds"], test_pairs)
    l0_val = evaluate_predictions(data, album_val["preds"], val_pairs)

    result = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42 (232/58/97)",
            "rows": 3598,
            "pairs": 931,
            "xphoto_source": "outputs/phase3/memory/hyperedge_index.json",
            "feature_sets": {
                "L1_58": "mainline candidate-hypergraph (58)",
                "L1_76": "58 + 18 cross-photo features",
                "L1_76_shuffled": "58 + 18 cross-photo features shuffled within album",
                "L1_58_rand18": "58 + 18 random features",
            },
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "l0_pooling": {"test": l0_test, "val": l0_val},
        "seeds": seeds,
        "variants": {},
        "seed_accuracies": defaultdict(dict),
    }
    try:
        import sklearn
        result["environment"]["scikit_learn"] = sklearn.__version__
    except Exception:
        pass

    print("[2/4] fitting variants ...", flush=True)
    preds_by_seed = {}
    for seed in seeds:
        preds_by_seed[seed] = {}
        for name, (Xtr, Xva, Xte) in variants.items():
            print(f"  seed={seed} variant={name} ...", flush=True)
            out = _fit_variant(name, Xtr, ytr, Xva, yva, Xte, ids_te,
                              data, test_pairs, seed, fast=fast)
            # validation prediction
            rho_va = _rho_from(out["clf"], Xva, ids_va)
            val_pred = base._infer_from_hypergraph(data, rho_va, val_pairs)
            metrics = evaluate_predictions(data, out["test_pred"]["preds"], test_pairs)
            vmetrics = evaluate_predictions(data, val_pred["preds"], val_pairs)
            result["seed_accuracies"][name][str(seed)] = {
                "test_row_accuracy": metrics["row_accuracy"],
                "test_pair_accuracy": metrics["pair_accuracy"],
                "val_row_accuracy": vmetrics["row_accuracy"],
                "selected": out["selected"],
            }
            preds_by_seed[seed][name] = out["test_pred"]["preds"]
            if seed == seeds[0]:
                result["variants"][name] = {
                    "test": metrics,
                    "val": vmetrics,
                    "selected": out["selected"],
                }

    print("[3/4] paired statistics vs L1_58 (first seed) ...", flush=True)
    first = seeds[0]
    base_pred = preds_by_seed[first]["L1_58"]
    for name in ("L1_76", "L1_76_shuffled", "L1_58_rand18", "L1_66_ev", "L1_66_cf"):
        stats = paired_stats(data, base_pred, preds_by_seed[first][name], test_pairs,
                             repeats=bootstrap)
        result["variants"][name]["paired_vs_L1_58"] = stats
    result["l0_vs_L1_58"] = paired_stats(data, album_test["preds"], base_pred, test_pairs,
                                         repeats=bootstrap)

    # save predictions + stratified analysis (first seed)
    photos, gts = _pair_meta(data)
    covered = set(maps["pair_to_ev"])
    pred_dump = {}
    for name in variants:
        preds = preds_by_seed[first][name]
        pred_dump[name] = {f"{k[0]}|{k[1][0]}|{k[1][1]}": v for k, v in preds.items()}
        result["variants"][name]["strata"] = _strata_accuracy(
            preds, test_pairs, photos, gts, covered)
    pred_dump["L0_pooling"] = {f"{k[0]}|{k[1][0]}|{k[1][1]}": v
                               for k, v in album_test["preds"].items()}
    result["strata_L0"] = _strata_accuracy(album_test["preds"], test_pairs, photos, gts, covered)
    write_json("B1_predictions.json", pred_dump)

    print("[4/4] aggregation ...", flush=True)
    for name in variants:
        accs = [result["seed_accuracies"][name][str(s)]["test_row_accuracy"] for s in seeds]
        result["seed_accuracies"][name]["mean"] = float(np.mean(accs))
        result["seed_accuracies"][name]["std"] = float(np.std(accs))
        result["seed_accuracies"][name]["min"] = float(np.min(accs))
        result["seed_accuracies"][name]["max"] = float(np.max(accs))

    result["runtime_sec"] = round(time.time() - t0, 1)
    write_json("B1_results.json", result)

    # compact print
    print("\n=== B1 summary (test) ===")
    print("L0 pooling: row %.4f pair %.4f macroF1 %.2f" % (
        l0_test["row_accuracy"], l0_test["pair_accuracy"], l0_test["macro_f1_16"]))
    for name in variants:
        v = result["variants"][name]["test"]
        line = "%-16s row %.4f (%d/%d) pair %.4f macroF1 %.2f" % (
            name, v["row_accuracy"], v["row_correct"], v["row_total"],
            v["pair_accuracy"], v["macro_f1_16"])
        if "paired_vs_L1_58" in result["variants"][name]:
            p = result["variants"][name]["paired_vs_L1_58"]
            line += "  vs L1_58: +%d/-%d p=%.2g CI[%.2f,%.2f]" % (
                p["mcnemar_row"]["b_only_correct"], p["mcnemar_row"]["a_only_correct"],
                p["mcnemar_row"]["p"], p["album_bootstrap_ci95"][0],
                p["album_bootstrap_ci95"][1])
        print(line)
    print("\nseed means:")
    for name in variants:
        s = result["seed_accuracies"][name]
        print("  %-16s %.4f ± %.4f  [%.4f, %.4f]" % (
            name, s["mean"], s["std"], s["min"], s["max"]))
    print("\nstrata (pair-level accuracy):")
    keys = ["1_photo", "2_3_photos", "ge4_photos", "gt_conflict",
            "gt_consistent", "xphoto_covered", "xphoto_uncovered"]
    print("  %-16s" % "variant", "  ".join("%-15s" % k for k in keys))
    for name in variants:
        st = result["variants"][name]["strata"]
        print("  %-16s" % name, "  ".join(
            "%-15s" % ("%.2f(n=%d)" % (st[k]["accuracy"], st[k]["n"])
                       if st[k]["accuracy"] is not None else "n/a")
            for k in keys))
    print("\noutput:", OUT_DIR / "B1_results.json")
    print("runtime %.1fs" % result["runtime_sec"])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="album-cluster bootstrap repeats (paper tables: 5000)")
    args = parser.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    main(seeds, fast=args.fast, bootstrap=args.bootstrap)
