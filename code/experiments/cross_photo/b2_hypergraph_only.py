# -*- coding: utf-8 -*-
"""B2: can the hypergraph replace pooling, rather than decorate it?

Variants (all under the frozen 84.77 split, fast-fixed HGB lr=.06/31):

  P5_pair_only          : 35 base features (includes pair statistics = pooling-like)
  P1_no_pair_ctx_triad  : base without pair statistics + context + triad
  P2_no_pair_all_higher : base without pair statistics + same-relation + context
                          + triad + 18 cross-photo features
  P3_no_pair_xphoto     : base without pair statistics + 18 cross-photo features
  P4_full_76            : mainline 58 + 18 cross-photo features
  MP                    : no learned model; hypergraph-weighted pooling
                          score(c) = sum_n q_n * (1 + a*ev_count_n + b*photo_agree_n + c*cf_count_n)

The point: if P1/P2/P3 can reach ~82 without pair statistics, the hypergraph
can replace pooling; if they collapse, pooling (the pair view) is the actual
aggregator and the higher-order edges are only decoration.

Run:
    python Album2Hypergraph_v2/experiments/cross_photo/b2_hypergraph_only.py --bootstrap 2000
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import Counter, defaultdict

import numpy as np

from common import (
    OUT_DIR, build_xphoto_maps, compute_xphoto_features, evaluate_predictions,
    load_all, paired_stats, pair_gt_majority, write_json,
)
import experiment_candidate_hypergraph_reliability as base


def _group_features(data, ids):
    """Build per-node base + hyper feature blocks once for a split."""
    nodes = data["nodes"]
    index = data["_index"]
    rows_base, rows_hyper = [], []
    for nid in ids:
        node = nodes[nid]
        pair_stats = base._group_stats(
            nodes, data["by_album_pair"].get((node.album, node.pair), []),
            node.label, leave_out=node.node_id)
        photo_stats = base._group_stats(
            nodes, data["by_album_photo"].get((node.album, node.photo), []),
            node.label, leave_out=node.node_id)
        record_stats = base._group_stats(
            nodes, data["by_record"].get((node.album, node.photo, node.pair), []),
            node.label, leave_out=node.node_id)
        rows_base.append(base._base_features(node, pair_stats, photo_stats, record_stats))
        rows_hyper.append(base._hyper_features(node, data, index))
    return np.asarray(rows_base, dtype=float), np.asarray(rows_hyper, dtype=float)


def _fit_fast(Xtr, ytr, seed=42):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(
        learning_rate=0.06, max_leaf_nodes=31, max_iter=220,
        l2_regularization=0.02, early_stopping=True,
        validation_fraction=0.15, random_state=seed)
    clf.fit(Xtr, ytr)
    return clf


def _predict_from_clf(clf, data, X, ids, split_pairs):
    prob = clf.predict_proba(X)[:, 1]
    rho = {int(nid): float(p) for nid, p in zip(ids, prob)}
    return base._infer_from_hypergraph(data, rho, split_pairs)


def _mp_predict(data, split_pairs, X18, a, b, c):
    nodes = data["nodes"]
    preds = {}
    for key in split_pairs:
        aid, pair = key
        score = Counter()
        for nid in data["by_album_pair"].get((aid, pair), []):
            node = nodes[nid]
            w = 1.0 + a * X18[nid, 0] + b * X18[nid, 7] + c * X18[nid, 10]
            score[node.label] += node.q * max(0.0, w)
        pred = max(score.items(), key=lambda kv: (kv[1], -kv[0]))[0] if score else None
        preds[key] = pred
    return preds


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


def _pair_meta(data):
    photos = defaultdict(set)
    gts = defaultdict(set)
    for n in data["nodes"]:
        k = (n.album, n.pair)
        photos[k].add(n.photo)
        if isinstance(n.gt, int):
            gts[k].add(n.gt)
    return photos, gts


def _strata(preds, test_pairs, photos, gts, covered):
    pair_gt = pair_gt_majority(test_pairs)
    groups = {
        "1_photo": lambda nph, cf, cv: nph == 1,
        "2_3_photos": lambda nph, cf, cv: 2 <= nph <= 3,
        "ge4_photos": lambda nph, cf, cv: nph >= 4,
        "gt_conflict": lambda nph, cf, cv: cf,
        "gt_consistent": lambda nph, cf, cv: not cf,
        "xphoto_covered": lambda nph, cf, cv: cv,
        "xphoto_uncovered": lambda nph, cf, cv: not cv,
    }
    out = {}
    for name, fn in groups.items():
        c = t = 0
        for key, gt in pair_gt.items():
            nph = len(photos.get(key, ()))
            cf = len(gts.get(key, ())) > 1
            cv = key in covered
            if not fn(nph, cf, cv):
                continue
            t += 1
            c += int(preds.get(key) == gt)
        out[name] = {"n": t, "correct": c, "accuracy": 100.0 * c / t if t else None}
    return out


def main(bootstrap=2000):
    t0 = time.time()
    loaded = load_all()
    data = loaded["data"]
    splits = loaded["splits"]
    val_pairs = loaded["val_pairs"]
    test_pairs = loaded["test_pairs"]

    train_set = set(map(str, splits["train"]))
    val_set = set(map(str, splits["val"]))
    test_set = set(map(str, splits["test"]))
    train_ids = [n.node_id for n in data["nodes"] if n.album in train_set]
    val_ids = [n.node_id for n in data["nodes"] if n.album in val_set]
    test_ids = [n.node_id for n in data["nodes"] if n.album in test_set]

    print("[1/4] building features ...", flush=True)
    Btr, Htr = _group_features(data, train_ids)
    Bva, Hva = _group_features(data, val_ids)
    Bte, Hte = _group_features(data, test_ids)
    ytr = np.asarray([1 if data["nodes"][i].gt is not None and data["nodes"][i].label == data["nodes"][i].gt else 0
                      for i in train_ids])
    yva = np.asarray([1 if data["nodes"][i].gt is not None and data["nodes"][i].label == data["nodes"][i].gt else 0
                      for i in val_ids])
    maps = build_xphoto_maps(data)
    X18, _ = compute_xphoto_features(data, maps)
    X18_tr, X18_va, X18_te = X18[train_ids], X18[val_ids], X18[test_ids]
    print("  base/hyper/x18:", Btr.shape, Htr.shape, X18_tr.shape, flush=True)

    # base without pair statistics: indices 4..10 removed
    def no_pair(B):
        return np.hstack([B[:, :4], B[:, 11:]])

    rng = np.random.default_rng(321)
    R18_tr = rng.normal(size=X18_tr.shape)
    R18_va = rng.normal(size=X18_va.shape)
    R18_te = rng.normal(size=X18_te.shape)

    variants = {
        "P5_pair_only": (Btr, Bva, Bte),
        "P6_no_pair_base": (no_pair(Btr), no_pair(Bva), no_pair(Bte)),
        "P7_no_pair_rand18": (
            np.hstack([no_pair(Btr), R18_tr]),
            np.hstack([no_pair(Bva), R18_va]),
            np.hstack([no_pair(Bte), R18_te]),
        ),
        "P8_no_pair_xphoto_shuffled": (
            np.hstack([no_pair(Btr), _shuffle_within_album(X18_tr, train_ids, data, 7)]),
            np.hstack([no_pair(Bva), _shuffle_within_album(X18_va, val_ids, data, 7)]),
            np.hstack([no_pair(Bte), _shuffle_within_album(X18_te, test_ids, data, 7)]),
        ),
        "P9_no_pair_ev10": (
            np.hstack([no_pair(Btr), X18_tr[:, :10]]),
            np.hstack([no_pair(Bva), X18_va[:, :10]]),
            np.hstack([no_pair(Bte), X18_te[:, :10]]),
        ),
        "P10_no_pair_cf8": (
            np.hstack([no_pair(Btr), X18_tr[:, 10:]]),
            np.hstack([no_pair(Bva), X18_va[:, 10:]]),
            np.hstack([no_pair(Bte), X18_te[:, 10:]]),
        ),
        "P1_no_pair_ctx_triad": (
            np.hstack([no_pair(Btr), Htr[:, 12:20]]),
            np.hstack([no_pair(Bva), Hva[:, 12:20]]),
            np.hstack([no_pair(Bte), Hte[:, 12:20]]),
        ),
        "P2_no_pair_all_higher": (
            np.hstack([no_pair(Btr), Htr[:, 8:20], X18_tr]),
            np.hstack([no_pair(Bva), Hva[:, 8:20], X18_va]),
            np.hstack([no_pair(Bte), Hte[:, 8:20], X18_te]),
        ),
        "P3_no_pair_xphoto": (
            np.hstack([no_pair(Btr), X18_tr]),
            np.hstack([no_pair(Bva), X18_va]),
            np.hstack([no_pair(Bte), X18_te]),
        ),
        "P4_full_76": (
            np.hstack([Btr, Htr, X18_tr]),
            np.hstack([Bva, Hva, X18_va]),
            np.hstack([Bte, Hte, X18_te]),
        ),
    }

    print("[2/4] fitting learned variants ...", flush=True)
    result = {
        "protocol": {
            "dataset": "PIPA", "split": "album-level seed=42 (232/58/97)",
            "classifier": "HGB fixed lr=0.06/31, early_stopping",
            "variants": list(variants),
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "bootstrap_repeats": bootstrap,
        "variants": {},
    }
    preds = {}
    for name, (Xtr, Xva, Xte) in variants.items():
        print("  variant", name, flush=True)
        clf = _fit_fast(Xtr, ytr)
        test_pred = _predict_from_clf(clf, data, Xte, test_ids, test_pairs)
        val_pred = _predict_from_clf(clf, data, Xva, val_ids, val_pairs)
        preds[name] = test_pred["preds"]
        result["variants"][name] = {
            "test": evaluate_predictions(data, test_pred["preds"], test_pairs),
            "val": evaluate_predictions(data, val_pred["preds"], val_pairs),
        }

    print("[3/4] hypergraph-weighted pooling (no learned model) ...", flush=True)
    best = None
    for a in (0.0, 0.1, 0.2):
        for b in (0.0, 0.1, 0.2):
            for c in (0.0, 0.1):
                pv = _mp_predict(data, val_pairs, X18, a, b, c)
                v = evaluate_predictions(data, pv, val_pairs)["row_accuracy"]
                if best is None or v > best[0]:
                    best = (v, a, b, c)
    _, a, b, c = best
    mp_pred = _mp_predict(data, test_pairs, X18, a, b, c)
    preds["MP_tuned"] = mp_pred
    result["mp"] = {
        "params": {"a_ev_count": a, "b_photo_agreement": b, "c_cf_count": c},
        "val_accuracy": best[0],
        "test": evaluate_predictions(data, mp_pred, test_pairs),
    }
    # untuned MP = plain confidence pooling
    mp0 = _mp_predict(data, test_pairs, X18, 0.0, 0.0, 0.0)
    result["mp"]["plain_pooling_via_mp"] = evaluate_predictions(data, mp0, test_pairs)

    print("[4/4] paired stats + strata ...", flush=True)
    photos, gts = _pair_meta(data)
    covered = set(maps["pair_to_ev"])
    base_pred = preds["P5_pair_only"]
    for name in variants:
        if name == "P5_pair_only":
            continue
        result["variants"][name]["paired_vs_P5"] = paired_stats(
            data, base_pred, preds[name], test_pairs, repeats=bootstrap)
    result["mp"]["paired_vs_P5"] = paired_stats(
        data, base_pred, mp_pred, test_pairs, repeats=bootstrap)
    for name, p in preds.items():
        st = _strata(p, test_pairs, photos, gts, covered)
        if name in result["variants"]:
            result["variants"][name]["strata"] = st
    result["mp"]["strata"] = _strata(mp_pred, test_pairs, photos, gts, covered)
    result["runtime_sec"] = round(time.time() - t0, 1)
    write_json("B2_results.json", result)

    print("\n=== B2 summary (test) ===")
    print("%-24s %8s %8s %8s" % ("variant", "row", "pair", "macroF1"))
    for name in list(variants) + ["MP_tuned"]:
        if name == "MP_tuned":
            m = result["mp"]["test"]
        else:
            m = result["variants"][name]["test"]
        print("%-24s %8.4f %8.4f %8.2f" % (
            name, m["row_accuracy"], m["pair_accuracy"], m["macro_f1_16"]))
    print("\nMP params:", result["mp"]["params"])
    print("MP plain pooling:", result["mp"]["plain_pooling_via_mp"]["row_accuracy"])
    print("runtime %.1fs" % result["runtime_sec"])
    print("output:", OUT_DIR / "B2_results.json")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    main(bootstrap=args.bootstrap)
