#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Statistical GoH: label-level fusion of pooling, node mass, composition, prior.

For each pair/label:
  f1 = log pooling distribution
  f2 = log node-mass distribution (GoH candidates, rho=1)
  f3 = prior-centred composition lift (GoHC factor score)
  f4 = log train label prior
Fit a softmax regression on official train pairs; evaluate official test once.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
from models import gohc_v3 as v3  # noqa: E402
import official_gohc_v3_coverage as C  # noqa: E402
import official_gohc_v3_icm as I  # noqa: E402


def majority_gt(row):
    gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
    return max(set(gts), key=gts.count) if gts else None


def closures_for(rows, paths, key, orders=(3, 4), limit=4):
    out = []
    for p in paths.get(key, []):
        if int(p.get("order", 0)) not in orders:
            continue
        support = [tuple(s) for s in (p.get("support_keys") or [])]
        if any(s not in rows for s in support):
            continue
        dists = [C.qdist(rows[s]) for s in support]
        if all(dists):
            out.append(dists)
        if len(out) >= limit:
            break
    return out


def features_for(rows, paths, table, key):
    row = rows[key]
    labels = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    if not labels:
        return None, None
    pool = {int(k): float(v) for k, v in (row.get("base_scores") or {}).items() if int(k) in labels}
    qmass = {int(k): float(v) for k, v in (row.get("hyper_scores") or {}).items() if int(k) in labels}
    zp = sum(pool.values()) or 1.0
    zq = sum(qmass.values()) or 1.0
    pool = {k: v / zp for k, v in pool.items()}
    qmass = {k: v / zq for k, v in qmass.items()}
    closures = closures_for(rows, paths, key)
    comp = {l: 0.0 for l in labels}
    if closures:
        out = v3.infer_edge(pool, closures, table,
                            v3.ConstraintWeights(global_weight=1.0),
                            temperature=1.0)
        comp = out.get("factor_scores") or comp
    prior = table.prior
    feats = []
    for label in labels:
        feats.append([
            math.log(max(pool.get(label, 0.0), 1e-9)),
            math.log(max(qmass.get(label, 0.0), 1e-9)),
            float(comp.get(label, 0.0)),
            math.log(max(prior.get(label, 0.0), 1e-9)),
        ])
    X = np.asarray(feats, dtype=np.float64)
    # standardise columns; store means/scales outside
    return X, labels


def build_dataset(rows, paths, table, keys):
    groups, labels_all, ys = [], [], []
    Xs = []
    for key in keys:
        gt = majority_gt(rows[key])
        if gt is None:
            continue
        X, labels = features_for(rows, paths, table, key)
        if X is None or gt not in labels:
            continue
        Xs.append(X)
        labels_all.append(labels)
        ys.append(labels.index(gt))
    mean = np.vstack(Xs).mean(axis=0)
    std = np.vstack(Xs).std(axis=0) + 1e-8
    Xs = [(X - mean) / std for X in Xs]
    return Xs, labels_all, ys, mean, std


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_softmax(Xs, ys, dim, epochs=300, lr=0.1, l2=1e-3):
    W = np.zeros((dim, 16))
    n = len(Xs)
    for it in range(epochs):
        grad = np.zeros_like(W)
        loss = 0.0
        for X, y in zip(Xs, ys):
            logits = X @ W[:, :X.shape[0]]
            # per-group labels may be subset; use full 16 weight but only rows labels
            logits = X @ W
            p = softmax(logits)
            loss -= math.log(max(p[y], 1e-12))
            p[y] -= 1.0
            grad += X.T @ p
        grad /= max(1, n)
        grad += l2 * W
        W -= lr * grad
    return W


def predict(X, W):
    return int(np.argmax(X @ W))


def main():
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    rho = {n.node_id: 1.0 for n in data["nodes"]}
    rows = {s: selective._pair_trace(data, rho, pair_records, split_pairs[s])
            for s in ("train", "val", "test")}
    paths = {s: chc.enumerate_cycle_paths(rows[s], max_hops=4)
             for s in ("train", "val", "test")}
    table, _ = C.build_table(rows["train"], paths["train"], list(rows["train"]),
                             orders=(3, 4), min_support=5)
    train_keys = [k for k in rows["train"] if majority_gt(rows["train"][k]) is not None]
    test_keys = [k for k in rows["test"] if majority_gt(rows["test"][k]) is not None]
    Xtr, labels_tr, ytr, mean, std = build_dataset(rows["train"], paths["train"], table, train_keys)
    print("train groups", len(Xtr), "features", Xtr[0].shape[1])
    # full 16-class weights: labels in train are subset; use label ids as column indices
    # Build group with all 16 columns: scores for absent labels = -inf; here labels are
    # actual label ids but cols need mapping. Use 16-dim one-hot over actual labels.
    # Rebuild y as actual label id and W 16x16; features rows only subset.
    Xtr2, labels_tr2, ytr2 = [], [], []
    for key in train_keys:
        gt = majority_gt(rows["train"][key])
        X, labels = features_for(rows["train"], paths["train"], table, key)
        if X is None or gt not in labels:
            continue
        X = (X - mean) / std
        Xtr2.append(X)
        labels_tr2.append(labels)
        ytr2.append(labels.index(gt))
    W = np.zeros((Xtr[0].shape[1], 16))
    for it in range(250):
        grad = np.zeros_like(W)
        loss = 0.0
        for X, labels, y in zip(Xtr2, labels_tr2, ytr2):
            scores = np.asarray([X[i] @ W[:, lab] for i, lab in enumerate(labels)])
            p = softmax(scores.reshape(1, -1))[0]
            loss -= math.log(max(p[y], 1e-12))
            p[y] -= 1.0
            grad[:, labels] += X.T * p[None, :]
        grad /= max(1, len(Xtr2))
        grad += 1e-3 * W
        W -= 0.1 * grad
        if it % 50 == 0:
            print("iter", it, "loss", round(loss / max(1, len(Xtr2)), 4))

    def eval_split(rows_s, paths_s, keys_s):
        correct = total = changed = 0
        base_correct = 0
        for key in keys_s:
            gt = majority_gt(rows_s[key])
            X, labels = features_for(rows_s, paths_s, table, key)
            if X is None or gt is None:
                continue
            X = (X - mean) / std
            scores = np.asarray([X[i] @ W[:, lab] for i, lab in enumerate(labels)])
            pred = labels[int(np.argmax(softmax(scores.reshape(1, -1))[0]))]
            # base pooling
            base = max(C.qdist(rows_s[key]), key=lambda l: (C.qdist(rows_s[key])[l], -l)) if C.qdist(rows_s[key]) else None
            for g in rows_s[key].get("gt") or []:
                total += 1
                correct += int(pred == g)
                base_correct += int(base == g)
            if pred != base:
                changed += 1
        return {"accuracy": 100.0 * correct / total if total else 0.0,
                "correct": correct, "total": total,
                "base_accuracy": 100.0 * base_correct / total if total else 0.0,
                "changed_pairs": changed}

    out = {"train_groups": len(Xtr2), "features": int(Xtr[0].shape[1]),
           "val": eval_split(rows["val"], paths["val"], list(rows["val"])),
           "test": eval_split(rows["test"], paths["test"], list(rows["test"]))}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    p = R.OUT / "official_goh_statistical.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
