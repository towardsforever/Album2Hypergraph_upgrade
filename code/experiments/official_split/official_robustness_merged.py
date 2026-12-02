#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Per-class and robustness diagnostics on merged official 5,104."""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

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
LABELS = ["father-child", "mother-child", "grandpa-grandchild", "grandma-grandchild",
          "friends", "siblings", "classmates", "lovers/spouses", "presenter-audience",
          "teacher-student", "trainer-trainee", "leader-subordinate", "band members",
          "dance team members", "sport team members", "colleagues"]


def gt(row):
    vals = [int(x) for x in (row.get("gt") or [])]
    return Counter(vals).most_common(1)[0][0] if vals else None


def perturb(rows, k=None, sigma=0.0, seed=0):
    rng = random.Random(seed)
    out = {}
    for key, row in rows.items():
        scores = dict(row.get("hyper_scores") or {})
        if k is not None:
            keep = sorted(scores, key=lambda c: (-scores[c], c))[:k]
            scores = {c: scores[c] for c in keep}
        if sigma:
            scores = {c: max(1e-12, v * rng.lognormvariate(0, sigma)) for c, v in scores.items()}
        z = sum(scores.values())
        if z:
            scores = {c: v / z for c, v in scores.items()}
        new = dict(row)
        new["hyper_scores"] = scores
        new["hyper_pred"] = max(scores, key=lambda c: (scores[c], -c)) if scores else None
        out[key] = new
    return out


def per_class(rows, pred):
    buckets = defaultdict(lambda: [0, 0])
    fix = defaultdict(int)
    brk = defaultdict(int)
    for key, row in rows.items():
        if key not in pred:
            continue
        for g in (row.get("gt") or []):
            g = int(g)
            buckets[g][1] += 1
            ok = int(pred[key] == g)
            buckets[g][0] += ok
            base = row.get("hyper_pred")
            if base is not None:
                if base != g and pred[key] == g:
                    fix[g] += 1
                elif base == g and pred[key] != g:
                    brk[g] += 1
    return {g: {"support": n, "correct": c, "accuracy": 100 * c / n if n else 0.0,
                "fix": fix[g], "break": brk[g]}
            for g, (c, n) in sorted(buckets.items())}


def main():
    common.TEST_CANDIDATES = MERGED
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    Xtr, ytr, _ = ch._feature_matrix(data, "hypergraph", albums["train"])
    Xva, yva, _ = ch._feature_matrix(data, "hypergraph", albums["val"])
    clf, cfg, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    rho = ch._node_reliability_map(clf, data, "hypergraph", albums["test"])
    rows = selective._pair_trace(data, rho, pair_records, split_pairs["test"])
    rows_rank = selective._pair_trace(data, {n.node_id: 1.0 for n in data["nodes"]},
                                      pair_records, split_pairs["test"])
    rows_tr = selective._pair_trace(data, {n.node_id: 1.0 for n in data["nodes"]},
                                    pair_records, split_pairs["train"])
    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=4)
    paths_te = chc.enumerate_cycle_paths(rows, max_hops=4)
    table, _ = Cv.build_table(rows_tr, paths_tr, list(rows_tr), orders=(3, 4), min_support=5)
    base_fg, _, _ = Ic.icm(rows, paths_te, table, 0.10, 2.0, orders=(3, 4), limit=4)

    out = {"records": len(rows), "mllm": R.eval_mllm_top1(split_pairs["test"]),
           "pooling": R.ch._predict_album_aggregate(pair_records, split_pairs["test"], mode="top3"),
           "goh": R.eval_preds({k: v.get("hyper_pred") for k, v in rows.items()}, split_pairs["test"]),
           "goh_rank": R.eval_preds({k: v.get("hyper_pred") for k, v in rows_rank.items()}, split_pairs["test"]),
           "factor": R.eval_preds(base_fg, split_pairs["test"]),
           "factor_shift": R.shift_metrics({k: v.get("hyper_pred") for k, v in rows.items()}, base_fg, split_pairs["test"]),
           "per_class_goh": per_class(rows, {k: v.get("hyper_pred") for k, v in rows.items()}),
           "per_class": per_class(rows, base_fg)}

    variants = {}
    for k in (1, 2, 3):
        pr = perturb(rows, k=k)
        pred, _, _ = Ic.icm(pr, paths_te, table, 0.10, 2.0, orders=(3, 4), limit=4)
        variants[f"candidate_top{k}"] = R.eval_preds(pred, split_pairs["test"])
    for sigma in (0.1, 0.2):
        pr = perturb(rows, sigma=sigma)
        pred, _, _ = Ic.icm(pr, paths_te, table, 0.10, 2.0, orders=(3, 4), limit=4)
        variants[f"score_noise_{int(sigma*100)}pct"] = R.eval_preds(pred, split_pairs["test"])

    rng = random.Random(42)
    keep_paths = {}
    for key, ps in paths_te.items():
        keep_paths[key] = [p for p in ps if rng.random() >= 0.10]
    pred, _, _ = Ic.icm(rows, keep_paths, table, 0.10, 2.0, orders=(3, 4), limit=4)
    variants["structure_drop_10pct"] = R.eval_preds(pred, split_pairs["test"])

    post = {}
    for body, dist in table.posterior.items():
        perm = list(range(16))
        rng.shuffle(perm)
        post[body] = {perm[c]: dist.get(c, 0.0) for c in range(16)}
    rnd = Cv.v3.FactorTable(posterior=post, prior=table.prior, support=table.support,
                            purity=table.purity, min_support=table.min_support)
    pred, _, _ = Ic.icm(rows, paths_te, rnd, 0.10, 2.0, orders=(3, 4), limit=4)
    variants["random_factor_table"] = R.eval_preds(pred, split_pairs["test"])
    out["variants"] = variants
    p = R.OUT / "official_robustness_merged.json"

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o

    p.write_text(json.dumps(clean(out), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(clean({k: out[k] for k in ("mllm", "pooling", "goh", "goh_rank", "factor", "factor_shift", "variants")}),
                     ensure_ascii=False, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
