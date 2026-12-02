#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extra motivation experiments: keep-1, photo-count strata, random factor table."""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from experiments import experiment_candidate_hypergraph_reliability as ch  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
import official_txt_eval as E  # noqa: E402
import official_gohc_v3_coverage as Cv  # noqa: E402
import official_gohc_v3_icm as Ic  # noqa: E402


def pair_accuracy(rows, pred):
    correct = total = 0
    for key, row in rows.items():
        gts = [int(x) for x in (row.get("gt") or [])]
        if not gts:
            continue
        gt = Counter(gts).most_common(1)[0][0]
        total += 1
        correct += int(pred.get(key) == gt)
    return 100 * correct / total if total else 0.0, correct, total


def build(records, clf, albums_te):
    graphs = common.build_graphs(records)
    data = ch._build_nodes(graphs, mode="top3")
    data["_index"] = ch._prepare_index(data)
    pair_records = ch._records_by_pair(graphs)
    split_pairs = common.split_pairs_from_records(records)
    rho = ch._node_reliability_map(clf, data, "hypergraph", albums_te)
    rows = selective._pair_trace(data, rho, pair_records, split_pairs)
    return rows


def main():
    records = E.build_records()
    tr_records, tr_graphs, tr_data, tr_pairs, tr_splits, tr_albums = R.build_arrays()
    Xtr, ytr, _ = ch._feature_matrix(tr_data, "hypergraph", tr_albums["train"])
    Xva, yva, _ = ch._feature_matrix(tr_data, "hypergraph", tr_albums["val"])
    clf, cfg, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    albums_te = {r["album"] for r in records}
    rows = build(records, clf, albums_te)
    goh = {k: v.get("hyper_pred") for k, v in rows.items()}

    tr_rows = selective._pair_trace(tr_data, {n.node_id: 1.0 for n in tr_data["nodes"]},
                                    tr_pairs, tr_splits["train"])
    paths_tr = chc.enumerate_cycle_paths(tr_rows, max_hops=4)
    table, _ = Cv.build_table(tr_rows, paths_tr, list(tr_rows), orders=(3, 4), min_support=5)
    paths = chc.enumerate_cycle_paths(rows, max_hops=4)
    fg, _, _ = Ic.icm(rows, paths, table, 0.10, 2.0, orders=(3, 4), limit=4)

    out = {"scorer": cfg}
    out["full_pair_goh"] = pair_accuracy(rows, goh)
    out["full_pair_factor"] = pair_accuracy(rows, fg)

    # photo count per pair
    by_pair = defaultdict(list)
    for r in records:
        by_pair[(r["album"], tuple(r["persons"]))].append(r)
    bins = {1: [], 2: [], 3: [], 4: []}
    for k, g in by_pair.items():
        bins[min(4, len(g))].append(k)
    strata = {}
    for n, keys in bins.items():
        keyset = set(keys)
        rr = {k: v for k, v in rows.items() if k in keyset}
        gg = {k: goh[k] for k in rr}
        ff = {k: fg.get(k, goh.get(k)) for k in rr}
        strata[str(n) if n < 4 else "4+"] = {
            "pairs": len(rr),
            "goh_pair": pair_accuracy(rr, gg),
            "factor_pair": pair_accuracy(rr, ff),
        }
    out["photo_strata"] = strata

    # keep-1: one record per pair
    keep = []
    rng = random.Random(42)
    for k, g in by_pair.items():
        keep.append(rng.choice(g))
    rows1 = build(keep, clf, {r["album"] for r in keep})
    goh1 = {k: v.get("hyper_pred") for k, v in rows1.items()}
    out["keep1_pair_goh"] = pair_accuracy(rows1, goh1)
    out["keep1_pairs"] = len(rows1)

    # random factor table: permute target labels within each body
    rng = random.Random(42)
    labels = list(range(16))
    post = {}
    for body, dist in table.posterior.items():
        perm = labels[:]
        rng.shuffle(perm)
        post[body] = {perm[c]: dist.get(c, 0.0) for c in labels}
    rnd = Cv.v3.FactorTable(posterior=post, prior=table.prior,
                            support=table.support, purity=table.purity,
                            min_support=table.min_support)
    fg_rand, _, _ = Ic.icm(rows, paths, rnd, 0.10, 2.0, orders=(3, 4), limit=4)
    out["random_factor_pair"] = pair_accuracy(rows, fg_rand)
    out["random_factor_edge_acc"] = R.eval_preds(fg_rand, common.split_pairs_from_records(records))

    p = ROOT / "analysis" / "official_split" / "motivation_extra.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
