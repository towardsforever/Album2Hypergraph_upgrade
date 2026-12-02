#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Explicit pairwise GoG baseline on merged official PIPA 5,104.

Edges are built directly from candidate attributes:

  pair:      same (album, pair), different photo
  relation:  same (album, pair, label), different photo
  context:   same (album, photo, person), different pair
  triad:     three complete pair records in one photo

No hyperedge index is used.  Node features are candidate attributes only;
graph features are direct-neighbour summaries (degree, q, same-label mass).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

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
NC = 16


def build_adj(data):
    nodes = data["nodes"]
    adj = defaultdict(lambda: defaultdict(set))  # i -> type -> set(j)

    def add(i, j, etype):
        if i == j:
            return
        adj[i][etype].add(j)
        adj[j][etype].add(i)

    for (aid, pair), ids in data["by_album_pair"].items():
        ids = list(ids)
        for i, j in combinations(ids, 2):
            if nodes[i].photo == nodes[j].photo:
                continue
            add(i, j, "pair")
            if nodes[i].label == nodes[j].label:
                add(i, j, "relation")

    by_photo_person = defaultdict(list)
    for n in nodes:
        for p in n.pair:
            by_photo_person[(n.album, n.photo, p)].append(n.node_id)
    for ids in by_photo_person.values():
        for i, j in combinations(ids, 2):
            if nodes[i].pair == nodes[j].pair:
                continue
            add(i, j, "context")

    for (aid, photo), pair_keys in data["by_photo_pair"].items():
        persons = sorted({p for pair in pair_keys for p in pair})
        for tri in combinations(persons, 3):
            ab = tuple(sorted((tri[0], tri[1])))
            ac = tuple(sorted((tri[0], tri[2])))
            bc = tuple(sorted((tri[1], tri[2])))
            if not all(p in pair_keys for p in (ab, ac, bc)):
                continue
            for p1, p2 in ((ab, ac), (ab, bc), (ac, bc)):
                for i in data["by_record"].get((aid, photo, p1), []):
                    for j in data["by_record"].get((aid, photo, p2), []):
                        add(i, j, "triad")

    return adj


def node_features(n):
    label = [1.0 if n.label == c else 0.0 for c in range(NC)]
    rank = [1.0 if n.rank == r else 0.0 for r in range(3)]
    return [float(n.q), float(n.rank), float(ch.conf_weight(n.conf)), float(n.rank == 0)] + rank + label


def neigh_features(n, adj):
    feats = []
    q = float(n.q)
    label = int(n.label)
    for etype in ("pair", "relation", "context", "triad"):
        ids = adj.get(n.node_id, {}).get(etype, set())
        qs = [adjnodes_q[j] for j in ids]
        same = [adjnodes_q[j] for j in ids if adjnodes[j].label == label]
        feats += [
            float(len(ids)),
            float(sum(qs)),
            float(np.mean(qs)) if qs else 0.0,
            float(max(qs)) if qs else 0.0,
            float(len(same)),
            float(sum(same)),
            float(np.mean(same)) if same else 0.0,
            float(max(same)) if same else 0.0,
        ]
    # total degree and cross-type label mass
    allids = set().union(*(adj.get(n.node_id, {}).get(t, set())
                           for t in ("pair", "relation", "context", "triad")))
    qs = [adjnodes_q[j] for j in allids]
    same = [adjnodes_q[j] for j in allids if adjnodes[j].label == label]
    feats += [float(len(allids)), float(sum(qs)), float(sum(same))]
    return feats


def main():
    common.TEST_CANDIDATES = MERGED
    records, graphs, data, pair_records, split_pairs, albums = R.build_arrays()
    global adjnodes, adjnodes_q
    adjnodes = data["nodes"]
    adjnodes_q = {n.node_id: float(n.q) for n in adjnodes}
    adj = build_adj(data)
    ids_by_split = {k: set(v) for k, v in albums.items()}
    X = {}
    for split in ("train", "val", "test"):
        rows = []
        for n in adjnodes:
            if n.album not in ids_by_split[split]:
                continue
            if split != "test" and n.gt is None:
                continue
            rows.append(node_features(n) + neigh_features(n, adj))
        X[split] = np.asarray(rows, dtype=float)
    ytr = np.asarray([1 if n.gt is not None and n.label == n.gt else 0
                      for n in adjnodes if n.album in ids_by_split["train"] and n.gt is not None])
    yva = np.asarray([1 if n.gt is not None and n.label == n.gt else 0
                      for n in adjnodes if n.album in ids_by_split["val"] and n.gt is not None])
    clf = HistGradientBoostingClassifier(learning_rate=0.10, max_leaf_nodes=15,
                                         max_iter=220, l2_regularization=0.02,
                                         early_stopping=True, validation_fraction=0.15,
                                         random_state=42)
    # Main protocol: validation selects hyperparameters; final fit uses train only.
    clf.fit(X["train"], ytr)
    test_ids = [n.node_id for n in adjnodes if n.album in ids_by_split["test"]]
    prob = clf.predict_proba(X["test"])[:, 1]
    rho = {i: float(p) for i, p in zip(test_ids, prob)}
    data["_index"] = ch._prepare_index(data)
    rows = selective._pair_trace(data, rho, pair_records, split_pairs["test"])
    base = {k: v.get("hyper_pred") for k, v in rows.items()}
    # composition table from train, full GoH index only for path table (not features)
    data["_index"] = ch._prepare_index(data)
    rows_tr = selective._pair_trace(data, {n.node_id: 1.0 for n in data["nodes"]},
                                    pair_records, split_pairs["train"])
    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=4)
    table, _ = Cv.build_table(rows_tr, paths_tr, list(rows_tr), orders=(3, 4), min_support=5)
    paths = chc.enumerate_cycle_paths(rows, max_hops=4)
    pred, _, _ = Ic.icm(rows, paths, table, 0.10, 2.0, orders=(3, 4), limit=4)
    out = {
        "nodes": len(adjnodes),
        "edges": {t: sum(len(adj[i].get(t, ())) for i in adj) // 2
                  for t in ("pair", "relation", "context", "triad")},
        "gog": R.eval_preds(base, split_pairs["test"]),
        "factor": R.eval_preds(pred, split_pairs["test"]),
        "shift": R.shift_metrics(base, pred, split_pairs["test"]),
    }
    p = R.OUT / "official_explicit_gog.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
