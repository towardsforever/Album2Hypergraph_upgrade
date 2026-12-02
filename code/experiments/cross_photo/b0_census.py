# -*- coding: utf-8 -*-
"""B0: census / purity / coverage of cross-photo higher-order hyperedges.

Run:
    python Album2Hypergraph_v2/experiments/cross_photo/b0_census.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common import (
    NC, OUT_DIR, XPHOTO_PATH, build_xphoto_maps, compute_xphoto_features,
    evaluate_predictions, load_all, load_xphoto_doc, pair_gt_majority, write_json,
)


def _split_of(splits):
    out = {}
    for k in ("train", "val", "test"):
        for a in splits[k]:
            out[str(a)] = k
    return out


def _pair_photo_counts(data):
    photos = defaultdict(set)
    for node in data["nodes"]:
        photos[(node.album, node.pair)].add(node.photo)
    return {k: len(v) for k, v in photos.items()}


def _gt_sets(data):
    out = defaultdict(set)
    for node in data["nodes"]:
        if isinstance(node.gt, int):
            out[(node.album, node.pair)].add(node.gt)
    return out


def _purity(data, xedges):
    nodes = data["nodes"]
    total_w = 0.0
    pure_w = 0.0
    per_edge = []
    for xe in xedges:
        if xe["type"] != "evidence":
            continue
        top1 = Counter()
        for nid in xe["ids"]:
            node = nodes[nid]
            if node.rank == 0:
                top1[node.label] += 1
        n = sum(top1.values())
        if n == 0:
            continue
        purity = max(top1.values()) / n
        per_edge.append(purity)
        total_w += n
        pure_w += purity * n
    return {
        "n_edges": len(per_edge),
        "weighted_purity": pure_w / total_w if total_w else 0.0,
        "mean_purity": float(np.mean(per_edge)) if per_edge else 0.0,
        "p10_purity": float(np.percentile(per_edge, 10)) if per_edge else 0.0,
        "p50_purity": float(np.percentile(per_edge, 50)) if per_edge else 0.0,
    }


def main():
    loaded = load_all()
    data = loaded["data"]
    splits = loaded["splits"]
    split_of = _split_of(splits)
    maps = build_xphoto_maps(data)
    X, _ = compute_xphoto_features(data, maps)

    pair_photos = _pair_photo_counts(data)
    gt_sets = _gt_sets(data)
    gt_conflict = {k for k, v in gt_sets.items() if len(v) > 1}

    # current candidate-index views
    index = data["_index"]
    cur_pair_label = {(a, p) for (a, p, _l) in index["same_pair_label"]}
    cur_triad = {(a, p) for (a, _ph, p) in index["triad_edges"]}

    result = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42 (232/58/97)",
            "xphoto_source": str(XPHOTO_PATH),
            "min_order": 3,
        },
        "splits": {},
    }

    for split in ("train", "val", "test"):
        albums = {str(a) for a in splits[split]}
        pairs = {k for k in pair_photos if k[0] in albums}
        ev_edges = [xe for xe in maps["xedges"] if xe["type"] == "evidence" and xe["album"] in albums]
        cf_edges = [xe for xe in maps["xedges"] if xe["type"] == "conflict" and xe["album"] in albums]
        ev_pairs = {k for k in maps["pair_to_ev"] if k[0] in albums}
        cf_pairs = {k for k in maps["pair_to_cf"] if k[0] in albums}
        covered_ev = pairs & ev_pairs
        covered_cf = pairs & cf_pairs
        multi = {k for k in pairs if pair_photos.get(k, 0) >= 2}
        single = pairs - multi
        gt_cf = {k for k in gt_conflict if k[0] in albums}

        # per-covered-pair edge counts
        counts = [len(maps["pair_to_ev"].get(k, [])) for k in covered_ev]
        result["splits"][split] = {
            "albums": len(albums),
            "pairs_with_candidate_nodes": len(pairs),
            "pairs_mainline": len(loaded["test_pairs"]) if split == "test" else (
                len(loaded["val_pairs"]) if split == "val" else None),
            "candidate_nodes_with_gt": sum(1 for n in data["nodes"] if n.album in albums and n.gt is not None),
            "evidence_edges": len(ev_edges),
            "conflict_edges": len(cf_edges),
            "evidence_order_hist": dict(sorted(Counter(xe["order"] for xe in ev_edges).items())),
            "conflict_order_hist": dict(sorted(Counter(xe["order"] for xe in cf_edges).items())),
            "pairs_covered_evidence": len(covered_ev),
            "pairs_covered_conflict": len(covered_cf),
            "evidence_coverage": len(covered_ev) / max(1, len(pairs)),
            "evidence_coverage_mainline": (
                len(covered_ev & set(loaded["val_pairs"])) / max(1, len(loaded["val_pairs"]))
                if split == "val" else
                len(covered_ev & set(loaded["test_pairs"])) / max(1, len(loaded["test_pairs"]))
                if split == "test" else None),
            "conflict_coverage": len(covered_cf) / max(1, len(pairs)),
            "evidence_coverage_multi_photo": len(covered_ev & multi) / max(1, len(multi)),
            "evidence_coverage_single_photo": len(covered_ev & single) / max(1, len(single)),
            "edges_per_covered_pair": {
                "mean": float(np.mean(counts)) if counts else 0.0,
                "median": float(np.median(counts)) if counts else 0.0,
                "max": int(max(counts)) if counts else 0,
            },
            "gt_conflict_pairs": len(gt_cf),
            "conflict_edges_overlap_gt": len(covered_cf & gt_cf),
            "conflict_edge_precision_vs_gt": len(covered_cf & gt_cf) / max(1, len(covered_cf)),
            "gt_conflict_recall_by_conflict_edges": len(covered_cf & gt_cf) / max(1, len(gt_cf)),
            "candidate_index_overlap": {
                "covered_ev_with_triad": len(covered_ev & cur_triad),
                "covered_ev_without_triad": len(covered_ev - cur_triad),
                "covered_ev_with_pair_label": len(covered_ev & cur_pair_label),
            },
        }

    result["purity_test"] = _purity(data, [xe for xe in maps["xedges"] if xe["type"] == "evidence"
                                           and xe["album"] in {str(a) for a in splits["test"]}])
    result["purity_all"] = _purity(data, maps["xedges"])

    # feature sanity: fraction of nodes with non-zero xphoto features
    test_albums = {str(a) for a in splits["test"]}
    test_ids = [n.node_id for n in data["nodes"] if n.album in test_albums]
    result["feature_coverage"] = {
        "test_nodes": len(test_ids),
        "with_any_ev_feature": int(np.sum(np.any(X[test_ids, :10] != 0, axis=1))),
        "with_any_cf_feature": int(np.sum(np.any(X[test_ids, 10:] != 0, axis=1))),
    }

    write_json("B0_census.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
