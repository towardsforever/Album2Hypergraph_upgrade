# -*- coding: utf-8 -*-
"""Shared utilities for cross-photo hyperedge experiments (B0/B1).

This module deliberately imports the frozen mainline experiment and reuses its
candidate nodes, index, feature builder and classifier fitting.  It only adds a
new incidence layer built from the already-materialised phase-3 dual
hypergraphs (``outputs/phase3/memory/hyperedge_index.json``).

No file under ``main_84.77`` is modified; outputs go to
``<workspace>/analysis/cross_photo/``.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PKG = HERE.parents[2]          # Album2Hypergraph_v2
CODE = HERE.parents[3]         # code
REPO = HERE.parents[4]         # main_84.77
WORKSPACE = HERE.parents[5]    # 论文大修改

for _p in (str(CODE), str(PKG), str(PKG / "experiments"), str(WORKSPACE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings  # noqa: E402
from graph.evidence_filter import load_photo_graphs  # noqa: E402
from l0_pipeline import load_test_edges  # noqa: E402
import experiment_candidate_hypergraph_reliability as base  # noqa: E402

OUT_DIR = WORKSPACE / "analysis" / "cross_photo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

XPHOTO_PATH = WORKSPACE / "outputs" / "phase3" / "memory" / "hyperedge_index.json"
NC = 16

XPHOTO_NAMES = [
    # evidence (10)
    "x_ev_count", "x_ev_max_order", "x_ev_mean_order", "x_ev_max_persons",
    "x_ev_label_share", "x_ev_entropy", "x_ev_margin",
    "x_ev_photo_agreement", "x_ev_provenance", "x_ev_weight_max",
    # conflict (8)
    "x_cf_count", "x_cf_rate_max", "x_cf_n_labels", "x_cf_is_minority",
    "x_cf_photo_disagreement", "x_cf_pair_photo_count",
    "x_cf_consistency", "x_cf_margin",
]


def load_all(mode: str = "top3"):
    """Load the frozen mainline data objects once."""
    graphs = load_photo_graphs()
    data = base._build_nodes(graphs, mode=mode)
    data["_index"] = base._prepare_index(data)
    data["_pair_records"] = base._records_by_pair(graphs)
    splits = base._load_splits()
    val_pairs = load_test_edges(set(splits["val"]))
    test_pairs = load_test_edges(set(splits["test"]))
    return {
        "graphs": graphs,
        "data": data,
        "splits": splits,
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
    }


def canonical_pair(pair):
    return tuple(sorted(str(x) for x in pair))


def album_photo_counts(data):
    out = Counter()
    for node in data["nodes"]:
        out[node.album] = max(out[node.album], 0)
    photos = defaultdict(set)
    for node in data["nodes"]:
        photos[node.album].add(node.photo)
    return {a: len(v) for a, v in photos.items()}


def load_xphoto_doc():
    with XPHOTO_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_xphoto_maps(data, xdoc=None, min_order=3):
    """Map phase-3 dual hyperedges to candidate-node incidences.

    Returns:
        xedges: list of dicts with candidate node ids and edge metadata
        node_to_x: node_id -> list of xedge indices
        pair_to_ev / pair_to_cf: (album, pair) -> list of xedge indices
    """
    if xdoc is None:
        xdoc = load_xphoto_doc()
    nodes = data["nodes"]
    by_record = data["by_record"]

    xedges = []
    node_to_x = defaultdict(list)
    pair_to_ev = defaultdict(list)
    pair_to_cf = defaultdict(list)

    for album, entry in xdoc.items():
        album = str(album)
        for kind in ("evidence", "conflict"):
            for h in entry.get(kind, []):
                photos = [str(p) for p in h.get("photos", [])]
                if len(photos) < min_order:
                    continue
                if kind == "evidence":
                    pairs = [canonical_pair(p) for p in h.get("shared_pairs", [])]
                else:
                    pairs = [canonical_pair(p) for p in h.get("conflict_pairs", [])]
                pairs = [p for p in pairs if len(p) == 2]
                if not pairs:
                    continue
                ids = []
                for photo in photos:
                    for pair in pairs:
                        ids.extend(by_record.get((album, photo, pair), []))
                ids = sorted(set(int(x) for x in ids))
                if len(ids) < 3:
                    continue
                persons = h.get("shared_persons") or h.get("core_persons") or []
                xid = len(xedges)
                xe = {
                    "xid": xid,
                    "type": kind,
                    "album": album,
                    "photos": photos,
                    "pairs": pairs,
                    "ids": ids,
                    "order": len(photos),
                    "n_persons": len(persons),
                    "weight": float(h.get("weight", 0.0) or 0.0),
                    "conflict_rate": float(h.get("conflict_rate", 0.0) or 0.0),
                }
                xedges.append(xe)
                for nid in ids:
                    node_to_x[nid].append(xid)
                target = pair_to_ev if kind == "evidence" else pair_to_cf
                for pair in pairs:
                    target[(album, pair)].append(xid)
    return {
        "xedges": xedges,
        "node_to_x": dict(node_to_x),
        "pair_to_ev": dict(pair_to_ev),
        "pair_to_cf": dict(pair_to_cf),
    }


def _edge_stats(xe, nodes):
    """Per-edge statistics used by candidate features (leave-one-out later)."""
    ids = xe["ids"]
    mass = Counter()
    top1_by_photo = defaultdict(Counter)
    n_rank0 = 0
    for nid in ids:
        node = nodes[nid]
        mass[node.label] += node.q
        if node.rank == 0:
            n_rank0 += 1
            top1_by_photo[node.photo][node.label] += 1
    top1 = {}
    for photo, counter in top1_by_photo.items():
        top1[photo] = max(counter.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return {
        "mass": mass,
        "total": float(sum(mass.values())),
        "top1": top1,
        "n_rank0": n_rank0,
    }


def compute_xphoto_features(data, maps, seed=42):
    """Return (n_nodes, 18) xphoto features and per-edge stats for B0."""
    nodes = data["nodes"]
    n = len(nodes)
    album_photos = album_photo_counts(data)
    X = np.zeros((n, len(XPHOTO_NAMES)), dtype=float)

    ev_count = np.zeros(n)
    ev_order_sum = np.zeros(n)
    cf_count = np.zeros(n)
    edge_stats = []

    for xe in maps["xedges"]:
        st = _edge_stats(xe, nodes)
        edge_stats.append(st)
        ids = xe["ids"]
        n_photos = max(1, xe["order"])
        prov = min(1.0, n_photos / max(1, album_photos.get(xe["album"], n_photos)))
        # global edge statistics
        labels = list(st["mass"].keys())
        total = st["total"]
        vals = sorted((v / total for v in st["mass"].values()), reverse=True) if total > 0 else [0.0]
        margin = vals[0] - vals[1] if len(vals) > 1 else vals[0]
        if xe["type"] == "evidence":
            n_major = max(st["mass"].values()) if st["mass"] else 0.0
            majority_label = max(st["mass"].items(), key=lambda kv: kv[1])[0] if st["mass"] else -1
        else:
            n_major = max(st["mass"].values()) if st["mass"] else 0.0
            majority_label = max(st["mass"].items(), key=lambda kv: kv[1])[0] if st["mass"] else -1
        n_labels = len(st["mass"])
        # photo disagreement for conflict edges
        if st["top1"]:
            top_vals = list(st["top1"].values())
            mode_label = Counter(top_vals).most_common(1)[0][0]
            photo_disagree = sum(1 for v in top_vals if v != mode_label) / max(1, len(top_vals))
        else:
            photo_disagree = 0.0
        consistency = 1.0 - float(xe["conflict_rate"])

        for nid in ids:
            node = nodes[nid]
            own = node.q
            # leave-one-out label mass
            total_o = max(1e-12, total - own)
            lab_mass = st["mass"].get(node.label, 0.0) - own
            share = max(0.0, lab_mass) / total_o
            # entropy of the leave-one-out label distribution
            ent = 0.0
            for lab, m in st["mass"].items():
                mm = m - (own if lab == node.label else 0.0)
                if mm <= 0:
                    continue
                p = mm / total_o
                ent -= p * math.log(p + 1e-12)
            ent = ent / math.log(NC) if NC > 1 else 0.0
            # margin of leave-one-out distribution
            loo = []
            for lab, m in st["mass"].items():
                mm = m - (own if lab == node.label else 0.0)
                if mm > 0:
                    loo.append(mm / total_o)
            loo.sort(reverse=True)
            loo_margin = (loo[0] - loo[1]) if len(loo) > 1 else (loo[0] if loo else 0.0)
            # agreement with per-photo top-1
            agree = sum(1 for v in st["top1"].values() if v == node.label) / max(1, len(st["top1"]))
            if xe["type"] == "evidence":
                ev_count[nid] += 1
                ev_order_sum[nid] += n_photos
                X[nid, 0] += 1.0
                X[nid, 1] = max(X[nid, 1], n_photos)
                X[nid, 3] = max(X[nid, 3], xe["n_persons"])
                X[nid, 4] = max(X[nid, 4], share)
                X[nid, 5] = max(X[nid, 5], ent)
                X[nid, 6] = max(X[nid, 6], loo_margin)
                X[nid, 7] = max(X[nid, 7], agree)
                X[nid, 8] = max(X[nid, 8], prov)
                X[nid, 9] = max(X[nid, 9], xe["weight"])
            else:
                cf_count[nid] += 1
                X[nid, 10] += 1.0
                X[nid, 11] = max(X[nid, 11], xe["conflict_rate"])
                X[nid, 12] = max(X[nid, 12], n_labels)
                X[nid, 13] = max(X[nid, 13], 1.0 if node.label != majority_label else 0.0)
                X[nid, 14] = max(X[nid, 14], photo_disagree)
                X[nid, 15] = max(X[nid, 15], n_photos)
                X[nid, 16] = max(X[nid, 16], consistency)
                X[nid, 17] = max(X[nid, 17], loo_margin)

    # means for order / count features
    mask = ev_count > 0
    X[mask, 2] = ev_order_sum[mask] / ev_count[mask]
    X[~mask, 2] = 0.0
    return X, edge_stats


def pair_gt_majority(split_pairs):
    out = {}
    for key, rec in split_pairs.items():
        gts = [g for g in rec["edges"] if isinstance(g, int)]
        if not gts:
            continue
        out[key] = Counter(gts).most_common(1)[0][0]
    return out


def evaluate_predictions(data, preds, split_pairs):
    """Row-level + pair-level + macro-F1 metrics."""
    nodes = data["nodes"]
    # row-level
    correct = total = 0
    per_class_c = Counter()
    per_class_n = Counter()
    for key, rec in split_pairs.items():
        pred = preds.get(key)
        for gt in rec["edges"]:
            if not isinstance(gt, int):
                continue
            total += 1
            per_class_n[gt] += 1
            if pred == gt:
                correct += 1
                per_class_c[gt] += 1
    # pair-level majority
    pair_gt = pair_gt_majority(split_pairs)
    p_correct = 0
    p_total = 0
    for key, gt in pair_gt.items():
        p_total += 1
        if preds.get(key) == gt:
            p_correct += 1
    # macro F1 (16 classes, absent = 0)
    rows = []
    for key, rec in split_pairs.items():
        pred = preds.get(key)
        for gt in rec["edges"]:
            if isinstance(gt, int):
                rows.append((gt, pred))
    f1s = []
    for c in range(NC):
        tp = sum(1 for gt, pr in rows if gt == c and pr == c)
        fp = sum(1 for gt, pr in rows if gt != c and pr == c)
        fn = sum(1 for gt, pr in rows if gt == c and pr != c)
        if tp + fp + fn == 0:
            f1s.append(0.0)
        else:
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {
        "row_correct": correct,
        "row_total": total,
        "row_accuracy": 100.0 * correct / total if total else 0.0,
        "pair_correct": p_correct,
        "pair_total": p_total,
        "pair_accuracy": 100.0 * p_correct / p_total if p_total else 0.0,
        "macro_f1_16": 100.0 * float(np.mean(f1s)) if f1s else 0.0,
        "per_class_accuracy": {
            int(c): (100.0 * per_class_c.get(c, 0) / per_class_n[c] if per_class_n.get(c) else None)
            for c in sorted(per_class_n)
        },
        "per_class_support": {int(c): int(n) for c, n in sorted(per_class_n.items())},
    }


def paired_stats(data, preds_a, preds_b, split_pairs, albums=None, repeats=2000, seed=42):
    """McNemar (row + pair) and album-cluster bootstrap CI for b-a."""
    # row-level discordant
    a_only = b_only = 0
    for key, rec in split_pairs.items():
        pa, pb = preds_a.get(key), preds_b.get(key)
        for gt in rec["edges"]:
            if not isinstance(gt, int):
                continue
            oa, ob = pa == gt, pb == gt
            if oa and not ob:
                a_only += 1
            elif ob and not oa:
                b_only += 1
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    # pair-level discordant
    pair_gt = pair_gt_majority(split_pairs)
    pa_only = pb_only = 0
    for key, gt in pair_gt.items():
        oa = preds_a.get(key) == gt
        ob = preds_b.get(key) == gt
        if oa and not ob:
            pa_only += 1
        elif ob and not oa:
            pb_only += 1
    pn = pa_only + pb_only
    pp = 1.0 if pn == 0 else min(1.0, 2.0 * sum(math.comb(pn, i) for i in range(min(pa_only, pb_only) + 1)) / (2 ** pn))
    # album bootstrap on row-level accuracy difference
    if albums is None:
        albums = sorted({str(k[0]) for k in split_pairs})
    by_album = defaultdict(list)
    for key in split_pairs:
        by_album[str(key[0])].append(key)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(repeats):
        sample = rng.choice(albums, size=len(albums), replace=True)
        c_a = c_b = t = 0
        for a in sample:
            for key in by_album.get(a, []):
                rec = split_pairs[key]
                pa, pb = preds_a.get(key), preds_b.get(key)
                for gt in rec["edges"]:
                    if not isinstance(gt, int):
                        continue
                    t += 1
                    c_a += int(pa == gt)
                    c_b += int(pb == gt)
        if t:
            diffs.append(100.0 * (c_b - c_a) / t)
    ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))) if diffs else (0.0, 0.0)
    return {
        "mcnemar_row": {"a_only_correct": a_only, "b_only_correct": b_only, "p": p},
        "mcnemar_pair": {"a_only_correct": pa_only, "b_only_correct": pb_only, "p": pp},
        "album_bootstrap_ci95": ci,
        "bootstrap_mean_delta_pt": float(np.mean(diffs)) if diffs else 0.0,
        "repeats": repeats,
    }


def write_json(name, payload):
    path = OUT_DIR / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
