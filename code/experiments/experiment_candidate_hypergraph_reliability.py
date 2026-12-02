"""Direct candidate-coupled hypergraph inference experiment.

This experiment tests the revised evidence flow:

    MLLM top-k candidates
    -> candidate evidence nodes in one hypergraph
    -> hypergraph reliability estimation
    -> direct relation inference

The key comparison keeps the MLLM outputs, train/val/test split, candidate
nodes, and classifier family fixed. Only the structural features change:

    album:      direct top-k aggregation, retained only as a diagnostic;
    base_lr:    local candidate reliability only;
    graph_lr:   local + pairwise graph evidence;
    hyper_lr:   local + higher-order hypergraph evidence.

The main paper path is the direct transition from independent MLLM top-1
prediction to hypergraph inference.  The album aggregation number is kept in
the report only as an ablation reference, not as a sequential module.

Output:
    outputs/phase10/candidate_hypergraph_reliability.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA, STR_TO_LABEL_PIPA
from graph.evidence_filter import RANK_W, aggregate_pair, load_photo_graphs
from graph.hypergraph_builder import build_candidate_hypergraph_index
from l0_pipeline import load_test_edges
from pipa_common import conf_weight

NC = 16
SEED = 42
EPS = 1e-9


@dataclass(frozen=True)
class CandidateNode:
    node_id: int
    album: str
    photo: str
    pair: tuple[str, str]
    rank: int
    label: int
    rel_name: str
    conf: str
    q: float
    gt: int | None
    mappable_record: bool


def _load_splits():
    with (settings.CONFIG_DIR / "splits.json").open(encoding="utf-8") as f:
        return json.load(f)


def _norm(values):
    total = float(sum(values))
    if total <= 0:
        return [0.0 for _ in values]
    return [float(v) / total for v in values]


def _entropy_from_counter(counter):
    total = float(sum(counter.values()))
    if total <= 0:
        return 0.0
    ent = 0.0
    for value in counter.values():
        p = float(value) / total
        if p > 0:
            ent -= p * math.log(p + EPS)
    return ent / math.log(NC)


def _margin_from_counter(counter):
    total = float(sum(counter.values()))
    if total <= 0:
        return 0.0
    vals = sorted((float(v) / total for v in counter.values()), reverse=True)
    if len(vals) == 1:
        return vals[0]
    return vals[0] - vals[1]


def _candidate_weight(rank, conf):
    rank_weight = RANK_W[rank] if rank < len(RANK_W) else 0.0
    return float(conf_weight(conf)) * float(rank_weight)


def _records_by_pair(graphs):
    out = {}
    for aid, photos in graphs.items():
        by_pair = defaultdict(list)
        for pid, pdata in photos.items():
            for pk, rec in pdata["pairs"].items():
                by_pair[tuple(pk)].append(dict(rec, photo=str(pid)))
        for pk, records in by_pair.items():
            out[(str(aid), tuple(pk))] = records
    return out


def _build_nodes(graphs, mode="top3"):
    nodes = []
    by_album = defaultdict(list)
    by_album_pair = defaultdict(list)
    by_album_photo = defaultdict(list)
    by_record = defaultdict(list)
    by_photo_pair = {}

    for aid, photos in graphs.items():
        aid = str(aid)
        for photo, pdata in photos.items():
            photo = str(photo)
            by_photo_pair[(aid, photo)] = set(tuple(pk) for pk in pdata["pairs"])
            for pair, rec in pdata["pairs"].items():
                pair = tuple(pair)
                cands = rec.get("cands") or []
                raw = []
                if isinstance(mode, str) and mode.startswith("top"):
                    try:
                        max_rank = int(mode[3:])
                    except ValueError:
                        max_rank = len(RANK_W)
                    max_rank = max(1, min(max_rank, len(RANK_W)))
                else:
                    max_rank = len(RANK_W)
                for rank, item in enumerate(cands[:max_rank]):
                    rel, conf = item
                    if rel in STR_TO_LABEL_PIPA:
                        raw.append((rank, rel, conf, _candidate_weight(rank, conf)))
                qs = _norm([x[3] for x in raw])
                for (rank, rel, conf, _), q in zip(raw, qs):
                    node = CandidateNode(
                        node_id=len(nodes),
                        album=aid,
                        photo=photo,
                        pair=pair,
                        rank=rank,
                        label=STR_TO_LABEL_PIPA[rel],
                        rel_name=rel,
                        conf=conf,
                        q=q,
                        gt=rec.get("gt") if isinstance(rec.get("gt"), int) else None,
                        mappable_record=bool(rec.get("mappable")),
                    )
                    nodes.append(node)
                    by_album[aid].append(node.node_id)
                    by_album_pair[(aid, pair)].append(node.node_id)
                    by_album_photo[(aid, photo)].append(node.node_id)
                    by_record[(aid, photo, pair)].append(node.node_id)
    return {
        "nodes": nodes,
        "by_album": by_album,
        "by_album_pair": by_album_pair,
        "by_album_photo": by_album_photo,
        "by_record": by_record,
        "by_photo_pair": by_photo_pair,
    }


def _group_stats(nodes, ids, label=None, leave_out=None):
    ids = [i for i in ids if i != leave_out]
    mass = Counter()
    photos = set()
    top1 = Counter()
    for i in ids:
        node = nodes[i]
        mass[node.label] += node.q
        photos.add(node.photo)
        if node.rank == 0:
            top1[node.label] += 1
    total = float(sum(mass.values()))
    label_mass = float(mass.get(label, 0.0)) if label is not None else 0.0
    return {
        "order": len(ids),
        "photos": len(photos),
        "mass": total,
        "label_mass": label_mass,
        "label_share": label_mass / total if total > 0 else 0.0,
        "entropy": _entropy_from_counter(mass),
        "margin": _margin_from_counter(mass),
        "top1_unique": len(top1),
        "top1_label_count": int(top1.get(label, 0)) if label is not None else 0,
    }


def _prepare_index(data, include_families=None):
    """Use the shared candidate-coupled hypergraph implementation.

    Keeping construction in ``graph.hypergraph_builder`` ensures the main
    experiment and the production graph code use the same incidence
    definition.  The experiment only learns reliability from the resulting
    hypergraph; it no longer maintains a second private graph builder.
    ``include_families`` is used by the structural ablation.
    """
    return build_candidate_hypergraph_index(
        data["nodes"],
        data["by_album_pair"],
        data["by_photo_pair"],
        data["by_record"],
        include_families=include_families,
    )


def _base_features(node, pair_stats, photo_stats, record_stats):
    label_oh = [1.0 if node.label == c else 0.0 for c in range(NC)]
    rank_oh = [1.0 if node.rank == r else 0.0 for r in range(3)]
    conf_val = float(conf_weight(node.conf)) / 3.0
    return [
        node.q,
        float(node.rank),
        conf_val,
        1.0 if node.rank == 0 else 0.0,
        pair_stats["photos"],
        pair_stats["order"],
        pair_stats["entropy"],
        pair_stats["margin"],
        pair_stats["label_share"],
        pair_stats["top1_unique"],
        pair_stats["top1_label_count"],
        photo_stats["order"],
        photo_stats["entropy"],
        photo_stats["label_share"],
        record_stats["entropy"],
        record_stats["margin"],
    ] + rank_oh + label_oh


def _graph_features(node, data, index):
    nodes = data["nodes"]
    pair_ids = data["by_album_pair"].get((node.album, node.pair), [])
    same_label_ids = index["same_pair_label"].get(
        (node.album, node.pair, node.label), []
    )
    p1, p2 = node.pair
    ctx_ids = set(index["same_photo_person"].get((node.album, node.photo, p1), []))
    ctx_ids.update(index["same_photo_person"].get((node.album, node.photo, p2), []))
    ctx_ids = list(ctx_ids)

    # Pairwise graph: each hyperedge is reduced to ordinary neighbors.
    same_label_neighbor_q = [
        nodes[i].q for i in same_label_ids
        if i != node.node_id and nodes[i].photo != node.photo
    ]
    pair_neighbor_q = [
        nodes[i].q for i in pair_ids
        if i != node.node_id and nodes[i].photo != node.photo
    ]
    ctx_neighbor_q = [
        nodes[i].q for i in ctx_ids
        if i != node.node_id and nodes[i].label == node.label
    ]
    return [
        len(pair_neighbor_q),
        float(sum(pair_neighbor_q)),
        float(np.mean(pair_neighbor_q)) if pair_neighbor_q else 0.0,
        len(same_label_neighbor_q),
        float(sum(same_label_neighbor_q)),
        float(np.mean(same_label_neighbor_q)) if same_label_neighbor_q else 0.0,
        float(max(same_label_neighbor_q)) if same_label_neighbor_q else 0.0,
        len(ctx_neighbor_q),
        float(sum(ctx_neighbor_q)),
        float(np.mean(ctx_neighbor_q)) if ctx_neighbor_q else 0.0,
    ]


def _hyper_features(node, data, index):
    nodes = data["nodes"]
    pair_ids = data["by_album_pair"].get((node.album, node.pair), [])
    record_ids = data["by_record"].get((node.album, node.photo, node.pair), [])
    photo_ids = data["by_album_photo"].get((node.album, node.photo), [])
    same_label_ids = index["same_pair_label"].get(
        (node.album, node.pair, node.label), []
    )
    p1, p2 = node.pair
    ctx_ids = set(index["same_photo_person"].get((node.album, node.photo, p1), []))
    ctx_ids.update(index["same_photo_person"].get((node.album, node.photo, p2), []))
    triads = index["triad_edges"].get((node.album, node.photo, node.pair), [])
    triad_ids = []
    for ids in triads:
        triad_ids.extend(ids)

    pair_stats = _group_stats(nodes, pair_ids, node.label, leave_out=node.node_id)
    same_label_stats = _group_stats(
        nodes, same_label_ids, node.label, leave_out=node.node_id
    )
    ctx_stats = _group_stats(nodes, list(ctx_ids), node.label, leave_out=node.node_id)
    triad_stats = _group_stats(nodes, triad_ids, node.label, leave_out=node.node_id)

    n_photos = max(pair_stats["photos"], 1)
    same_rel_density = (
        same_label_stats["photos"] / n_photos if n_photos > 0 else 0.0
    )
    conflict_strength = max(0.0, pair_stats["top1_unique"] - 1.0)
    return [
        pair_stats["order"],
        pair_stats["photos"],
        pair_stats["mass"],
        pair_stats["label_share"],
        pair_stats["entropy"],
        pair_stats["margin"],
        pair_stats["top1_unique"],
        pair_stats["top1_label_count"],
        same_label_stats["order"],
        same_label_stats["photos"],
        same_label_stats["mass"],
        same_rel_density,
        ctx_stats["order"],
        ctx_stats["mass"],
        ctx_stats["label_share"],
        ctx_stats["entropy"],
        triad_stats["order"],
        triad_stats["mass"],
        triad_stats["label_share"],
        triad_stats["entropy"],
        conflict_strength,
        len(record_ids),
        len(photo_ids),
    ]


def _feature_matrix(data, feature_set, album_ids, require_gt=True):
    """Build candidate features with optional evaluation-label filtering.

    Training/validation rows need labels to construct ``y``.  Inference does
    not: all candidate nodes must still receive features even when the input
    package has no ground-truth field.
    """
    nodes = data["nodes"]
    album_ids = set(str(x) for x in album_ids)
    index = data["_index"]
    rows, y, node_ids = [], [], []
    for node in nodes:
        if node.album not in album_ids:
            continue
        if require_gt and node.gt is None:
            continue
        pair_stats = _group_stats(
            nodes, data["by_album_pair"].get((node.album, node.pair), []),
            node.label, leave_out=node.node_id,
        )
        photo_stats = _group_stats(
            nodes, data["by_album_photo"].get((node.album, node.photo), []),
            node.label, leave_out=node.node_id,
        )
        record_stats = _group_stats(
            nodes, data["by_record"].get((node.album, node.photo, node.pair), []),
            node.label, leave_out=node.node_id,
        )
        feat = _base_features(node, pair_stats, photo_stats, record_stats)
        if feature_set == "graph":
            feat = feat + _graph_features(node, data, index)
        elif feature_set == "hypergraph":
            feat = feat + _hyper_features(node, data, index)
        elif feature_set != "base":
            raise ValueError(f"unknown feature set: {feature_set}")
        rows.append(feat)
        y.append(
            1 if node.gt is not None and node.label == node.gt else 0
        )
        node_ids.append(node.node_id)
    return np.asarray(rows, dtype=float), np.asarray(y, dtype=int), node_ids


def _fit_reliability(Xtr, ytr, Xva, yva, seed=SEED):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    grid = []
    best = None
    for lr in (0.03, 0.06, 0.10):
        for max_leaf_nodes in (15, 31):
            clf = HistGradientBoostingClassifier(
                learning_rate=lr,
                max_leaf_nodes=max_leaf_nodes,
                max_iter=220,
                l2_regularization=0.02,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=seed,
            )
            clf.fit(Xtr, ytr)
            pva = clf.predict_proba(Xva)[:, 1]
            auc = roc_auc_score(yva, pva) if len(set(yva)) > 1 else 0.0
            ap = average_precision_score(yva, pva)
            row = {
                "learning_rate": lr,
                "max_leaf_nodes": max_leaf_nodes,
                "auc": float(auc),
                "ap": float(ap),
            }
            grid.append(row)
            key = (row["auc"], row["ap"], -lr, -max_leaf_nodes)
            if best is None or key > best[0]:
                best = (key, row, clf)
    return best[2], best[1], grid


def _predict_mllm_top1(split_pairs):
    """Measure independent per-photo MLLM top-1 before any album reasoning."""
    correct = total = 0
    for split_rec in split_pairs.values():
        for gt, pred in zip(split_rec["edges"], split_rec["mllm_top1"]):
            if not isinstance(gt, int):
                continue
            total += 1
            correct += int(pred == gt)
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "correct": correct,
        "total": total,
    }


def _predict_album_aggregate(pair_records, split_pairs, mode="top3"):
    """Diagnostic ablation: direct pooling without candidate hypergraph reasoning."""
    preds = {}
    correct = total = 0
    for key, split_rec in split_pairs.items():
        aid, pair = str(key[0]), tuple(key[1])
        agg = aggregate_pair(pair_records.get((aid, pair), []), mode=mode)
        pred = agg["pred"] if agg else None
        preds[(aid, pair)] = pred
        for gt in split_rec["edges"]:
            if isinstance(gt, int):
                total += 1
                correct += int(pred == gt)
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "preds": preds,
    }


def _node_reliability_map(clf, data, feature_set, album_ids):
    X, _, ids = _feature_matrix(
        data, feature_set, album_ids, require_gt=False
    )
    if len(ids) == 0:
        return {}
    prob = clf.predict_proba(X)[:, 1]
    return {node_id: float(p) for node_id, p in zip(ids, prob)}


def _infer_from_hypergraph(data, reliability, split_pairs):
    """Infer the relation directly from hypergraph-weighted candidate mass.

    The input is still the raw per-photo candidate records.  There is no
    preceding album-prediction stage here: each candidate node contributes its
    local mass ``q`` multiplied by the reliability ``rho`` estimated from its
    incident hyperedges, and the relation with the largest accumulated mass
    is emitted as the album-level prediction.
    """
    nodes = data["nodes"]
    correct = total = 0
    preds = {}
    node_usage = 0
    for key, split_rec in split_pairs.items():
        aid, pair = str(key[0]), tuple(key[1])
        score = Counter()
        for node_id in data["by_album_pair"].get((aid, pair), []):
            node = nodes[node_id]
            rho = reliability.get(node_id, 0.0)
            if rho <= 0:
                continue
            # Hypergraph inference owns the final aggregation.  ``q`` is the
            # local candidate mass and ``rho`` is learned from hyperedge
            # incidence; no separate top-1 vote is used here.
            score[node.label] += node.q * rho
            node_usage += 1
        pred = max(score.items(), key=lambda kv: (kv[1], -kv[0]))[0] if score else None
        preds[(aid, pair)] = pred
        for gt in split_rec["edges"]:
            if isinstance(gt, int):
                total += 1
                correct += int(pred == gt)
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "preds": preds,
        "node_usage": node_usage,
    }


def _delta_against(base, current, split_pairs):
    fix = break_ = changed_pairs = 0
    for key, split_rec in split_pairs.items():
        aid, pair = str(key[0]), tuple(key[1])
        base_pred = base["preds"].get((aid, pair))
        cur_pred = current["preds"].get((aid, pair))
        if base_pred != cur_pred:
            changed_pairs += 1
        for gt in split_rec["edges"]:
            if not isinstance(gt, int):
                continue
            b_ok = base_pred == gt
            c_ok = cur_pred == gt
            fix += int((not b_ok) and c_ok)
            break_ += int(b_ok and (not c_ok))
    return {
        "fix_edges": fix,
        "break_edges": break_,
        "net_edges": fix - break_,
        "changed_pairs": changed_pairs,
    }


def _subset_metrics(base, current, data, split_pairs):
    nodes = data["nodes"]
    buckets = {
        "multi_photo": [],
        "single_photo": [],
        "uncertain_margin_le_0.20": [],
        "conflict_top1": [],
        "hypergraph_covered": [],
    }

    def pair_stats(aid, pair):
        ids = data["by_album_pair"].get((aid, pair), [])
        photos = {nodes[i].photo for i in ids}
        mass = Counter()
        top1 = set()
        same_label_max = 0
        for i in ids:
            node = nodes[i]
            mass[node.label] += node.q
            if node.rank == 0:
                top1.add(node.label)
        by_label = Counter()
        for i in ids:
            by_label[nodes[i].label] += 1
        same_label_max = max(by_label.values(), default=0)
        return len(photos), _margin_from_counter(mass), len(top1), same_label_max

    for key, split_rec in split_pairs.items():
        aid, pair = str(key[0]), tuple(key[1])
        n_photo, margin, n_top1, same_label_max = pair_stats(aid, pair)
        labels = []
        for gt in split_rec["edges"]:
            if isinstance(gt, int):
                labels.append(gt)
        if not labels:
            continue
        if n_photo >= 2:
            buckets["multi_photo"].append((aid, pair, labels))
        else:
            buckets["single_photo"].append((aid, pair, labels))
        if margin <= 0.20:
            buckets["uncertain_margin_le_0.20"].append((aid, pair, labels))
        if n_top1 > 1:
            buckets["conflict_top1"].append((aid, pair, labels))
        if same_label_max >= 3:
            buckets["hypergraph_covered"].append((aid, pair, labels))

    out = {}
    for name, rows in buckets.items():
        bc = cc = t = 0
        for aid, pair, labels in rows:
            bp = base["preds"].get((aid, pair))
            cp = current["preds"].get((aid, pair))
            for gt in labels:
                t += 1
                bc += int(bp == gt)
                cc += int(cp == gt)
        out[name] = {
            "n_edges": t,
            "base_acc": 100.0 * bc / t if t else 0.0,
            "current_acc": 100.0 * cc / t if t else 0.0,
            "delta_pt": 100.0 * (cc - bc) / t if t else 0.0,
        }
    return out


def _structure_stats(data):
    nodes = data["nodes"]
    n_pair_edges = 0
    n_same_label_edges = 0
    n_context_edges = 0
    n_triad_edges = 0
    order_hist = Counter()
    for ids in data["by_album_pair"].values():
        photos = {nodes[i].photo for i in ids}
        if len(ids) >= 3 and len(photos) >= 2:
            n_pair_edges += 1
            order_hist[len(ids)] += 1
    for ids in data["_index"]["same_pair_label"].values():
        photos = {nodes[i].photo for i in ids}
        if len(ids) >= 3 and len(photos) >= 2:
            n_same_label_edges += 1
            order_hist[len(ids)] += 1
    seen_ctx = set()
    for key, ids in data["_index"]["same_photo_person"].items():
        if len(ids) >= 3:
            seen_ctx.add(key)
            order_hist[len(ids)] += 1
    n_context_edges = len(seen_ctx)
    seen_tri = set()
    for key, groups in data["_index"]["triad_edges"].items():
        for ids in groups:
            sid = tuple(sorted(set(ids)))
            if len(sid) >= 3:
                seen_tri.add((key[0], key[1], sid))
                order_hist[len(sid)] += 1
    n_triad_edges = len(seen_tri)
    return {
        "candidate_nodes": len(nodes),
        "pair_hyperedges": n_pair_edges,
        "same_relation_hyperedges": n_same_label_edges,
        "context_hyperedges": n_context_edges,
        "triad_hyperedges": n_triad_edges,
        "order_hist": {str(k): v for k, v in sorted(order_hist.items())},
        "min_order": min(order_hist, default=0),
        "max_order": max(order_hist, default=0),
    }


def main(mode="top3"):
    t0 = time.time()
    graphs = load_photo_graphs()
    data = _build_nodes(graphs, mode=mode)
    data["_index"] = _prepare_index(data)
    pair_records = _records_by_pair(graphs)
    splits = _load_splits()
    train_ids = set(splits["train"])
    val_ids = set(splits["val"])
    test_ids = set(splits["test"])
    val_pairs = load_test_edges(val_ids)
    test_pairs = load_test_edges(test_ids)

    result = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42",
            "metric": "edge-level accuracy",
            "candidate_mode": mode,
            "reliability_target": "candidate label equals ground-truth relation",
        },
        "structure": _structure_stats(data),
        "validation": {},
        "test": {},
        "main_flow": {},
        "ablation_only": {},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
    }
    try:
        import sklearn
        result["environment"]["scikit_learn"] = sklearn.__version__
    except Exception:
        result["environment"]["scikit_learn"] = "unavailable"

    raw_val = _predict_mllm_top1(val_pairs)
    raw_test = _predict_mllm_top1(test_pairs)
    album_val = _predict_album_aggregate(pair_records, val_pairs, mode=mode)
    album_test = _predict_album_aggregate(pair_records, test_pairs, mode=mode)
    result["validation"]["album"] = {
        "accuracy": album_val["accuracy"],
        "correct": album_val["correct"],
        "total": album_val["total"],
    }
    result["test"]["album"] = {
        "accuracy": album_test["accuracy"],
        "correct": album_test["correct"],
        "total": album_test["total"],
    }

    models = {}
    for feature_set in ("base", "graph", "hypergraph"):
        Xtr, ytr, _ = _feature_matrix(data, feature_set, train_ids)
        Xva, yva, _ = _feature_matrix(data, feature_set, val_ids)
        clf, selected, grid = _fit_reliability(Xtr, ytr, Xva, yva)
        models[feature_set] = clf
        val_rho = _node_reliability_map(clf, data, feature_set, val_ids)
        test_rho = _node_reliability_map(clf, data, feature_set, test_ids)
        val_pred = _infer_from_hypergraph(data, val_rho, val_pairs)
        test_pred = _infer_from_hypergraph(data, test_rho, test_pairs)
        result["validation"][feature_set] = {
            "candidate_auc": selected["auc"],
            "candidate_ap": selected["ap"],
            "selected": selected,
            "accuracy": val_pred["accuracy"],
            "correct": val_pred["correct"],
            "total": val_pred["total"],
            "delta_vs_album": _delta_against(album_val, val_pred, val_pairs),
        }
        result["test"][feature_set] = {
            "accuracy": test_pred["accuracy"],
            "correct": test_pred["correct"],
            "total": test_pred["total"],
            "delta_vs_album": _delta_against(album_test, test_pred, test_pairs),
        }
        if feature_set == "hypergraph":
            result["test"][feature_set]["subsets"] = _subset_metrics(
                album_test, test_pred, data, test_pairs
            )
        result["validation"][feature_set]["grid"] = grid

    hg_val = result["validation"]["hypergraph"]
    hg_test = result["test"]["hypergraph"]
    result["main_flow"] = {
        "input": {
            "name": "independent MLLM top-1",
            "accuracy": raw_test["accuracy"],
            "correct": raw_test["correct"],
            "total": raw_test["total"],
        },
        "output": {
            "name": "candidate-coupled hypergraph inference",
            "accuracy": hg_test["accuracy"],
            "correct": hg_test["correct"],
            "total": hg_test["total"],
            "delta_pt": hg_test["accuracy"] - raw_test["accuracy"],
        },
        "validation": {
            "input_accuracy": raw_val["accuracy"],
            "output_accuracy": hg_val["accuracy"],
            "delta_pt": hg_val["accuracy"] - raw_val["accuracy"],
        },
        "description": (
            "Top-k candidates are represented as hypergraph evidence nodes; "
            "incident higher-order structures estimate node reliability, "
            "and reliability-weighted candidate mass produces the final label."
        ),
    }
    result["ablation_only"] = {
        "album_candidate_pooling": {
            "validation_accuracy": album_val["accuracy"],
            "test_accuracy": album_test["accuracy"],
            "note": "diagnostic reference, not a sequential main-path module",
        },
        "ordinary_graph_reliability": {
            "validation_accuracy": result["validation"]["graph"]["accuracy"],
            "test_accuracy": result["test"]["graph"]["accuracy"],
        },
        "local_reliability": {
            "validation_accuracy": result["validation"]["base"]["accuracy"],
            "test_accuracy": result["test"]["base"]["accuracy"],
        },
    }

    result["runtime_sec"] = round(time.time() - t0, 1)
    out_dir = settings.ensure_outputs("phase10")
    out_path = out_dir / f"candidate_hypergraph_reliability_{mode}.json"
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    compact = {
        "protocol": result["protocol"],
        "structure": result["structure"],
        "validation": {
            k: {kk: vv for kk, vv in v.items() if kk != "grid"}
            for k, v in result["validation"].items()
        },
        "test": result["test"],
        "runtime_sec": result["runtime_sec"],
        "out": str(out_path),
        "main_flow": result["main_flow"],
        "ablation_only": result["ablation_only"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="top3", choices=("top3", "top1"))
    args = parser.parse_args()
    main(mode=args.mode)
