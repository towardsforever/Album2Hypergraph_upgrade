"""Shared PIPA data-processing helpers.

This module centralizes the dataset-facing utilities that were previously
duplicated across phase-1/phase-2 scripts and graph/model code:
loading JSONL edges, loading GT labels, grouping by pair, confidence mapping,
and majority / weighted voting.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from config import settings
from config.label_maps import CONFIDENCE_WEIGHTS, STR_TO_LABEL_PIPA

CONF_PATCH = {"": 0, "Moderate": 2}

__all__ = [
    "conf_weight", "load_edges", "load_gt_labels",
    "pair_key", "group_pairs", "edge_correct",
    "n_photos", "pair_gt", "weighted_vote",
]


def conf_weight(conf):
    """Map verbal confidence to an integer weight."""
    return CONFIDENCE_WEIGHTS.get(conf, CONF_PATCH.get(conf, 0))


def load_edges(jsonl_path=None):
    """Load the PIPA JSONL edge file into a lightweight dict list."""
    path = Path(jsonl_path or settings.PIPA_JSONL)
    edges = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pl = d.get("pseudo_labels") or []
            top = pl[0] if pl else {}
            rel = top.get("relation")
            p1 = str(d["person1_id"])
            p2 = str(d["person2_id"])
            edges.append({
                "album": str(d["album_id"]),
                "photo": str(d["photo_id"]),
                "p1": p1,
                "p2": p2,
                "rel": rel,
                "conf": top.get("confidence", ""),
                "gt": d.get("ground_truth"),
                "mappable": rel in STR_TO_LABEL_PIPA and isinstance(d.get("ground_truth"), int),
            })
    return edges


def load_gt_labels(label_path=None):
    """Load pair-level GT labels from the official train label text file."""
    path = Path(label_path or settings.PIPA_GT_FILE)
    gt_labels = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 12:
                gt_labels[(parts[0], parts[9], parts[10])] = int(parts[11])
    return gt_labels


def pair_key(edge):
    return (edge["album"], min(edge["p1"], edge["p2"]), max(edge["p1"], edge["p2"]))


def group_pairs(edges):
    pairs = defaultdict(list)
    for e in edges:
        pairs[pair_key(e)].append(e)
    return dict(pairs)


def edge_correct(edge):
    return edge["mappable"] and STR_TO_LABEL_PIPA[edge["rel"]] == edge["gt"]


def n_photos(es):
    return len({e["photo"] for e in es})


def pair_gt(es):
    c = Counter(e["gt"] for e in es if isinstance(e["gt"], int))
    if not c:
        return None
    return max(c.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def weighted_vote(es):
    score = Counter()
    for e in es:
        if e["mappable"]:
            score[STR_TO_LABEL_PIPA[e["rel"]]] += conf_weight(e["conf"])
    if not score:
        return None
    return max(score.items(), key=lambda kv: (kv[1], -kv[0]))[0]
