"""Shared relation-classification feature helpers.

This module holds the reusable feature engineering bits for the PISC reranker
family: loading JSONL edges, photo-wise splits, confidence-weighted candidate
features, keyword selection, and evaluation utilities.
"""

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from config import settings

CLASSES = ["friends", "family-members", "couple", "professional",
           "commercial", "no-relationship"]
CID = {c: i for i, c in enumerate(CLASSES)}
SEED = 42

CONF_W = {"High": 3.0, "Moderately High": 2.0, "Medium": 1.0,
          "Moderately Low": 0.5, "Low": 0.5, "Moderate": 1.0, "Very Low": 0.25}

__all__ = [
    "CLASSES", "CID", "SEED", "CONF_W",
    "load", "split_photos", "bbox_feats", "tok",
    "select_keywords", "photo_context", "build_features",
    "evaluate", "full_proba",
]


def load(jsonl_path=None):
    edges = []
    path = Path(jsonl_path or settings.PISC_JSONL)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pl = d.get("pseudo_labels") or []
            edges.append({
                "photo": str(d["photo_id"]),
                "pair": tuple(sorted((str(d["person1_id"]), str(d["person2_id"])))),
                "gt": d.get("ground_truth"),
                "cands": [(x.get("relation"), x.get("confidence", ""),
                           x.get("reason", "")) for x in pl[:3]],
                "bbox1": d.get("face1_bbox"),
                "bbox2": d.get("face2_bbox"),
            })
    return edges


def split_photos(photo_ids):
    ids = sorted(photo_ids)
    rng = random.Random(SEED)
    rng.shuffle(ids)
    n = len(ids)
    return (set(ids[:int(n * 0.6)]), set(ids[int(n * 0.6):int(n * 0.75)]),
            set(ids[int(n * 0.75):]))


def bbox_feats(b1, b2):
    if not b1 or not b2:
        return [0.0, 0.0, 0.0]
    c1 = (b1[0] + b1[2] / 2, b1[1] + b1[3] / 2)
    c2 = (b2[0] + b2[2] / 2, b2[1] + b2[3] / 2)
    s1 = math.sqrt(b1[2] * b1[3])
    s2 = math.sqrt(b2[2] * b2[3])
    scale = max((s1 + s2) / 2, 1e-6)
    return [math.hypot(c1[0] - c2[0], c1[1] - c2[1]) / scale,
            min(s1, s2) / max(s1, s2),
            abs(c1[1] - c2[1]) / scale]


def tok(s):
    return [w for w in re.findall(r"[a-z][a-z\-']+", s.lower()) if len(w) > 3]


def select_keywords(train_edges, top_k=8):
    """Pick words most enriched in each class's reasons, train split only."""
    by_cls = defaultdict(Counter)
    n_cls = Counter()
    for e in train_edges:
        if e["gt"] not in CID or not e["cands"]:
            continue
        n_cls[e["gt"]] += 1
        by_cls[e["gt"]].update(set(tok(" ".join(c[2] for c in e["cands"]))))
    vocab = set()
    total = sum(n_cls.values())
    for c in CLASSES:
        scores = []
        for w, n in by_cls[c].items():
            if n < 8:
                continue
            in_rate = n / max(n_cls[c], 1)
            out_n = sum(by_cls[o][w] for o in CLASSES if o != c)
            out_rate = out_n / max(total - n_cls[c], 1)
            scores.append(((in_rate + 1e-3) / (out_rate + 1e-3), w))
        scores.sort(reverse=True)
        vocab.update(w for _, w in scores[:top_k])
    return sorted(vocab)


def photo_context(edges):
    """Per photo: [n_pairs/10, top-1 label distribution over all pairs]."""
    by_photo = defaultdict(list)
    for e in edges:
        if e["cands"]:
            by_photo[e["photo"]].append(e["cands"][0][0])
    ctx = {}
    for p, tops in by_photo.items():
        c = Counter(tops)
        n = len(tops)
        ctx[p] = [n / 10.0] + [c.get(cls, 0) / n for cls in CLASSES]
    return ctx


def build_features(edges, vocab, photo_ctx):
    X, y, groups = [], [], []
    for e in edges:
        if e["gt"] not in CID or not e["cands"]:
            continue
        feat = []
        for c in CLASSES:
            rank, conf = 0, 0.0
            for r, (rel, cf, _) in enumerate(e["cands"]):
                if rel == c:
                    rank, conf = r + 1, CONF_W.get(cf, 0.5)
                    break
            feat += [rank, conf]
        feat += bbox_feats(e["bbox1"], e["bbox2"])
        feat += photo_ctx[e["photo"]]
        words = set(tok(" ".join(c[2] for c in e["cands"])))
        feat += [1.0 if w in words else 0.0 for w in vocab]
        X.append(feat)
        y.append(CID[e["gt"]])
        groups.append(e["photo"])
    return np.array(X, dtype=np.float32), np.array(y), groups


def evaluate(y_true, y_pred):
    n = len(y_true)
    micro = float(np.mean(np.array(y_true) == np.array(y_pred)))
    per = {}
    for c, i in CID.items():
        mask = np.array(y_true) == i
        per[c] = {"n": int(mask.sum()),
                  "acc": float(np.mean(np.array(y_pred)[mask] == i)) if mask.sum() else None}
    macro = float(np.mean([v["acc"] for v in per.values() if v["acc"] is not None]))
    return micro, macro, per


def full_proba(clf, X):
    """Align predict_proba output to the full 6-class space."""
    p = clf.predict_proba(X)
    if p.shape[1] == len(CLASSES):
        return p
    full = np.zeros((p.shape[0], len(CLASSES)), dtype=p.dtype)
    full[:, clf.classes_] = p
    return full
