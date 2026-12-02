"""Single hypergraph-based relation predictor."""

import csv
import sys
from collections import Counter
from math import log1p
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA

_CONFUSION_PAIRS = None
HYPEREDGE_MIX = 0.0


def _normalize(dist):
    total = sum(float(v) for v in dist.values())
    if total <= 0:
        return {}
    return {int(k): float(v) / total for k, v in dist.items()}


def _load_confusion_pairs():
    global _CONFUSION_PAIRS
    if _CONFUSION_PAIRS is None:
        _CONFUSION_PAIRS = set()
        path = settings.OUTPUTS_DIR / "phase2" / "h3_confusion_pairs.csv"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    _CONFUSION_PAIRS.add(
                        tuple(sorted((row["relation_a"], row["relation_b"])))
                    )
    return _CONFUSION_PAIRS


def _hyperedge_scores(pkg):
    """Aggregate query-selected multi-photo evidence hyperedges.

    The previous version only averaged the target distributions of all
    hyperedges, which made the hypergraph branch nearly identical to the
    album evidence branch.  Here we use the query-selected hypergraph view,
    keep direct support and conflict evidence separate, and let conflicts
    subtract from the final structural prior.
    """
    view = pkg.get("hypergraph_view") or {}
    selected = view.get("selected_hyperedges") or pkg.get("hyperedges") or []
    support = Counter()
    conflict = Counter()
    used = 0

    for he in selected:
        if he.get("order", 0) < 3:
            continue
        target = he.get("target_evidence") or {}
        dist = _normalize(target.get("distribution") or {})
        if not dist:
            continue

        # Use the provenance-calibrated quality for aggregation as well as
        # retrieval.  Falling back keeps legacy cached hyperedges compatible.
        weight = max(float(he.get(
            "evidence_quality",
            he.get("query_score", he.get("weight", 0.0)),
        )), 0.05)
        weight *= log1p(max(int(he.get("order", 0)), 1))
        if he.get("type") == "conflict" or he.get("target_conflict"):
            for label, score in dist.items():
                conflict[label] += weight * score
        else:
            for label, score in dist.items():
                support[label] += weight * score
        used += 1

    if not support and not conflict:
        return {}, 0

    scores = {}
    labels = set(support) | set(conflict)
    for label in labels:
        scores[label] = max(0.0, support.get(label, 0.0) - 0.55 * conflict.get(label, 0.0))

    total = sum(scores.values())
    if total <= 0:
        return {}, used
    return {label: value / total for label, value in scores.items()}, used


class HypergraphAgent:
    name = "hypergraph"

    def evaluate(self, pkg):
        ev = pkg.get("evidence") or {}
        dist = _normalize(ev.get("distribution") or {})
        hyper_scores, n_hyperedges = _hyperedge_scores(pkg)
        mix = float(pkg.get("hyperedge_mix", HYPEREDGE_MIX))
        scores = dict(dist)
        correction_trace = None
        if pkg.get("goh_evidence_mode") == "balanced_profile" and "goh_correction_mode" not in pkg:
            pkg = {**pkg, "goh_correction_mode": "balanced_profile"}
        if scores and hyper_scores and mix > 0:
            labels = set(scores) | set(hyper_scores)
            scores = {
                label: (1.0 - mix) * scores.get(label, 0.0)
                + mix * hyper_scores.get(label, 0.0)
                for label in labels
            }
        if pkg.get("typed_motif_mode") == "candidate_rerank" and "goh_correction_mode" not in pkg:
            pkg = {**pkg, "goh_correction_mode": "typed_motif"}
        if pkg.get("goh_structural_mode") and "goh_correction_mode" not in pkg:
            pkg = {**pkg, "goh_correction_mode": pkg["goh_structural_mode"]}
        if pkg.get("goh_correction_mode") and scores:
            from graph.goh_correction import apply_correction
            scores, correction_trace = apply_correction(pkg, scores)
        flags = list(ev.get("flags") or [])
        if len(scores) >= 2:
            top2 = sorted(scores, key=lambda k: -scores[k])[:2]
            names = tuple(sorted((LABEL_TO_STR_PIPA[t] for t in top2)))
            if names in _load_confusion_pairs():
                flags.append("confusion_pair")
        if not scores:
            flags.append("no_evidence")
        total = sum(scores.values())
        if total:
            scores = {k: v / total for k, v in scores.items()}
        return {
            "agent": self.name,
            "scores": scores,
            "flags": flags,
            "trace": {
                "top": sorted(scores.items(), key=lambda kv: -kv[1])[:3],
                "n_higher_order_evidence": n_hyperedges,
                "hyperedge_mix": mix if hyper_scores else 0.0,
                "cross_conf": float(ev.get("cross_conf", 0.0)),
                "consistency": float(ev.get("consistency", 0.0)),
                "correction": correction_trace,
            },
        }
