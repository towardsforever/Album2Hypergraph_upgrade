"""Candidate-closed evidence profile for GoH queries.

This module turns the GoH memory into auditable, bounded features.  It does
not invent labels: every returned score is restricted to the MLLM candidate
set.  The four signals are deliberately separated so downstream higher-order
constraints can consume them without re-mining the memory:

* direct: the target pair's cross-photo distribution;
* incidence: independent hyperedges supporting each candidate;
* coherence: agreement of support distributions across photos/hyperedges;
* conflict: contradiction mass, used only as a bounded penalty.
"""

from collections import Counter
from math import log1p


def _norm(dist):
    vals = {}
    for key, value in (dist or {}).items():
        try:
            vals[int(key)] = max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    total = sum(vals.values())
    return {key: value / total for key, value in vals.items()} if total else {}


def _cosine(left, right):
    keys = set(left) | set(right)
    if not keys:
        return 0.0
    dot = sum(left.get(k, 0.0) * right.get(k, 0.0) for k in keys)
    nl = sum(v * v for v in left.values()) ** 0.5
    nr = sum(v * v for v in right.values()) ** 0.5
    return dot / (nl * nr) if nl and nr else 0.0


def _target_dist(he, pair_key):
    target = he.get("target_evidence") or {}
    if target:
        return _norm(target.get("distribution"))
    pair_key = tuple(sorted(str(x) for x in pair_key))
    for item in he.get("pair_evidence", []):
        if tuple(sorted(str(x) for x in item.get("pair", []))) == pair_key:
            return _norm(item.get("distribution"))
    return _norm(he.get("relation_distribution"))


def build_evidence_profile(candidate_labels, direct_distribution,
                           hyperedges=None, pair_key=None,
                           max_support=8, conflict_penalty=0.30):
    """Build bounded GoH features and scores for one queried pair.

    ``candidate_labels`` is authoritative.  Hyperedges are ranked by their
    stored query score/weight, then capped to avoid evidence-count overfit.
    Incidence is distinct-hyperedge support, while coherence discounts weak or
    contradictory groups.  The returned ``scores`` are unnormalised gains;
    callers may blend them with the original MLLM/GoH distribution.
    """
    labels = sorted({int(x) for x in (candidate_labels or [])})
    direct = _norm(direct_distribution)
    if not labels:
        return {"scores": {}, "features": {}, "used_hyperedges": []}
    edges = sorted(list(hyperedges or []), key=lambda he: (
        -float(he.get("query_score", he.get("group_score", he.get("weight", 0.0))) or 0.0),
        -int(he.get("order", len(he.get("photos", []))) or 0),
        str(he.get("hyperedge_id", "")),
    ))[:max(0, int(max_support))]

    support = Counter()
    conflict = Counter()
    incidence = Counter()
    support_dists = []
    used = []
    for he in edges:
        dist = _target_dist(he, pair_key or ())
        if not dist:
            continue
        q = max(0.0, float(he.get("query_score", he.get("group_score", he.get("weight", 0.0))) or 0.0))
        order = int(he.get("order", len(he.get("photos", []))) or 1)
        coherence = max(0.0, min(1.0, float(he.get("evidence_coherence", 0.0) or 0.0)))
        conflict_rate = max(0.0, min(1.0, float(he.get("conflict_rate", 0.0) or 0.0)))
        is_conflict = he.get("type") == "conflict" or he.get("target_conflict")
        weight = q * (0.5 + 0.5 * coherence) * (0.75 + 0.25 * min(1.0, log1p(max(order, 1)) / log1p(12)))
        if is_conflict:
            for label in labels:
                conflict[label] += weight * dist.get(label, 0.0)
        else:
            for label in labels:
                value = weight * dist.get(label, 0.0) * (1.0 - conflict_rate)
                support[label] += value
                if dist.get(label, 0.0) > 0.0:
                    incidence[label] += 1
            support_dists.append(dist)
        used.append(he.get("hyperedge_id"))

    n_support = max(1, sum(1 for he in edges if he.get("type") != "conflict"))
    incidence_feature = {label: incidence[label] / n_support for label in labels}
    coherence_feature = {}
    for label in labels:
        vals = [dist.get(label, 0.0) for dist in support_dists]
        if not vals:
            coherence_feature[label] = 0.0
        else:
            mean = sum(vals) / len(vals)
            coherence_feature[label] = mean * (sum(v > 0 for v in vals) / len(vals))
    max_conflict = max(conflict.values(), default=0.0) or 1.0
    conflict_feature = {label: conflict[label] / max_conflict for label in labels}

    # Bounded structural gain. Direct evidence remains the anchor; all GoH
    # additions are at most 0.25 per candidate before caller blending.
    scores = {}
    for label in labels:
        structural = (0.55 * incidence_feature[label]
                      + 0.45 * coherence_feature[label])
        scores[label] = max(0.0, direct.get(label, 0.0)
                            + 0.25 * structural
                            - conflict_penalty * 0.10 * conflict_feature[label])
    return {
        "scores": scores,
        "features": {
            "direct": {label: direct.get(label, 0.0) for label in labels},
            "incidence": incidence_feature,
            "coherence": coherence_feature,
            "conflict": conflict_feature,
        },
        "used_hyperedges": used,
        "candidate_closed": True,
        "max_support": int(max_support),
    }
