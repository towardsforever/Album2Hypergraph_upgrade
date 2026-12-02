"""Oracle-free structural constraint for GoH candidate reranking.

The constraint uses only the retrieved hyperedges for one query.  It rewards
candidate distributions that remain stable under leave-one-hyperedge-out
perturbations and are supported by diverse overlapping hyperedges.  It never
reads ground-truth labels and never creates a label outside the candidate set.
"""
from __future__ import annotations

from collections import Counter
from math import sqrt


def _norm(dist):
    vals = {}
    for key, value in (dist or {}).items():
        try:
            vals[int(key)] = max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    total = sum(vals.values())
    return {k: v / total for k, v in vals.items()} if total else {}


def _cosine(a, b):
    keys = set(a) | set(b)
    den = sqrt(sum(a.get(k, 0.0) ** 2 for k in keys) *
               sum(b.get(k, 0.0) ** 2 for k in keys))
    return sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys) / den if den else 0.0


def _edge_dist(edge, pair_key=None):
    target = edge.get("target_evidence") or {}
    dist = target.get("distribution")
    if dist:
        return _norm(dist)
    if pair_key:
        wanted = tuple(sorted(str(x) for x in pair_key))
        for item in edge.get("pair_evidence", []):
            if tuple(sorted(str(x) for x in item.get("pair", []))) == wanted:
                return _norm(item.get("distribution"))
    return _norm(edge.get("relation_distribution"))


def structural_profile(candidate_labels, hyperedges, pair_key=None, max_support=8,
                       incidence_threshold=0.15):
    """Return bounded candidate scores and diagnostics from GoH topology."""
    candidates = sorted({int(x) for x in (candidate_labels or [])})
    edges = [e for e in (hyperedges or []) if _edge_dist(e, pair_key)]
    edges = sorted(edges, key=lambda e: (
        -float(e.get("query_score", e.get("group_score", e.get("weight", 0.0))) or 0.0),
        -int(e.get("order", len(e.get("photos", []))) or 0),
        str(e.get("hyperedge_id", "")),
    ))[:max(1, int(max_support))]
    if not candidates or not edges:
        return {"scores": {}, "features": {}, "used_hyperedges": []}
    dists = [_edge_dist(e, pair_key) for e in edges]
    weights = []
    for edge in edges:
        q = max(0.0, float(edge.get("query_score", edge.get("group_score", edge.get("weight", 0.0))) or 0.0))
        coherence = max(0.0, min(1.0, float(edge.get("evidence_coherence", 0.0) or 0.0)))
        conflict = max(0.0, min(1.0, float(edge.get("conflict_rate", 0.0) or 0.0)))
        weights.append(max(1e-6, q * (0.5 + 0.5 * coherence) * (1.0 - 0.5 * conflict)))
    total = sum(weights)
    aggregate = {c: sum(w * d.get(c, 0.0) for w, d in zip(weights, dists)) / total for c in candidates}
    # MLLM/GoH distributions are often dense. Non-zero incidence is therefore
    # uninformative; count only meaningful mass above a fixed threshold.
    support = {c: sum(d.get(c, 0.0) >= float(incidence_threshold) for d in dists) / len(dists)
               for c in candidates}
    stability = {}
    for c in candidates:
        loo = []
        for i in range(len(dists)):
            keep = [j for j in range(len(dists)) if j != i]
            if not keep:
                continue
            z = sum(weights[j] for j in keep)
            dist = {k: sum(weights[j] * dists[j].get(k, 0.0) for j in keep) / z
                    for k in candidates}
            loo.append(_cosine(aggregate, dist))
        stability[c] = sum(loo) / len(loo) if loo else 0.5
    # Build a proper structural distribution. A previous additive score was
    # positive for every candidate and therefore rarely changed the ranking.
    # Here the relative mass is explicit; single-edge stability is neutral.
    scores = {c: max(0.0, 0.50 * aggregate[c] + 0.25 * support[c]
                     + 0.25 * (stability[c] if len(dists) > 1 else 0.5))
              for c in candidates}
    z = sum(scores.values()) or 1.0
    scores = {c: v / z for c, v in scores.items()}
    return {"scores": scores,
            "features": {"aggregate": aggregate, "support": support, "stability": stability,
                         "n_edges": len(edges), "incidence_threshold": float(incidence_threshold)},
            "used_hyperedges": [e.get("hyperedge_id") for e in edges],
            "candidate_closed": True}


def rerank(base_scores, candidate_labels, profile, weight=0.12, margin_gate=0.10):
    """Blend structural and GoH distributions when structurally discriminative."""
    candidates = {int(x) for x in (candidate_labels or [])}
    scores = {int(k): float(v) for k, v in (base_scores or {}).items() if int(k) in candidates}
    support = {int(k): float(v) for k, v in (profile.get("scores") or {}).items() if int(k) in candidates}
    if not scores or not support:
        return max(scores, key=scores.get) if scores else None, scores, {"applied": False}
    vals = sorted(support.values(), reverse=True)
    margin = vals[0] - vals[1] if len(vals) > 1 else vals[0]
    applied = margin >= float(margin_gate)
    if applied:
        # Convex blending makes the constraint contrastive: increasing one
        # candidate necessarily decreases the relative weight of others.
        base_z = sum(max(0.0, v) for v in scores.values()) or 1.0
        base = {k: max(0.0, v) / base_z for k, v in scores.items()}
        struct_z = sum(max(0.0, v) for v in support.values()) or 1.0
        structural = {k: max(0.0, support.get(k, 0.0)) / struct_z for k in candidates}
        alpha = max(0.0, min(0.35, float(weight)))
        scores = {k: (1.0 - alpha) * base.get(k, 0.0) + alpha * structural.get(k, 0.0)
                  for k in candidates}
    pred = max(scores, key=lambda k: (scores[k], -k))
    return pred, scores, {"applied": applied, "structural_margin": margin,
                          "candidate_closed": True, "profile": profile}


def top1_consensus_profile(candidate_labels, hyperedges, pair_key=None, max_support=8,
                           min_top1_mass=0.25):
    """Discrete GoH constraint based on independent hyperedge top predictions."""
    candidates = {int(x) for x in (candidate_labels or [])}
    edges = []
    for edge in hyperedges or []:
        dist = _edge_dist(edge, pair_key)
        if not dist:
            continue
        ranked = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
        if ranked and ranked[0][1] >= float(min_top1_mass):
            edges.append((edge, ranked))
    edges = sorted(edges, key=lambda x: -float(x[0].get("query_score", x[0].get("group_score", x[0].get("weight", 0.0))) or 0.0))[:max(1, int(max_support))]
    if not candidates or not edges:
        return {"scores": {}, "features": {}, "used_hyperedges": []}
    channels = {}
    votes = Counter()
    conflict_votes = Counter()
    for edge, ranked in edges:
        photos = tuple(sorted(str(x) for x in edge.get("photos", [])))
        persons = tuple(sorted(str(x) for x in edge.get("shared_persons", edge.get("core_persons", []))))
        channel = (photos[:2], persons[:2])
        label, mass = ranked[0]
        if label in candidates:
            channels.setdefault(channel, (label, mass, edge.get("hyperedge_id")))
        for label, value in ranked[:2]:
            if label in candidates and (edge.get("type") == "conflict" or edge.get("target_conflict")):
                conflict_votes[label] += value
    for label, mass, _ in channels.values():
        votes[label] += 1.0
    n = max(1, len(channels))
    scores = {label: min(1.0, votes[label] / n) for label in candidates}
    max_conf = max(conflict_votes.values(), default=0.0) or 1.0
    conflict = {label: conflict_votes[label] / max_conf for label in candidates}
    for label in scores:
        scores[label] = max(0.0, scores[label] - 0.25 * conflict[label])
    return {"scores": scores,
            "features": {"top1_votes": dict(votes), "n_channels": len(channels),
                         "conflict": conflict, "min_top1_mass": float(min_top1_mass)},
            "used_hyperedges": [e.get("hyperedge_id") for e, _ in edges],
            "candidate_closed": True}
