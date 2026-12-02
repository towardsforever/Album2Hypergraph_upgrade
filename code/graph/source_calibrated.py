"""Source-calibrated, candidate-closed hyperedge reranking."""
from __future__ import annotations

from collections import defaultdict
from math import log


def _norm(dist):
    out = {}
    for k, v in (dist or {}).items():
        try:
            out[int(k)] = max(0.0, float(v))
        except (TypeError, ValueError):
            continue
    z = sum(out.values())
    return {k: v / z for k, v in out.items()} if z else {}


def _edge_dist(edge, pair_key=None):
    target = edge.get("target_evidence") or {}
    dist = target.get("distribution") or edge.get("relation_distribution")
    if dist:
        return _norm(dist)
    wanted = tuple(sorted(str(x) for x in (pair_key or ())))
    for item in edge.get("pair_evidence", []):
        if tuple(sorted(str(x) for x in item.get("pair", []))) == wanted:
            return _norm(item.get("distribution"))
    return {}


def _group_id(edge):
    # Core persons define a provenance family; photo membership is retained in
    # the edge but does not create artificial independent votes.
    core = edge.get("core_persons") or edge.get("shared_persons") or []
    return tuple(sorted(str(x) for x in core))


def _overlap(edge):
    photos = {str(x) for x in edge.get("photos", [])}
    persons = set(str(x) for x in (edge.get("core_persons") or edge.get("shared_persons") or []))
    return photos, persons


def _jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def build_source_profile(candidate_labels, hyperedges, pair_key=None,
                         max_groups=8, min_mass=0.20,
                         photo_overlap_gate=0.50, person_overlap_gate=0.60,
                         context_evidence=None):
    candidates = {int(x) for x in (candidate_labels or [])}
    groups = defaultdict(list)
    raw_context_support = defaultdict(int)
    raw_context_mass = defaultdict(float)
    for edge in hyperedges or []:
        dist = _edge_dist(edge, pair_key)
        if not dist:
            continue
        gid = _group_id(edge)
        if not gid:
            continue
        groups[gid].append((edge, dist))
    # Context evidence is an independent view only when it comes from a
    # different related pair; it is never allowed to create labels outside the
    # current candidate set.
    for item in context_evidence or []:
        dist = _norm(item.get("distribution") or {})
        if not dist:
            continue
        gid = ("context", tuple(sorted(str(x) for x in item.get("source_pair", []))))
        for label, value in dist.items():
            if label in candidates and value >= float(min_mass):
                raw_context_support[label] += 1
                raw_context_mass[label] += float(item.get("quality", 0.0) or 0.0) * value
        groups[gid].append(({"evidence_quality": item.get("quality", 0.0),
                             "photos": [], "core_persons": item.get("shared_persons", []),
                             "view_type": "shared_person_context"}, dist))

    # Merge nested/overlapping hyperedges before counting source groups. This
    # prevents different subsets of the same photo/person evidence from being
    # mistaken for independent support.
    keys = list(groups)
    parent = list(range(len(keys)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    reps = []
    for i, gid in enumerate(keys):
        e = groups[gid][0][0]
        reps.append(_overlap(e))
        for j in range(i):
            if (_jaccard(reps[i][0], reps[j][0]) >= float(photo_overlap_gate)
                    or _jaccard(reps[i][1], reps[j][1]) >= float(person_overlap_gate)):
                union(i, j)
    merged = defaultdict(list)
    for i, gid in enumerate(keys):
        merged[find(i)].extend(groups[gid])
    groups = {("cluster", root): items for root, items in merged.items()}
    ranked = sorted(groups.items(), key=lambda item: max(
        float(e.get("evidence_quality", e.get("query_score", e.get("group_score", 0.0))) or 0.0)
        for e, _ in item[1]), reverse=True)[:max(1, int(max_groups))]
    source_dists = []
    for gid, items in ranked:
        mass = defaultdict(float)
        weights = 0.0
        for edge, dist in items:
            quality = float(edge.get("evidence_quality", edge.get("query_score", edge.get("group_score", 0.0))) or 0.0)
            conflict = 1.0 if edge.get("type") == "conflict" or edge.get("target_conflict") else 0.0
            quality *= (1.0 - 0.5 * conflict)
            for label, value in dist.items():
                if label in candidates and value >= float(min_mass):
                    mass[label] += max(quality, 1e-6) * value
            weights += max(quality, 1e-6)
        dist = _norm(mass)
        if dist:
            source_dists.append((gid, dist))
    scores = {c: 0.0 for c in candidates}
    for _, dist in source_dists:
        for c in candidates:
            scores[c] += dist.get(c, 0.0)
    z = sum(scores.values()) or 1.0
    scores = {c: v / z for c, v in scores.items()}
    context_z = sum(raw_context_mass.values()) or 1.0
    context_scores = {c: raw_context_mass[c] / context_z for c in candidates}
    stability = {}
    for c in candidates:
        votes = [d.get(c, 0.0) for _, d in source_dists]
        if len(votes) <= 1:
            stability[c] = 0.0
            continue
        full = sum(votes) / len(votes)
        leave = []
        for i in range(len(votes)):
            rest = votes[:i] + votes[i + 1:]
            leave.append(sum(rest) / len(rest))
        stability[c] = max(0.0, 1.0 - (max(leave) - min(leave))) if leave else full
    context_support = dict(raw_context_support)
    return {"scores": scores, "context_scores": context_scores, "stability": stability,
            "features": {"n_source_groups": len(source_dists),
                          "group_sizes": [len(groups[g]) for g, _ in ranked],
                          "context_support": context_support},
            "candidate_closed": True}


def rerank(base_scores, candidate_labels, profile, weight=0.10,
           base_margin_gate=0.15, min_groups=2, stability_gate=0.70,
           min_context_support=2, context_only=False):
    candidates = {int(x) for x in (candidate_labels or [])}
    base = _norm({k: v for k, v in (base_scores or {}).items() if int(k) in candidates})
    source_key = "context_scores" if context_only else "scores"
    struct = {int(k): float(v) for k, v in (profile.get(source_key) or {}).items() if int(k) in candidates}
    stability = profile.get("stability") or {}
    eligible = {c for c in candidates if stability.get(c, 0.0) >= float(stability_gate)}
    context_support = profile.get("features", {}).get("context_support", {})
    if context_only:
        eligible = {c for c in eligible if context_support.get(c, 0) >= int(min_context_support)}
    elif context_support:
        eligible = {c for c in eligible if context_support.get(c, 0) >= int(min_context_support)}
    ranked = sorted(base.values(), reverse=True)
    margin = ranked[0] - ranked[1] if len(ranked) > 1 else (ranked[0] if ranked else 0.0)
    applied = len(eligible) > 0 and profile.get("features", {}).get("n_source_groups", 0) >= int(min_groups) and margin <= float(base_margin_gate)
    alpha = max(0.0, min(0.20, float(weight))) if applied else 0.0
    eps = 1e-6
    scores = {c: base.get(c, 0.0) for c in candidates}
    if applied:
        for c in candidates:
            scores[c] += alpha * stability.get(c, 0.0) * log((struct.get(c, eps) + eps) / (base.get(c, eps) + eps))
        scores = {c: max(0.0, v) for c, v in scores.items()}
    pred = max(scores, key=lambda c: (scores[c], -c)) if scores else None
    return pred, scores, {"applied": applied, "eligible": sorted(eligible),
                          "base_margin": margin, "candidate_closed": True,
                          "profile": profile}
