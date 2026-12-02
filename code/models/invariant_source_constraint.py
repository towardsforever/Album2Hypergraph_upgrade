"""Label-agnostic, candidate-closed GoH source consistency constraint.

Each source predicts the queried relation from a photo subset. Other pair
labels are never interpreted as a transitive composition rule.
"""
from __future__ import annotations

from collections import defaultdict
from math import exp, log


def norm(values, candidates=None):
    clean = {int(k): max(0.0, float(v)) for k, v in (values or {}).items()
             if candidates is None or int(k) in candidates}
    z = sum(clean.values())
    return {k: v / z for k, v in clean.items()} if z else {}


def _target_dist(edge, pair):
    target = edge.get("target_evidence") or {}
    if target.get("distribution"):
        return norm(target["distribution"])
    wanted = tuple(sorted(str(x) for x in pair))
    for item in edge.get("pair_evidence") or []:
        if tuple(sorted(str(x) for x in item.get("pair") or [])) == wanted:
            return norm(item.get("distribution"))
    return {}


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


def build_profile(candidate_labels, hyperedges, pair, overlap=0.5,
                  max_sources=8, aggregation="arithmetic", conflict_penalty=0.25):
    candidates = set(int(x) for x in candidate_labels)
    unique = {}
    for edge in hyperedges or []:
        dist = norm(_target_dist(edge, pair), candidates)
        if not dist:
            continue
        photos = frozenset(str(x) for x in edge.get("photos") or [])
        signature = photos or frozenset([str(edge.get("hyperedge_id"))])
        quality = float(edge.get("evidence_quality", edge.get("query_score", 0.5)) or 0.5)
        identity = (signature, bool(edge.get("type") == "conflict" or edge.get("target_conflict")))
        if identity not in unique or quality > unique[identity][0]:
            unique[identity] = (quality, edge, dist, photos)
    items = list(unique.values())
    parent = list(range(len(items)))
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(items)):
        for j in range(i):
            if _jaccard(items[i][3], items[j][3]) >= overlap:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[find(i)].append(item)
    sources = []
    for group in groups.values():
        # Nested subsets must not gain confidence by being counted repeatedly.
        quality, edge, dist, photos = max(group, key=lambda x: (x[0], len(x[3])))
        sources.append({"dist": dist, "quality": quality,
                        "hyperedge_ids": sorted(str(x[1].get("hyperedge_id")) for x in group),
                        "photos": sorted(set().union(*(x[3] for x in group))),
                        "is_conflict": bool(edge.get("type") == "conflict" or edge.get("target_conflict"))})
    sources.sort(key=lambda s: -s["quality"])
    sources = sources[:max_sources]

    def aggregate(subset):
        if not subset:
            return {}
        weights = [max(1e-6, s["quality"]) for s in subset]
        if aggregation == "geometric":
            logits = {c: sum(w * log(s["dist"].get(c, 1e-6) + 1e-6)
                             for w, s in zip(weights, subset)) / sum(weights)
                      for c in candidates}
            peak = max(logits.values())
            return norm({c: exp(v - peak) for c, v in logits.items()})
        return norm({c: sum(w * s["dist"].get(c, 0.0)
                            for w, s in zip(weights, subset)) / sum(weights)
                     for c in candidates})

    full = aggregate(sources)
    loo = [aggregate(sources[:i] + sources[i + 1:]) for i in range(len(sources))]
    votes = {c: sum(max(s["dist"], key=s["dist"].get) == c for s in sources)
             for c in candidates}
    stability = {c: sum(bool(d) and max(d, key=d.get) == c for d in loo) / len(loo)
                 if len(sources) > 1 else 0.0 for c in candidates}
    conflict = {c: sum(s["quality"] * s["dist"].get(c, 0.0)
                       for s in sources if s["is_conflict"]) / max(1.0, sum(s["quality"] for s in sources))
                for c in candidates}
    scores = norm({c: max(0.0, full.get(c, 0.0) * (0.5 + 0.5 * stability[c])
                         - conflict_penalty * conflict[c]) for c in candidates})
    return {"scores": scores, "sources": sources, "n_sources": len(sources),
            "votes": votes, "stability": stability, "conflict": conflict,
            "candidate_closed": True, "uses_relation_semantics": False}


def rerank(rows, profiles, alpha=0.5, min_sources=2, stability_gate=0.75,
           agreement_gate=0.5, base_margin_limit=0.3):
    out = {}
    for key, row in rows.items():
        candidates = set(int(x) for x in row.get("candidate_labels") or [])
        base = norm(row.get("hyper_scores"), candidates)
        profile = profiles.get(key) or {}
        struct = profile.get("scores") or {}
        winner = max(struct, key=struct.get) if struct else None
        values = sorted(base.values(), reverse=True)
        margin = values[0] - values[1] if len(values) > 1 else (values[0] if values else 0.0)
        n = profile.get("n_sources", 0)
        applied = bool(base and winner is not None and n >= min_sources
                       and profile["stability"].get(winner, 0.0) >= stability_gate
                       and profile["votes"].get(winner, 0) / max(1, n) >= agreement_gate
                       and margin <= base_margin_limit)
        mix = alpha if applied else 0.0
        scores = {c: (1.0 - mix) * base.get(c, 0.0) + mix * struct.get(c, 0.0)
                  for c in candidates}
        pred = max(scores, key=scores.get) if scores else row.get("hyper_pred")
        assert pred is None or pred in candidates
        out[key] = {**row, "invariant_pred": pred, "invariant_scores": scores,
                    "invariant_applied": applied}
    return out
