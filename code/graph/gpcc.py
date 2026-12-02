"""GoH Provenance-Conflict Constraint (GPCC).

An oracle-free, candidate-closed correction signal.  GPCC treats each selected
hyperedge as one evidence source, collapses duplicate provenance signatures,
counts only top-k candidate support, and suppresses candidates dominated by
conflict sources.
"""
from __future__ import annotations

from collections import defaultdict


def _norm(dist):
    out = {}
    for k, v in (dist or {}).items():
        try:
            out[int(k)] = max(0.0, float(v))
        except (TypeError, ValueError):
            pass
    z = sum(out.values())
    return {k: v / z for k, v in out.items()} if z else {}


def _dist(edge, pair_key=None):
    target = edge.get("target_evidence") or {}
    if target.get("distribution"):
        return _norm(target["distribution"])
    wanted = tuple(sorted(str(x) for x in (pair_key or ())))
    for item in edge.get("pair_evidence", []):
        if tuple(sorted(str(x) for x in item.get("pair", []))) == wanted:
            return _norm(item.get("distribution"))
    return _norm(edge.get("relation_distribution"))


def source_signature(edge):
    sig = edge.get("source_signature") or {}
    photos = tuple(sorted(str(x) for x in sig.get("photos", edge.get("photos", []))))
    persons = tuple(sorted(str(x) for x in sig.get("persons", edge.get("shared_persons", []))))
    pairs = sig.get("pairs", edge.get("shared_pairs", []))
    pairs = tuple(sorted(tuple(sorted(str(y) for y in x)) for x in pairs))
    return photos, persons, pairs


def build_profile(candidate_labels, hyperedges, pair_key=None, max_support=8,
                  top_k=2, min_mass=0.20, conflict_ratio_floor=0.0):
    """Build GPCC support/conflict features without labels or oracle data."""
    candidates = {int(x) for x in (candidate_labels or [])}
    unique = {}
    for edge in hyperedges or []:
        dist = _dist(edge, pair_key)
        if not dist:
            continue
        is_conflict = edge.get("type") == "conflict" or edge.get("target_conflict")
        # Preserve support and conflict views from the same provenance source;
        # they are not duplicate votes but opposing evidence channels.
        key = (source_signature(edge), bool(is_conflict))
        # Keep the strongest edge for one provenance source.
        quality = float(edge.get("evidence_quality", edge.get("query_score", edge.get("group_score", edge.get("weight", 0.0)))) or 0.0)
        old = unique.get(key)
        if old is None or quality > old[0]:
            unique[key] = (quality, edge, dist)
    ranked = sorted(unique.values(), key=lambda x: (-x[0], str(source_signature(x[1]))))[:max(1, int(max_support))]
    support_channels = defaultdict(set)
    conflict_channels = defaultdict(set)
    support_mass = defaultdict(float)
    conflict_mass = defaultdict(float)
    used = []
    for _, edge, dist in ranked:
        top = [(label, mass) for label, mass in sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
               if label in candidates and mass >= float(min_mass)][:max(1, int(top_k))]
        sig = source_signature(edge)
        is_conflict = edge.get("type") == "conflict" or edge.get("target_conflict")
        for label, mass in top:
            if is_conflict:
                conflict_channels[label].add(sig)
                conflict_mass[label] += mass
            else:
                support_channels[label].add(sig)
                support_mass[label] += mass
        used.append(edge.get("hyperedge_id"))
    channels = max(1, len(ranked))
    support = {c: len(support_channels[c]) / channels for c in candidates}
    conflict = {c: len(conflict_channels[c]) / channels for c in candidates}
    ratio = {c: support_mass[c] / (support_mass[c] + conflict_mass[c] + 1e-9) for c in candidates}
    concentration = {c: min(1.0, support[c] * ratio[c]) for c in candidates}
    # Hard structural eligibility is intentionally strict; score is bounded.
    scores = {c: concentration[c] if ratio[c] >= float(conflict_ratio_floor) else 0.0 for c in candidates}
    z = sum(scores.values()) or 1.0
    scores = {c: v / z for c, v in scores.items()}
    return {"scores": scores, "features": {
        "support_channels": {c: len(support_channels[c]) for c in candidates},
        "conflict_channels": {c: len(conflict_channels[c]) for c in candidates},
        "support_coverage": support, "conflict_coverage": conflict,
        "support_conflict_ratio": ratio, "concentration": concentration,
        "n_unique_sources": len(unique), "n_used_sources": len(ranked),
        "top_k": int(top_k), "min_mass": float(min_mass),
    }, "used_hyperedges": used, "candidate_closed": True}


def rerank(base_scores, candidate_labels, profile, weight=0.10,
           margin_gate=0.03, min_channels=2, ratio_gate=0.60,
           base_margin_gate=1.0):
    candidates = {int(x) for x in (candidate_labels or [])}
    base = _norm({k: v for k, v in (base_scores or {}).items() if int(k) in candidates})
    struct = {int(k): float(v) for k, v in (profile.get("scores") or {}).items() if int(k) in candidates}
    f = profile.get("features") or {}
    eligible = {c for c in candidates if f.get("support_channels", {}).get(c, 0) >= int(min_channels)
                and f.get("support_conflict_ratio", {}).get(c, 0.0) >= float(ratio_gate)}
    struct = {c: (v if c in eligible else 0.0) for c, v in struct.items()}
    z = sum(struct.values()) or 1.0
    struct = {c: v / z for c, v in struct.items()}
    vals = sorted(struct.values(), reverse=True)
    margin = vals[0] - vals[1] if len(vals) > 1 else (vals[0] if vals else 0.0)
    ranked_base = sorted(base.values(), reverse=True)
    base_margin = (ranked_base[0] - ranked_base[1]) if len(ranked_base) > 1 else (ranked_base[0] if ranked_base else 0.0)
    # Structural evidence is only allowed to act on uncertain base decisions.
    # This is a risk gate, not a label-dependent correction rule.
    applied = (bool(eligible) and margin >= float(margin_gate)
               and base_margin <= float(base_margin_gate))
    alpha = max(0.0, min(0.25, float(weight))) if applied else 0.0
    scores = {c: (1 - alpha) * base.get(c, 0.0) + alpha * struct.get(c, 0.0) for c in candidates}
    pred = max(scores, key=lambda c: (scores[c], -c)) if scores else None
    return pred, scores, {"applied": applied, "eligible": sorted(eligible),
                          "structural_margin": margin, "base_margin": base_margin,
                          "base_margin_gate": float(base_margin_gate), "candidate_closed": True,
                          "profile": profile}
