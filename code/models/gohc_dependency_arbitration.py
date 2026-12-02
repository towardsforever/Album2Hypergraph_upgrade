"""Dependency-aware arbitration for same-source GoHC evidence.

The policy keeps soft candidate calibration separate from the harder decision
to replace top-1.  It discounts multiple paths derived from the same image and
never introduces a label outside the MLLM candidate set.
"""
from __future__ import annotations

from collections import Counter
from math import exp


def _normalise(values, labels):
    clean = {int(k): max(0.0, float((values or {}).get(k, 0.0))) for k in labels}
    total = sum(clean.values())
    return ({k: v / total for k, v in clean.items()} if total
            else {k: 1.0 / len(clean) for k in clean} if clean else {})


def _softmax(values, labels):
    raw = {int(k): float((values or {}).get(k, 0.0)) for k in labels}
    if not raw:
        return {}
    peak = max(raw.values())
    weights = {k: exp(max(-30.0, min(30.0, v - peak))) for k, v in raw.items()}
    return _normalise(weights, labels)


def _pred(scores):
    return max(scores, key=lambda k: (scores[k], -k)) if scores else None


def _margin(scores):
    ranked = sorted(scores.values(), reverse=True)
    return ranked[0] - ranked[1] if len(ranked) > 1 else (ranked[0] if ranked else 0.0)


def dependency_audit(profile, *, same_source_discount=0.35):
    """Measure independent structural routes without treating one image as many sources."""
    branches = list((profile or {}).get("branches") or [])
    if not branches:
        return {"n_paths": 0, "n_edge_disjoint": 0, "n_visual_sources": 0,
                "effective_sources": 0.0, "agreement": 0.0,
                "same_source_discount": float(same_source_discount)}

    # Greedy maximum-strength edge-disjoint subset.  Paths sharing any support
    # edge cannot count as separate structural evidence.
    used_edges = set()
    selected = []
    for branch in sorted(branches, key=lambda b: -float(b.get("strength", 0.0))):
        edges = set(branch.get("support_keys") or ())
        if edges and edges.isdisjoint(used_edges):
            selected.append(branch)
            used_edges.update(edges)
    if not selected:
        selected = branches[:1]

    visual_sources = set()
    winners = Counter()
    for branch in selected:
        visual_sources.update(repr(x) for x in (branch.get("source_channels") or ()))
        scores = {int(k): float(v) for k, v in (branch.get("scores") or {}).items()}
        if scores:
            winners[_pred(scores)] += 1
    n_routes = len(selected)
    n_visual = max(1, len(visual_sources))
    # PISC paths share pixels.  Only the first route gets full source credit;
    # additional edge-disjoint routes receive a fixed correlation discount.
    effective = 1.0 + float(same_source_discount) * max(0, n_routes - 1)
    agreement = max(winners.values(), default=0) / n_routes if n_routes else 0.0
    return {
        "n_paths": len(branches),
        "n_edge_disjoint": n_routes,
        "n_visual_sources": n_visual,
        "effective_sources": effective,
        "agreement": agreement,
        "same_source_discount": float(same_source_discount),
    }


def correct_row(row, profile, *, soft_weight=0.25, replace_weight=0.70,
                same_source_discount=0.35, min_effective_sources=1.35,
                min_agreement=0.67, min_reversal=0.05,
                max_base_margin=0.50):
    """Return one candidate-closed, synchronous GoHC correction and audit trace."""
    labels = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    base = _normalise(row.get("hyper_scores") or {}, labels)
    structural = _softmax((profile or {}).get("scores") or {}, labels)
    base_pred = _pred(base)
    structural_pred = _pred(structural)
    audit = dependency_audit(profile, same_source_discount=same_source_discount)
    if not base or not structural or not (profile or {}).get("branches"):
        return base, base_pred, {**audit, "action": "reject", "reason": "no_evidence"}

    agreement = audit["agreement"]
    route_factor = min(1.0, audit["effective_sources"] / 2.0)
    reliability = route_factor * agreement
    weight = max(0.0, min(1.0, float(soft_weight) * reliability))
    blended = {label: (1.0 - weight) * base[label] + weight * structural[label]
               for label in labels}

    structural_margin = _margin(structural)
    base_margin = _margin(base)
    reversal = 0.0
    replace = False
    if structural_pred != base_pred:
        # Difference-of-differences is scale coherent: it asks whether the
        # structural channel reverses the baseline preference between exactly
        # the two competing candidates.
        reversal = ((structural[structural_pred] - structural[base_pred])
                    - (base[structural_pred] - base[base_pred]))
        replace = (
            audit["effective_sources"] >= float(min_effective_sources)
            and agreement >= float(min_agreement)
            and reversal >= float(min_reversal)
            and base_margin <= float(max_base_margin)
            and structural_margin > 0.0
        )

    if replace:
        commit_weight = max(weight, min(1.0, float(replace_weight) * reliability))
        final = {label: (1.0 - commit_weight) * base[label]
                 + commit_weight * structural[label] for label in labels}
        if _pred(final) != structural_pred:
            final[structural_pred] = max(final.values()) + 1e-9
        action, reason = "replace", "dependency_calibrated_reversal"
    else:
        final = blended
        # Retain useful sub-ranking calibration for AP while enforcing a true
        # reject decision at top-1.
        if _pred(final) != base_pred:
            final[base_pred] = max(final.values()) + 1e-9
        action = "confirm" if structural_pred == base_pred else "reject"
        reason = "same_candidate" if action == "confirm" else "replacement_gate"
    final = _normalise(final, labels)
    return final, _pred(final), {
        **audit,
        "action": action,
        "reason": reason,
        "base_pred": base_pred,
        "structural_pred": structural_pred,
        "base_margin": base_margin,
        "structural_margin": structural_margin,
        "reversal": reversal,
        "reliability": reliability,
        "candidate_closed": set(final) <= set(labels),
        "target_excluded": bool((profile or {}).get("target_excluded", True)),
    }


def correct_rows(rows, profiles, **config):
    """Compute every correction from the unchanged input rows, then return together."""
    output = {}
    for key, row in rows.items():
        scores, pred, trace = correct_row(row, profiles.get(key) or {}, **config)
        output[key] = {**row, "gohc_scores": scores, "gohc_pred": pred,
                       "gohc_trace": {"arbitration": trace}}
    return output
