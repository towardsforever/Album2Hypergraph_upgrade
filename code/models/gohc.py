"""Graph/Hypergraph-specialised higher-order correction (GoHC).

GoHC is the structural part of the pipeline shared by PIPA and PISC.  It
consumes target-excluded paths produced from a graph or a hypergraph, turns
them into a candidate-closed structural distribution, and exposes a single
reliability value to the common evidence-correction operator.
"""
from __future__ import annotations

from collections import defaultdict
from math import exp

from models import cycle_hyperedge_constraint as cycle
from models.goh_evidence_correction import correct
from models.gohc_arbitration import arbitrate


def _softmax(values, labels):
    vals = {int(label): float((values or {}).get(label, 0.0)) for label in labels}
    if not vals:
        return {}
    peak = max(vals.values())
    expvals = {label: exp(min(30.0, value - peak)) for label, value in vals.items()}
    total = sum(expvals.values()) or 1.0
    return {label: value / total for label, value in expvals.items()}


def _normalise(values, labels):
    vals = {int(label): max(0.0, float((values or {}).get(label, 0.0)))
            for label in labels}
    total = sum(vals.values())
    return ({label: value / total for label, value in vals.items()}
            if total else {label: 0.0 for label in labels})


def related_evidence(rows, *, retrieval_limit=4):
    """Compute target-excluded related-pair evidence for GoHC profiles."""
    by_album = defaultdict(dict)
    for key, row in rows.items():
        album, pair = key
        by_album[str(album)][tuple(pair)] = (key, row)
    output = {}
    limit = max(0, int(retrieval_limit))
    for key, row in rows.items():
        album, pair = key
        neighbours = []
        for other_pair, item in by_album[str(album)].items():
            other_key, other = item
            if other_pair == tuple(pair) or not (set(pair) & set(other_pair)):
                continue
            neighbours.append(item)
        neighbours.sort(key=lambda item: (
            -float(item[1].get("hyper_top", 0.0) or 0.0),
            -int(item[1].get("n_photos", 0) or 0), repr(item[0])))
        neighbours = neighbours[:limit]
        scores = defaultdict(float)
        source_keys = []
        for other_key, other in neighbours:
            source_keys.append(other_key)
            for label, value in (other.get("hyper_scores") or {}).items():
                scores[int(label)] += max(0.0, float(value))
        total = sum(scores.values()) or 1.0
        output[key] = {
            "scores": {label: value / total for label, value in scores.items()},
            "related_count": len(neighbours),
            "source_keys": tuple(source_keys),
            "candidate_closed": True,
            "target_excluded": True,
        }
    return output


def structural_channel(profile, candidates, *, related_weight=0.0):
    """Return ``(q_struct, reliability, audit)`` for one target edge."""
    labels = sorted({int(x) for x in (candidates or [])})
    profile = profile or {}
    base_scores = {int(label): float(value)
                   for label, value in (profile.get("scores") or {}).items()}
    related = profile.get("related_evidence") or {}
    weight = max(0.0, min(1.0, float(related_weight)))
    if weight and related.get("scores"):
        for label in labels:
            base_scores[label] = ((1.0 - weight) * base_scores.get(label, 0.0)
                                  + weight * float(related["scores"].get(label, 0.0)))
    q_struct = _softmax(base_scores, labels)
    n_independent = int(profile.get("n_independent", 0) or 0)
    consistency = profile.get("source_consistency") or {}
    if labels and consistency:
        stable = sum(abs(float(consistency.get(label, 0.0))) for label in labels) / len(labels)
    else:
        stable = 0.0
    # Two independent channels saturate the source-count factor.  Stability
    # is kept separate in the trace so that PIPA/PISC can be audited alike.
    source_factor = min(1.0, n_independent / 2.0)
    reliability = max(0.0, min(1.0, source_factor * stable))
    audit = {
        "n_independent": n_independent,
        "source_factor": source_factor,
        "stability": stable,
        "reliability": reliability,
        "candidate_closed": True,
        "target_excluded": bool(profile.get("target_excluded", True)),
        "n_source_channels": int(profile.get("n_source_channels", n_independent) or 0),
        "related_count": int(related.get("related_count", 0) or 0),
        "related_weight": weight,
        "related_candidate_closed": bool(related.get("candidate_closed", True)),
        "related_target_excluded": bool(related.get("target_excluded", True)),
    }
    return q_struct, reliability, audit


def branch_agreement(profile, candidates):
    """Whether independent structural branches select the same candidate.

    A branch is an already de-duplicated target-excluded source channel.  The
    test is intentionally conservative: fewer than two usable branches do
    not constitute agreement, and a replacement is allowed only when all
    retained branches have the same top candidate.
    """
    labels = sorted({int(x) for x in (candidates or [])})
    branches = (profile or {}).get("branches") or []
    preds = []
    for branch in branches:
        scores = {label: float((branch.get("scores") or {}).get(label, 0.0))
                  for label in labels}
        if scores and any(value != 0.0 for value in scores.values()):
            preds.append(max(scores, key=lambda label: (scores[label], -label)))
    return len(preds) >= 2 and len(set(preds)) == 1


def generate(rows, paths, rules, prior, *, min_support=3,
             min_album_support=2, min_confidence=0.60, top_labels=2,
             max_branches=4, related_retrieval_limit=4):
    """Generate one GoHC structural profile per target edge.

    ``cycle.build_cycle_profile`` is deliberately reused as the path/motif
    enumerator: this preserves the validated target-exclusion and source
    de-duplication semantics while giving both datasets the same public API.
    """
    profiles = cycle.build_cycle_profile(
        rows, paths, rules, prior,
        min_support=min_support,
        min_album_support=min_album_support,
        min_confidence=min_confidence,
        top_labels=top_labels,
        max_branches=max_branches,
    )
    related = related_evidence(rows, retrieval_limit=related_retrieval_limit)
    for key, profile in profiles.items():
        profile["related_evidence"] = related.get(key, {
            "scores": {}, "related_count": 0, "source_keys": (),
            "candidate_closed": True, "target_excluded": True,
        })
    return profiles


def correct_rows(rows, profiles, *, structural_weight=0.25,
                 trace_by_key=None, trace_weight=0.15,
                 conflict_by_key=None, conflict_weight=0.10,
                 arbitration=True, min_independent=2,
                 min_stability=0.60, replace_delta=0.08,
                 confirm_delta=0.02, max_base_margin=0.35,
                 related_weight=0.0, replace_min_independent=None,
                 replace_min_stability=None, require_replacement_agreement=False,
                 replacement_agreement_by_key=None):
    """Apply GoHC once per row through the common evidence-correction API."""
    output = {}
    trace_by_key = trace_by_key or {}
    conflict_by_key = conflict_by_key or {}
    replacement_agreement_by_key = replacement_agreement_by_key or {}
    for key, row in rows.items():
        candidates = row.get("candidate_labels") or sorted((row.get("hyper_scores") or {}).keys())
        q_struct, reliability, structural_trace = structural_channel(
            profiles.get(key) or {}, candidates,
            related_weight=related_weight)
        trace_item = trace_by_key.get(key)
        if isinstance(trace_item, dict) and "scores" in trace_item:
            trace_scores = trace_item.get("scores") or {}
            trace_reliability = float(trace_item.get("reliability", 0.0))
        else:
            trace_scores = trace_item if isinstance(trace_item, dict) else None
            trace_reliability = 0.0
        corrected_logits, correction_trace = correct(
            row.get("hyper_scores"), candidates,
            structural=q_struct,
            structural_reliability=reliability,
            structural_weight=structural_weight,
            trace=trace_scores,
            trace_reliability=trace_reliability,
            trace_weight=trace_weight,
            conflict=conflict_by_key.get(key),
            conflict_weight=conflict_weight,
        )
        # Convert the single-update log scores back to a distribution so the
        # same output supports both accuracy and AP/mAP evaluation.
        corrected = _softmax(corrected_logits, candidates)
        arbitration_trace = {"action": "disabled"}
        if arbitration:
            branch_ok = replacement_agreement_by_key.get(key)
            if branch_ok is None:
                branch_ok = branch_agreement(profiles.get(key) or {}, candidates)
            arbitration_trace = arbitrate(
                _normalise(row.get("hyper_scores") or {}, candidates),
                q_struct,
                n_independent=structural_trace["n_independent"],
                stability=structural_trace["stability"],
                min_independent=min_independent,
                min_stability=min_stability,
                replace_delta=replace_delta,
                confirm_delta=confirm_delta,
                max_base_margin=max_base_margin,
                replace_min_independent=replace_min_independent,
                replace_min_stability=replace_min_stability,
                replacement_agreement=bool(
                    branch_ok
                ),
                require_replacement_agreement=require_replacement_agreement,
            )
            if arbitration_trace["action"] == "replace":
                # Arbitration is the commit boundary: once a structural
                # replacement passes the stricter policy, the selected
                # candidate must actually become the top-1 prediction.  The
                # update remains candidate-closed and target-excluded; this
                # avoids accepting a replacement in the trace while leaving
                # the blended score unchanged.
                structural_pred = arbitration_trace.get("structural_pred")
                if structural_pred in corrected:
                    corrected[structural_pred] = max(
                        corrected.values(), default=0.0) + 1e-6
            elif arbitration_trace["action"] == "reject":
                corrected = _normalise(row.get("hyper_scores") or {}, candidates)
        pred = max(corrected, key=lambda label: (corrected[label], -label)) if corrected else row.get("hyper_pred")
        output[key] = {
            **row,
            "gohc_scores": corrected,
            "gohc_pred": pred,
            "gohc_structural": q_struct,
            "gohc_trace": {"structural": structural_trace, "correction": correction_trace,
                           "arbitration": arbitration_trace},
        }
    return output
