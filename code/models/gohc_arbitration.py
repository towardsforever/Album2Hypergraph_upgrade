"""Arbitration policy for GoHC structural corrections.

This layer does not predict a new relation.  It decides whether a structural
opinion is reliable enough to confirm or replace the MLLM top-1 candidate.
"""
from __future__ import annotations


def _margin(scores):
    values = sorted((float(v) for v in (scores or {}).values()), reverse=True)
    return values[0] - values[1] if len(values) > 1 else (values[0] if values else 0.0)


def arbitrate(base_scores, structural_scores, *, n_independent=0,
              stability=0.0, min_independent=2, min_stability=0.60,
              replace_delta=0.08, confirm_delta=0.02,
              max_base_margin=0.35, replace_min_independent=None,
              replace_min_stability=None, replacement_agreement=True,
              require_replacement_agreement=False):
    """Return an auditable ``accept/reject`` decision.

    Replacement is deliberately harder than confirmation.  Both branches are
    candidate-closed because scores are only compared on shared labels.
    """
    labels = sorted(set(base_scores or {}) & set(structural_scores or {}))
    if not labels:
        return {"action": "reject", "reason": "no_shared_candidates"}
    base = {int(k): float(base_scores[k]) for k in labels}
    structural = {int(k): float(structural_scores[k]) for k in labels}
    base_pred = max(base, key=lambda k: (base[k], -k))
    structural_pred = max(structural, key=lambda k: (structural[k], -k))
    if n_independent < int(min_independent):
        return {"action": "reject", "reason": "insufficient_independent_sources",
                "base_pred": base_pred, "structural_pred": structural_pred}
    if float(stability) < float(min_stability):
        return {"action": "reject", "reason": "unstable_structural_support",
                "base_pred": base_pred, "structural_pred": structural_pred}
    delta = structural[structural_pred] - base.get(structural_pred, 0.0)
    base_margin = _margin(base)
    structural_margin = _margin(structural)
    if structural_pred == base_pred:
        action = "confirm" if delta >= float(confirm_delta) else "reject"
    else:
        replacement_sources = (
            int(replace_min_independent)
            if replace_min_independent is not None
            else int(min_independent)
        )
        replacement_stability = (
            float(replace_min_stability)
            if replace_min_stability is not None
            else float(min_stability)
        )
        gate_ok = (
            delta >= float(replace_delta)
            and base_margin <= float(max_base_margin)
            and structural_margin >= float(replace_delta)
            and int(n_independent) >= replacement_sources
            and float(stability) >= replacement_stability
            and (not require_replacement_agreement or bool(replacement_agreement))
        )
        action = "replace" if gate_ok else "reject"
    return {
        "action": action,
        "reason": "accepted" if action != "reject" else "margin_or_conflict",
        "base_pred": base_pred,
        "structural_pred": structural_pred,
        "delta": delta,
        "base_margin": base_margin,
        "structural_margin": structural_margin,
        "n_independent": int(n_independent),
        "stability": float(stability),
        "replace_min_independent": (
            int(replace_min_independent)
            if replace_min_independent is not None else int(min_independent)
        ),
        "replace_min_stability": (
            float(replace_min_stability)
            if replace_min_stability is not None else float(min_stability)
        ),
        "replacement_agreement": bool(replacement_agreement),
        "require_replacement_agreement": bool(require_replacement_agreement),
        "candidate_closed": True,
    }
