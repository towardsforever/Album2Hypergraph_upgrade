"""Unified candidate-closed evidence correction for PIPA and PISC.

The operator is deliberately small: all evidence channels are distributions
over the target edge's existing candidates, and a target edge is updated once.
It is the common correction boundary for ordinary GoH and same-image GoH.
"""
from __future__ import annotations

from math import log


def _normalise(values, candidates):
    values = {int(k): max(0.0, float(v)) for k, v in (values or {}).items()
              if int(k) in candidates}
    total = sum(values.values())
    if total <= 0:
        return {int(k): 0.0 for k in candidates}
    return {int(k): value / total for k, value in values.items()}


def correct(base_scores, candidates, *, structural=None, trace=None,
            structural_reliability=0.0, trace_reliability=0.0,
            structural_weight=0.25, trace_weight=0.15,
            conflict=None, conflict_weight=0.10):
    """Fuse candidate, GoH structural and trace evidence exactly once.

    Returns corrected scores and an auditable trace. No label outside
    ``candidates`` can be introduced, and missing channels are neutral.
    """
    labels = tuple(sorted({int(x) for x in (candidates or [])}))
    if not labels:
        return {}, {"candidate_closed": True, "updated": False}
    base = _normalise(base_scores, labels)
    struct = _normalise(structural, labels)
    trace_scores = _normalise(trace, labels)
    conflict_scores = _normalise(conflict, labels)
    sr = max(0.0, min(1.0, float(structural_reliability)))
    tr = max(0.0, min(1.0, float(trace_reliability)))
    corrected = {}
    for label in labels:
        value = log(max(base.get(label, 0.0), 1e-8))
        value += float(structural_weight) * sr * (struct.get(label, 0.0) - base.get(label, 0.0))
        value += float(trace_weight) * tr * (trace_scores.get(label, 0.0) - base.get(label, 0.0))
        value -= float(conflict_weight) * conflict_scores.get(label, 0.0)
        corrected[label] = value
    has_conflict = any(value > 0 for value in conflict_scores.values())
    return corrected, {
        "candidate_closed": True,
        "target_excluded": True,
        "updated": bool(sr or tr or has_conflict),
        "structural_reliability": sr,
        "trace_reliability": tr,
        "channels": {"candidate": True, "structural": bool(sr), "trace": bool(tr),
                     "conflict": has_conflict},
    }
