"""Bounded fusion of an evidence head with candidate-closed GoHC scores."""
from __future__ import annotations

import re

import numpy as np


RELATION_TERMS = (
    "friends", "friend", "family-members", "family members", "family",
    "couple", "professional", "commercial", "no-relationship",
    "no relationship",
)


def mask_relation_terms(text):
    """Remove explicit class names while retaining the supporting rationale."""
    clean = str(text or "")
    for term in sorted(RELATION_TERMS, key=len, reverse=True):
        clean = re.sub(r"(?i)\b" + re.escape(term) + r"\b", " [REL] ", clean)
    return re.sub(r"\s+", " ", clean).strip()


def bounded_residual(evidence, structural, candidates, weight):
    """Add zero-sum structural residuals only on existing MLLM candidates.

    Non-candidate evidence scores are unchanged.  The residual is centered over
    candidates, so GoHC changes their relative ordering without injecting a
    global class-prior shift.
    """
    p = np.asarray(evidence, dtype=float).copy()
    q = np.asarray(structural, dtype=float)
    if p.ndim != 1 or q.shape != p.shape:
        raise ValueError("evidence and structural scores must be aligned vectors")
    idx = sorted({int(i) for i in candidates if 0 <= int(i) < len(p)})
    if not idx or float(weight) == 0.0:
        total = p.sum()
        return p / total if total > 0 else np.full_like(p, 1.0 / len(p))
    candidate_q = q[idx]
    q_total = candidate_q.sum()
    if q_total <= 0:
        total = p.sum()
        return p / total if total > 0 else np.full_like(p, 1.0 / len(p))
    candidate_q = candidate_q / q_total
    residual = candidate_q - candidate_q.mean()
    scale = max(float(p[idx].sum()), 1e-12)
    p[idx] = np.maximum(1e-12, p[idx] + float(weight) * scale * residual)
    total = p.sum()
    return p / total if total > 0 else np.full_like(p, 1.0 / len(p))
