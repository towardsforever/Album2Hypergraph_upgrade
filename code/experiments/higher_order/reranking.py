"""Candidate-constrained structural reranking utilities.

These functions deliberately keep the MLLM candidate set closed: structural
evidence can change scores only for labels already proposed by the MLLM.
"""
from __future__ import annotations


def candidate_constrained_rerank(base_scores, candidate_labels, support_scores, weight=0.15):
    """Return a reranked label without introducing labels outside candidates."""
    scores = {int(k): float(v) for k, v in (base_scores or {}).items()}
    candidates = {int(x) for x in (candidate_labels or [])}
    for label, value in (support_scores or {}).items():
        label = int(label)
        if candidates and label not in candidates:
            continue
        scores[label] = scores.get(label, 0.0) + float(weight) * float(value)
    if not scores:
        return None, scores
    pred = max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return pred, scores


def correction_metrics(rows, before_key="hyper_pred", after_key="corrected_pred"):
    """Compute edge-level correction accounting with a fixed denominator."""
    total = correct = fixed = broken = changed = 0
    for row in rows.values():
        before_pred = row.get(before_key)
        after_pred = row.get(after_key)
        changed += int(before_pred != after_pred)
        for gt in row.get("gt", []):
            total += 1
            correct += int(after_pred == gt)
            fixed += int(before_pred != gt and after_pred == gt)
            broken += int(before_pred == gt and after_pred != gt)
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "total": total,
        "correct": correct,
        "fixed": fixed,
        "broken": broken,
        "net": fixed - broken,
        "changed": changed,
        "precision": fixed / (fixed + broken) if fixed + broken else 0.0,
    }
