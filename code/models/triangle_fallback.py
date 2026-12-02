"""Triangle fallback for degraded candidate-hypergraph inference.

This module still requires top-k candidate aggregation. It does not recover
from loss of the complete GoH construction input.
"""
from __future__ import annotations

from collections import Counter


def apply(rows, rule_hits, failed_groups, *, beta, margin_limit,
          min_hits, min_strength):
    """Use album candidate scores plus triangle evidence only on failed groups."""
    failed_groups = {str(x) for x in failed_groups}
    out = {}
    for key, row in rows.items():
        failed = str(key[0]) in failed_groups
        source_scores = row.get("base_scores") if failed else row.get("hyper_scores")
        scores = {int(label): float(value) for label, value in (source_scores or {}).items()}
        candidates = {int(x) for x in row.get("candidate_labels") or []}
        scores = {label: value for label, value in scores.items()
                  if not candidates or label in candidates}
        hits = list(rule_hits.get(key) or []) if failed else []
        strength = sum(float(hit.get("weight", 0.0)) for hit in hits)
        margin = float(row.get("base_margin" if failed else "hyper_margin", 0.0))
        accepted = (failed and len(hits) >= int(min_hits)
                    and strength >= float(min_strength)
                    and margin <= float(margin_limit))
        additions = Counter()
        if accepted:
            for hit in hits:
                head = int(hit["head"])
                if not candidates or head in candidates:
                    additions[head] += float(hit.get("weight", 0.0))
            total = sum(additions.values()) or 1.0
            for label, value in additions.items():
                scores[label] = scores.get(label, 0.0) + float(beta) * value / total
        pred = max(scores, key=lambda x: (scores[x], -x)) if scores else None
        out[key] = {
            **row,
            "corrected_pred": pred,
            "corrected_scores": scores,
            "hypergraph_inference_failed": failed,
            "triangle_fallback_applied": bool(accepted and additions),
            "triangle_fallback_trace": {
                "candidate_closed": True,
                "evidence_source": "retained_topk_candidate_aggregation",
                "n_hits": len(hits),
                "strength": strength,
                "additions": dict(additions),
            },
        }
    return out
