"""Minimal GoH Structural Consistency Calibration (GSCC).

GSCC learns a conditional relation distribution for each target-excluded
alternate-path pattern.  At inference it compares only labels already present
in the target pair's MLLM candidate set.  Every decision is computed from the
same frozen GoH snapshot, so applying the returned decisions is synchronous.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import log


def _majority(values):
    counts = Counter(int(value) for value in (values or []))
    return max(counts, key=lambda value: (counts[value], -value)) if counts else None


def fit_compatibility(train_rows, paths, *, smoothing=1.0):
    """Estimate P(target relation | alternate-path relation pattern)."""
    labels = sorted({
        int(label)
        for row in train_rows.values()
        for label in (row.get("gt") or [])
    })
    counts = defaultdict(Counter)
    for key, row in train_rows.items():
        target = _majority(row.get("gt"))
        if target is None:
            continue
        # Duplicate paths with the same body for one target are one observation.
        seen = set()
        for path in paths.get(key, []):
            body = tuple(_majority(train_rows[support].get("gt"))
                         for support in path["support_keys"])
            if None in body or body in seen:
                continue
            seen.add(body)
            counts[body][target] += 1

    model = {}
    alpha = float(smoothing)
    for body, body_counts in counts.items():
        total = sum(body_counts.values())
        denominator = total + alpha * len(labels)
        model[body] = {
            "support": total,
            "probability": {
                label: (body_counts[label] + alpha) / denominator
                for label in labels
            },
        }
    return model


def score_rows(rows, paths, compatibility):
    """Compute fixed candidate-contrast scores from a frozen GoH snapshot."""
    output = {}
    for key, row in rows.items():
        candidates = sorted({int(label) for label in row.get("candidate_labels") or []})
        base = row.get("hyper_pred")
        base = int(base) if base is not None else None
        path_scores = []
        for path in paths.get(key, []):
            # The target key is never read.  Only alternate-path support edges
            # contribute to this context.
            if key in path["support_keys"]:
                raise AssertionError("target edge leaked into GSCC support path")
            body = tuple(rows[support].get("hyper_pred")
                         for support in path["support_keys"])
            if None in body or body not in compatibility:
                continue
            probabilities = compatibility[body]["probability"]
            path_scores.append({
                label: log(max(float(probabilities.get(label, 0.0)), 1e-12))
                for label in candidates
            })

        scores = {
            label: sum(context[label] for context in path_scores) / len(path_scores)
            for label in candidates
        } if path_scores else {}
        proposed = max(scores, key=lambda label: (scores[label], -label)) if scores else None
        base_score = scores.get(base) if base in scores else None
        proposed_score = scores.get(proposed) if proposed is not None else None
        actionable = bool(
            proposed is not None
            and base in candidates
            and proposed != base
            and proposed_score > base_score
        )
        # A malformed upstream row cannot silently escape candidate closure.
        prediction = (proposed if proposed is not None else None) if base not in candidates else (
            proposed if actionable else base
        )
        output[key] = {
            "proposal": proposed,
            "prediction": prediction,
            "scores": scores,
            "actionable": actionable,
            "matched_contexts": len(path_scores),
            "candidate_closed": True,
            "target_excluded": True,
            "synchronous": True,
        }
    return output
