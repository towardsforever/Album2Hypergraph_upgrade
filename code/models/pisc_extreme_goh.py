"""PISC adapter for the degenerate same-image GoH setting.

Each photo is a pseudo album.  Pair-specific MLLM queries share the visual
scene but form different target edges.  This module never duplicates a query
and never creates candidates outside the target edge's MLLM top-k set.
"""
from __future__ import annotations

from collections import defaultdict


def normalise(values):
    clean = {int(k): max(0.0, float(v)) for k, v in (values or {}).items()}
    total = sum(clean.values())
    return {key: value / total for key, value in clean.items()} if total else {}


def margin(scores):
    ranked = sorted((scores or {}).values(), reverse=True)
    return ranked[0] - ranked[1] if len(ranked) > 1 else (ranked[0] if ranked else 0.0)


def related_pair_rerank(rows, *, gamma=0.20, margin_limit=0.20,
                        retrieval_limit=4):
    """Rerank from same-photo edges sharing one person with the target."""
    by_photo = defaultdict(dict)
    for (photo, pair), row in rows.items():
        by_photo[str(photo)][tuple(pair)] = row

    output = {}
    for key, row in rows.items():
        photo, pair = key
        neighbours = []
        for other_pair, other in by_photo[str(photo)].items():
            if other_pair == tuple(pair) or not (set(pair) & set(other_pair)):
                continue
            neighbours.append(other)
        neighbours.sort(key=lambda item: -max(
            normalise(item.get("hyper_scores")).values(), default=0.0))
        neighbours = neighbours[:int(retrieval_limit)]
        aggregate = defaultdict(float)
        for other in neighbours:
            for label, value in normalise(other.get("hyper_scores")).items():
                aggregate[label] += value
        consensus = normalise(aggregate)
        base = normalise(row.get("hyper_scores"))
        candidates = {int(x) for x in row.get("candidate_labels") or []}
        scores = dict(base)
        applied = bool(neighbours) and margin(base) <= float(margin_limit)
        if applied:
            for label, value in consensus.items():
                if label in candidates:
                    scores[label] = scores.get(label, 0.0) + float(gamma) * value
        scores = normalise(scores)
        prediction = max(scores, key=lambda x: (scores[x], -x)) if scores else None
        output[key] = {
            **row,
            "related_pred": prediction,
            "related_scores": scores,
            "related_count": len(neighbours),
            "related_applied": applied,
        }
    return output


def no_conflict_union(base_rows, cycle_rows, related_rows):
    """Use either correction unless both branches propose different labels."""
    output = {}
    for key, row in base_rows.items():
        base_pred = row.get("hyper_pred")
        cycle_pred = cycle_rows[key].get("cycle_pred")
        related_pred = related_rows[key].get("related_pred")
        cycle_changed = cycle_pred != base_pred
        related_changed = related_pred != base_pred
        if cycle_changed and related_changed and cycle_pred != related_pred:
            source = "conflict_retain_base"
            pred, scores = base_pred, normalise(row.get("hyper_scores"))
        elif cycle_changed:
            source = "cycle"
            pred, scores = cycle_pred, normalise(cycle_rows[key].get("cycle_scores"))
        elif related_changed:
            source = "related"
            pred, scores = related_pred, normalise(related_rows[key].get("related_scores"))
        else:
            source = "base"
            pred, scores = base_pred, normalise(row.get("hyper_scores"))
        candidates = {int(x) for x in row.get("candidate_labels") or []}
        if pred is not None and int(pred) not in candidates:
            raise AssertionError("PISC extreme-GoH union escaped the candidate set")
        output[key] = {**row, "union_pred": pred, "union_scores": scores,
                       "union_source": source}
    return output
