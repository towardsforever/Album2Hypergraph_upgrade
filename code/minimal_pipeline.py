"""Minimal album-level correction pipeline for the paper's primary method.

The primary path starts from the album-level evidence distribution and adds a
separately reported structural correction signal.
"""

from __future__ import annotations

from collections import Counter

NEG_PENALTY = 0.5


def _ranked_prediction(scores):
    if not scores:
        return None, 0.0, {}
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    pred = ranked[0][0]
    margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else ranked[0][1]
    return pred, margin, {str(k): round(v, 6) for k, v in ranked}


def fuse_pair(pkg, logic_weight=0.3, gate_floor=0.15):
    """Fuse M1 evidence with mined rule votes under uncertainty gating."""
    evidence = pkg.get("evidence") or {}
    dist = {int(k): float(v) for k, v in (evidence.get("distribution") or {}).items()}
    total = sum(dist.values())
    relation = {k: v / total for k, v in dist.items()} if total else {}
    if not relation:
        return {
            "pred": None,
            "margin": 0.0,
            "uncertain": True,
            "final_scores": {},
            "gate": 1.0,
        }

    rule_votes = Counter()
    for hit in pkg.get("rule_hits", []):
        rule_votes[int(hit["head"])] += float(hit["weight"])
    if pkg.get("neg_hits") and relation and rule_votes:
        top1 = max(relation.items(), key=lambda kv: kv[1])[0]
        rule_votes[top1] -= NEG_PENALTY * max(rule_votes.values())
    rule_total = sum(v for v in rule_votes.values() if v > 0)
    logic = {k: v / rule_total for k, v in rule_votes.items() if v > 0} if rule_total else {}

    gate = max(1.0 - max(relation.values()), gate_floor)
    final = dict(relation)
    for label, score in logic.items():
        final[label] = final.get(label, 0.0) + gate * logic_weight * score

    pred, margin, ranked = _ranked_prediction(final)
    return {
        "pred": pred,
        "margin": round(margin, 6),
        "uncertain": margin < 0.5,
        "final_scores": ranked,
        "gate": round(gate, 6),
    }
