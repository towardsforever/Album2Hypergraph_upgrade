"""Interpretable higher-order constraints for the paper's GoH main line.

The module generalizes a closed triangle to a small typed tree. It never
creates labels outside the MLLM candidate set and returns an explanation trace
for every accepted structural vote.
"""
from __future__ import annotations
from collections import defaultdict

RELATION_FAMILIES = {
    0: "affiliative", 1: "affiliative", 4: "family", 5: "family",
    7: "group", 10: "group", 12: "group", 14: "hierarchical",
    15: "residual",
}


def relation_family(label):
    return RELATION_FAMILIES.get(int(label), "other")


def branch_score(branch_rows, body, rule_confidence=1.0):
    """Score a typed branch using the geometric mean of support probabilities."""
    probs = []
    for row, label in zip(branch_rows, body):
        dist = {int(k): float(v) for k, v in (row.get("hyper_scores") or {}).items()}
        probs.append(max(dist.get(int(label), 0.0), 1e-9))
    if not probs:
        return 0.0
    score = float(rule_confidence)
    for value in probs:
        score *= value
    return score ** (1.0 / len(probs))


def consensus(branches, candidate_labels, min_branches=2, max_branches=3):
    """Return candidate-closed consensus and an auditable explanation trace.

    `branches` items contain `head`, `body`, `branch_nodes`, `support_rows`,
    and optional `rule_confidence`. Branches are deduplicated by identity and
    grouped by head; only heads supported by enough independent branches are
    returned.
    """
    allowed = {int(x) for x in (candidate_labels or [])}
    unique = {}
    for branch in branches:
        head = int(branch["head"])
        if allowed and head not in allowed:
            continue
        identity = (head, tuple(branch.get("body", ())), tuple(branch.get("branch_nodes", ())))
        if identity in unique:
            continue
        rows = branch.get("support_rows") or []
        score = branch.get("score")
        if score is None:
            score = branch_score(rows, branch.get("body", ()), branch.get("rule_confidence", 1.0))
        unique[identity] = {**branch, "score": float(score),
                            "relation_families": [relation_family(x) for x in branch.get("body", ())]}
    grouped = defaultdict(list)
    for branch in unique.values():
        grouped[int(branch["head"])].append(branch)
    result = {}
    trace = []
    for head, vals in grouped.items():
        vals = sorted(vals, key=lambda x: -x["score"])[:max_branches]
        if len(vals) < min_branches:
            continue
        result[head] = sum(v["score"] for v in vals) / len(vals)
        trace.append({"head": head, "n_independent_branches": len(vals),
                      "mean_score": result[head], "branches": vals,
                      "explanation": "independent typed branches agree on an existing MLLM candidate"})
    return result, trace
