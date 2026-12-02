"""Candidate-closed, typed higher-order motif reranking.

This is an isolated upgrade path for the paper's triangle constraint.  A
motif is a set of typed support branches for one queried pair.  The module
never predicts a label absent from the MLLM candidate set and never treats
the number of duplicate paths as independent evidence: branches sharing an
intermediate person or evidence source are collapsed before consensus.

The caller supplies train-only rule confidences and GoH/MLLM distributions;
there is no fitting against validation/test labels in this module.
"""
from __future__ import annotations

from collections import defaultdict
from math import exp, log


# Coarse semantic families are used only to explain and softly regularize a
# branch. They follow the PIPA label map; family membership never creates a
# candidate and never overrides the MLLM candidate distribution.
RELATION_FAMILIES = {
    0: "family", 1: "family", 2: "family", 3: "family", 5: "family",
    4: "affiliative", 7: "affiliative",
    6: "group", 12: "group", 13: "group", 14: "group",
    8: "role", 9: "hierarchical", 10: "hierarchical",
    11: "hierarchical", 15: "professional",
}


def relation_family(label):
    return RELATION_FAMILIES.get(int(label), "other")


def _distribution(row):
    values = {}
    for key, value in (row.get("hyper_scores") or row.get("distribution") or {}).items():
        try:
            values[int(key)] = max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    total = sum(values.values())
    return {key: value / total for key, value in values.items()} if total else {}


def _branch_identity(branch):
    """Identity used to prevent path multiplicity from becoming confidence."""
    return (
        int(branch.get("head")),
        tuple(str(x) for x in branch.get("branch_nodes", ())),
        str(branch.get("evidence_source", branch.get("source", "unknown"))),
        tuple(int(x) for x in branch.get("body", ())),
    )


def _independence_key(branch):
    # Same intermediate person is one evidence channel even if it appears in
    # several photos. A source id is included when the producer provides it.
    nodes = tuple(str(x) for x in branch.get("branch_nodes", ()))
    source = str(branch.get("evidence_source", branch.get("source", "unknown")))
    return (nodes[0] if nodes else None, source)


def _probability(branch):
    rows = branch.get("support_rows") or []
    body = branch.get("body") or []
    if not rows or len(rows) != len(body):
        return 0.0
    logp = 0.0
    for row, label in zip(rows, body):
        p = _distribution(row).get(int(label), 0.0)
        logp += log(max(p, 1e-9))
    depth = max(1, len(body))
    rule_conf = max(0.0, min(1.0, float(branch.get("rule_confidence", 1.0))))
    # Geometric mean avoids systematically favoring shorter branches.
    return exp(logp / depth) * rule_conf * (0.90 ** max(0, depth - 2))


def _family_consistency(branch, target_family=None):
    families = [relation_family(x) for x in branch.get("body", ())]
    if not families:
        return 0.0
    same = sum(x == families[0] for x in families) / len(families)
    if target_family and target_family != "other":
        same = 0.5 * same + 0.5 * float(target_family in families)
    return same


def collect_consensus(branches, candidate_labels, *, min_independent=2,
                      max_branches=3, target_family_by_label=None):
    """Aggregate typed branches into candidate-closed motif support.

    Returns ``(support, trace)``.  Support is an unnormalised bounded score;
    trace records the independent branch identities and quality components.
    Branches are selected per independence channel, so repeated paths from a
    single photo/person cannot inflate a relation's score.
    """
    allowed = {int(x) for x in (candidate_labels or [])}
    unique = {}
    for branch in branches or []:
        if "head" not in branch:
            continue
        head = int(branch["head"])
        if allowed and head not in allowed:
            continue
        identity = _branch_identity(branch)
        if identity in unique:
            continue
        raw = _probability(branch)
        family = _family_consistency(branch, (target_family_by_label or {}).get(head))
        unique[identity] = {**branch, "head": head, "raw_score": raw,
                            "family_consistency": family,
                            "score": raw * (0.75 + 0.25 * family)}

    grouped = defaultdict(list)
    for branch in unique.values():
        grouped[int(branch["head"])].append(branch)
    support, trace = {}, []
    for head, values in grouped.items():
        channels = {}
        for branch in sorted(values, key=lambda x: -x["score"]):
            channels.setdefault(_independence_key(branch), branch)
        selected = sorted(channels.values(), key=lambda x: -x["score"])[:max_branches]
        if len(selected) < max(1, int(min_independent)):
            continue
        # Mean rather than sum keeps the score bounded as retrieval expands.
        value = sum(x["score"] for x in selected) / len(selected)
        support[head] = min(1.0, value)
        trace.append({
            "head": head,
            "head_family": relation_family(head),
            "independent_channels": len(selected),
            "score": support[head],
            "branches": selected,
            "explanation": "typed independent branches agree on an existing MLLM candidate",
        })
    return support, trace


def rerank(base_scores, candidate_labels, motif_support, *, weight=0.15,
           conflict_scores=None, conflict_weight=0.05, margin=None,
           margin_limit=None):
    """Rerank only existing MLLM candidates and return an audit trace."""
    candidates = {int(x) for x in (candidate_labels or [])}
    scores = {int(k): float(v) for k, v in (base_scores or {}).items()
              if not candidates or int(k) in candidates}
    if margin is not None and margin_limit is not None and float(margin) > float(margin_limit):
        pred = max(scores, key=lambda x: (scores[x], -x)) if scores else None
        return pred, scores, {"applied": False, "candidate_closed": True, "reason": "margin_gate"}
    additions = {}
    for label, value in (motif_support or {}).items():
        label = int(label)
        if candidates and label not in candidates:
            continue
        penalty = float((conflict_scores or {}).get(label, 0.0))
        additions[label] = max(-1.0, float(weight) * float(value)
                               - float(conflict_weight) * penalty)
        scores[label] = scores.get(label, 0.0) + additions[label]
    pred = max(scores, key=lambda x: (scores[x], -x)) if scores else None
    return pred, scores, {"applied": bool(additions), "candidate_closed": True,
                          "additions": additions}
