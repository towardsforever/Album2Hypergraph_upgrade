"""Path/tree evidence helpers kept independent from experiment drivers."""
from __future__ import annotations
from collections import defaultdict


def deduplicate_branches(branches):
    """Keep one branch per (intermediate nodes, typed relation body, head)."""
    seen = set()
    out = []
    for branch in branches:
        key = (tuple(branch.get("branch_nodes", ())),
               tuple(branch.get("body", ())), int(branch.get("head")))
        if key in seen:
            continue
        seen.add(key)
        out.append(branch)
    return out


def aggregate_branch_support(branches, candidate_labels=None):
    """Aggregate independent branch weights into a candidate-restricted score."""
    allowed = {int(x) for x in (candidate_labels or [])}
    scores = defaultdict(float)
    for branch in deduplicate_branches(branches):
        head = int(branch["head"])
        if allowed and head not in allowed:
            continue
        scores[head] += float(branch.get("weight", 0.0))
    return dict(scores)
