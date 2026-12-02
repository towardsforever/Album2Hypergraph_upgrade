"""Candidate-closed soft branch composition and diamond consensus probe.

The support topology comes from GoH, but support-edge evidence stays soft.
Only target labels already present in the MLLM candidate set are reranked.
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import experiment_higher_order_consistency as hoc
import experiment_related_pair_consensus as rpc
import experiment_candidate_hypergraph_rule_correction as correction
from config import settings


def _path_support(rows, key, mids, body):
    u, v = key[1]
    chain = [u, *mids, v]
    support = []
    for a, b in zip(chain, chain[1:]):
        row = rows.get((key[0], tuple(sorted((a, b)))))
        if row is None:
            return None
        dist = {int(k): float(x) for k, x in (row.get("hyper_scores") or {}).items()}
        support.append(dist)
    if len(support) != len(body):
        return None
    return support


def _soft_rows(rows, rules):
    paths = hoc._collect_paths(rows, max_len=3)
    out = {}
    for key, row in rows.items():
        candidates = {int(x) for x in (row.get("candidate_labels") or [])}
        branch_scores = defaultdict(list)
        branches = []
        for body, mids in paths.get(key, []):
            rule = rules.get(body)
            if rule is None or rule["head"] not in candidates:
                continue
            support = _path_support(rows, key, mids, body)
            if not support:
                continue
            # Geometric mean preserves disagreement: one weak support edge
            # cannot be hidden by a strong edge elsewhere in the branch.
            probs = []
            for edge_dist, rel in zip(support, body):
                probs.append(max(float(edge_dist.get(int(rel), 0.0)), 1e-9))
            score = float(rule["confidence"])
            for p in probs:
                score *= p
            score = score ** (1.0 / len(probs))
            head = int(rule["head"])
            branch_scores[head].append(score)
            branches.append({"head": head, "body": list(body), "nodes": list(mids), "score": score})
        consensus = {}
        for head, vals in branch_scores.items():
            vals = sorted(vals, reverse=True)[:3]
            # Two independent branches form the diamond consensus; one branch
            # remains diagnostic and cannot be applied by the selected probe.
            consensus[head] = sum(vals) / len(vals)
        out[key] = {**row, "soft_branch_scores": dict(consensus),
                    "soft_branch_count": max((len(v) for v in branch_scores.values()), default=0),
                    "soft_branches": branches}
    return out


def _apply(rows, weight, min_branches, margin_limit, related_gamma=0.0):
    out = {}
    for key, row in rows.items():
        scores = {int(k): float(v) for k, v in (row.get("hyper_scores") or {}).items()}
        candidates = {int(x) for x in (row.get("candidate_labels") or [])}
        eligible = row.get("hyper_margin", 0.0) <= margin_limit
        best_head, best_support = None, 0.0
        for head, support in (row.get("soft_branch_scores") or {}).items():
            head = int(head)
            count = sum(1 for b in row.get("soft_branches", []) if int(b["head"]) == head)
            if (not candidates or head in candidates) and count >= min_branches and support > best_support:
                best_head, best_support = head, support
        if eligible and best_head is not None:
            scores[best_head] = scores.get(best_head, 0.0) + weight * best_support
        if eligible and related_gamma > 0:
            for head, support in (row.get("related_consensus") or {}).items():
                head = int(head)
                if not candidates or head in candidates:
                    scores[head] = scores.get(head, 0.0) + related_gamma * float(support)
        pred = max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0] if scores else None
        out[key] = {**row, "corrected_pred": pred, "soft_applied": bool(eligible and best_head is not None)}
    return out


def main():
    traced = rpc._setup()
    raw_rules, _ = hoc._mine_rules(traced["train"], max_len=3)
    stable_keys, _ = hoc._bootstrap_filter(traced["train"], repeats=20, min_frequency=0.8)
    rules = {k: v for k, v in raw_rules.items() if k in stable_keys}
    val = rpc._consensus(_soft_rows(traced["val"], rules), retrieval_limit=4)
    test = rpc._consensus(_soft_rows(traced["test"], rules), retrieval_limit=4)
    catalog = []
    for weight in (0.03, 0.06, 0.10, 0.15, 0.20, 0.30):
        for min_branches in (2, 3):
            for margin in (0.05, 0.10, 0.20, 0.50, 1.00):
                for related_gamma in (0.0, 0.03, 0.06, 0.10, 0.15, 0.20):
                    candidate = _apply(val, weight, min_branches, margin, related_gamma)
                    acc = correction._accuracy(candidate, "corrected_pred")
                    shift = correction._shift(candidate)
                    catalog.append({"weight": weight, "min_branches": min_branches,
                                    "margin": margin, "related_gamma": related_gamma,
                                    **acc, "shift": shift})
    selected = max(catalog, key=lambda x: (x["accuracy"], x["shift"]["attempt_precision"], -x["shift"]["changed_pairs"]))
    test_out = _apply(test, selected["weight"], selected["min_branches"], selected["margin"], selected["related_gamma"])
    base = correction._accuracy(test, "hyper_pred")
    result = correction._accuracy(test_out, "corrected_pred")
    shift = correction._shift(test_out)
    summary = {"protocol": "soft candidate branch composition; train rules, validation selection, frozen test",
               "rules": {"raw": len(raw_rules), "stable": len(rules)},
               "selected": selected, "test_base": base, "test": {**result, **shift},
               "delta_pt": result["accuracy"] - base["accuracy"],
               "candidate_closed": True, "max_branches": 3,
               "related_pair_limit": 4}
    out = settings.ensure_outputs("phase10")
    (out / "soft_branch_composition.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "soft_branch_composition.md").write_text(
        f"# Soft branch composition\n\nGoH baseline: {base['accuracy']:.2f}%\n\n"
        f"Soft diamond reranking: {result['accuracy']:.2f}% ({summary['delta_pt']:+.2f}pt)\n\n"
        f"Fixed/broken: {shift['fix_edges']}/{shift['break_edges']}; precision: {100*shift['attempt_precision']:.1f}%.\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
