"""Ceiling audit for candidate-level higher-order support.

Measures how much error coverage is lost by using hard support-edge labels.
No test labels are used to select parameters; the output is an upper-bound
diagnostic for designing the next candidate-distribution constraint.
"""
from __future__ import annotations
import json
from pathlib import Path
import experiment_higher_order_consistency as hoc
import experiment_related_pair_consensus as rpc
from config import settings


def main():
    traced = rpc._setup()
    rows = traced["test"]
    paths = hoc._collect_paths(rows, max_len=3)
    total_wrong = path_present = soft_hit = multi_soft = 0
    candidate_reachable = 0
    for key, row in rows.items():
        gts = row.get("gt") or []
        if not gts:
            continue
        gt = int(gts[0])
        if row.get("hyper_pred") == gt:
            continue
        total_wrong += 1
        target_candidates = {int(x) for x in (row.get("candidate_labels") or [])}
        branches = paths.get(key, [])
        path_present += int(bool(branches))
        soft_heads = set()
        soft_branch_count = 0
        for body, mids in branches:
            # Find the actual support rows along the intermediate-node chain.
            # Candidate reachability is deliberately a union diagnostic, not a
            # correction rule, so it cannot inflate the reported accuracy.
            if len(mids) == 1:
                support_pairs = [(key[1][0], mids[0]), (mids[0], key[1][1])]
            elif len(mids) == 2:
                support_pairs = [(key[1][0], mids[0]), (mids[0], mids[1]), (mids[1], key[1][1])]
            else:
                continue
            support_rows = [rows.get((key[0], tuple(sorted(p)))) for p in support_pairs]
            if any(r is None for r in support_rows):
                continue
            branch_soft = set().union(*(set(int(x) for x in (r.get("candidate_labels") or [])) for r in support_rows))
            if gt in branch_soft:
                soft_heads.add(gt)
                soft_branch_count += 1
        if gt in target_candidates and soft_heads:
            soft_hit += 1
        if gt in target_candidates and soft_branch_count >= 2:
            multi_soft += 1
        candidate_reachable += int(gt in target_candidates)
    result = {
        "base_wrong_edges": total_wrong,
        "any_path_wrong_edge_coverage": path_present / total_wrong if total_wrong else 0.0,
        "soft_candidate_path_wrong_edge_coverage": soft_hit / total_wrong if total_wrong else 0.0,
        "multi_branch_soft_candidate_coverage": multi_soft / total_wrong if total_wrong else 0.0,
        "target_candidate_recall_on_wrong_edges": candidate_reachable / total_wrong if total_wrong else 0.0,
        "soft_candidate_upper_bound_delta_pt": 100.0 * soft_hit / rows_count(rows) if rows_count(rows) else 0.0,
    }
    out = settings.ensure_outputs("phase10")
    (out / "higher_order_ceiling.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "higher_order_ceiling.md").write_text(
        "# Higher-order ceiling audit\n\n"
        f"Wrong-edge count: {total_wrong}\n\n"
        f"Any-path wrong-edge coverage: {100*result['any_path_wrong_edge_coverage']:.1f}%\n\n"
        f"Soft candidate path coverage: {100*result['soft_candidate_path_wrong_edge_coverage']:.1f}%\n\n"
        f"Two-branch soft coverage: {100*result['multi_branch_soft_candidate_coverage']:.1f}%\n",
        encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def rows_count(rows):
    return sum(len(r.get("gt") or []) for r in rows.values())


if __name__ == "__main__":
    main()
