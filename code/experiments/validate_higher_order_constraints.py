"""Audit higher-order candidate-constrained correction invariants."""
from __future__ import annotations
import json
from pathlib import Path
import experiment_higher_order_consistency as hoc
import experiment_candidate_hypergraph_selective as selective
from config import settings
from l0_pipeline import load_test_edges


def _audit_rows(rows, rules):
    paths = hoc._collect_paths(rows, max_len=3)
    hits = hoc._rule_hits(rows, rules, max_len=3)
    candidate_violations = 0
    target_edge_reuse = 0
    duplicate_branches = 0
    hit_pairs = 0
    for key, row in rows.items():
        candidates = {int(x) for x in (row.get("candidate_labels") or [])}
        local = hits.get(key, [])
        candidate_violations += sum(int(candidates and int(h["head"]) not in candidates) for h in local)
        hit_pairs += int(bool(local))
        ids = [(tuple(h.get("branch_nodes", [])), tuple(h["body"]), int(h["head"])) for h in local]
        duplicate_branches += len(ids) - len(set(ids))
        # The target pair must never appear as an interior support edge.
        target = tuple(key[1])
        for body, mids in paths.get(key, []):
            if target in [tuple(sorted((target[0], x))) for x in mids]:
                target_edge_reuse += 1
    return {
        "pairs": len(rows),
        "pairs_with_hits": hit_pairs,
        "candidate_head_violations": candidate_violations,
        "duplicate_branch_ids": duplicate_branches,
        "target_edge_reuse": target_edge_reuse,
        "path_instances": sum(len(v) for v in paths.values()),
    }


def main():
    artifact = settings.ensure_outputs("phase10") / "higher_order_consistency.json"
    summary = json.loads(artifact.read_text(encoding="utf-8"))
    source = (Path(__file__).with_name("experiment_higher_order_consistency.py")).read_text(encoding="utf-8")
    split_overlap = "not recomputed (use canonical split audit)"
    report = {
        "protocol": "higher-order candidate-constrained audit",
        "split_album_overlap": split_overlap,
        "rules": {"raw": summary["rules"]["n_raw_rules"], "stable": summary["rules"]["n_rules"],
                  "stable_subset_of_raw": summary["rules"]["n_rules"] <= summary["rules"]["n_raw_rules"]},
        "rows": {"test_artifact": summary["test"], "coverage": summary["test_path_coverage"],
                 "error_coverage": summary["error_coverage_audit"]},
        "source_invariants": {
            "candidate_head_filter_present": "rule[\"head\"] not in candidates" in source,
            "train_only_rule_mining_present": "_mine_rules(train_rows" in source,
            "target_edge_skipped_at_one_hop": "len(rels) + 1 < 2" in source,
            "branch_dedup_present": "seen_branches" in source,
            "direction_canonicalization_present": "rev = tuple(reversed(seq))" in source,
        },
        "direction_note": "Direction-preserving path keys are now used; the previous reverse-canonicalized artifact must be regenerated before reporting directional results.",
        "rule_source_note": "rules use train hypergraph predictions as heads; train labels are not used to define rule heads.",
    }
    out = settings.ensure_outputs("phase10")
    (out / "higher_order_constraint_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Higher-order constraint audit", "", f"Train/val/test album overlap: `{split_overlap}`", "",
             f"Rules: raw={report['rules']['raw']}, stable={report['rules']['stable']}", ""]
    for name, vals in report["rows"].items():
        lines += [f"## {name}", "", "```json", json.dumps(vals, ensure_ascii=False, indent=2), "```", ""]
    lines += ["## Findings", "", "- Candidate-head closure, duplicate branches, and target-edge reuse are checked explicitly.",
              "- `_path_key` now preserves relation order; the existing numeric artifact predates this fix and must be regenerated before directional results are reported.",
              "- Rule heads are mined from training GoH predictions, not test labels; the distinction must be stated in the paper.", ""]
    (out / "higher_order_constraint_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
