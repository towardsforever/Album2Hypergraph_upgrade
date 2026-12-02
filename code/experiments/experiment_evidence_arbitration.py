"""Validation-only arbitration between two candidate-closed GoH corrections."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA
import experiment_candidate_hypergraph_rule_correction as tri
import experiment_related_pair_consensus as rpc
import experiment_semantic_core_plus_consensus as combo
from experiment_triangle_semantic_ablation import album_bootstrap


STRATEGIES = ("agreement", "exclusive", "related_priority", "semantic_priority")


def _branches(rows):
    with_consensus = rpc._consensus(rows, retrieval_limit=4)
    related_rows, _ = rpc._apply(with_consensus, gamma=0.20, margin_limit=0.20)
    semantic_rows = combo.apply(with_consensus, beta=0.10, gamma=0.0, margin=0.10)
    return related_rows, semantic_rows


def _choose(base, related, semantic, strategy):
    r_changed = related != base
    s_changed = semantic != base
    if strategy == "agreement":
        return related if r_changed and related == semantic else base
    if strategy == "exclusive":
        if r_changed and s_changed and related != semantic:
            return base
        return related if r_changed else semantic
    if strategy == "related_priority":
        return related if r_changed else semantic
    if strategy == "semantic_priority":
        return semantic if s_changed else related
    raise ValueError(strategy)


def _arbitrate(base_rows, related_rows, semantic_rows, strategy):
    out = {}
    overlap = {"both_change": 0, "agree_change": 0, "conflict": 0,
               "related_only": 0, "semantic_only": 0}
    for key, row in base_rows.items():
        base = row.get("hyper_pred")
        related = related_rows[key].get("related_pred")
        semantic = semantic_rows[key].get("corrected_pred")
        r_changed, s_changed = related != base, semantic != base
        overlap["both_change"] += int(r_changed and s_changed)
        overlap["agree_change"] += int(r_changed and s_changed and related == semantic)
        overlap["conflict"] += int(r_changed and s_changed and related != semantic)
        overlap["related_only"] += int(r_changed and not s_changed)
        overlap["semantic_only"] += int(s_changed and not r_changed)
        out[key] = {**row, "corrected_pred": _choose(base, related, semantic, strategy)}
    return out, overlap


def _metrics(rows):
    return {**tri._accuracy(rows, "corrected_pred"), **tri._shift(rows)}


def _remaining_error_audit(rows):
    confusion = Counter()
    remaining = candidate_reachable = inactive_reachable = 0
    for row in rows.values():
        pred = row.get("corrected_pred")
        base = row.get("hyper_pred")
        candidates = {int(x) for x in row.get("candidate_labels") or []}
        for gt in row.get("gt", []):
            if pred == gt:
                continue
            remaining += 1
            reachable = int(gt) in candidates
            candidate_reachable += int(reachable)
            inactive_reachable += int(reachable and pred == base)
            confusion[(int(gt), int(pred))] += 1
    top = [{"ground_truth": LABEL_TO_STR_PIPA.get(gt, str(gt)),
            "prediction": LABEL_TO_STR_PIPA.get(pred, str(pred)), "count": count}
           for (gt, pred), count in confusion.most_common(12)]
    return {
        "remaining_wrong_edges": remaining,
        "candidate_reachable_edges": candidate_reachable,
        "candidate_reachable_rate": candidate_reachable / remaining if remaining else 0.0,
        "candidate_reachable_but_unchanged": inactive_reachable,
        "top_confusions": top,
    }


def main():
    traced = rpc._setup()
    rules, _ = tri._load_rules()
    base_rows = {split: tri._attach_rule_hits(traced[split], tri._rule_hits(traced[split], rules))
                 for split in ("val", "test")}
    branches = {split: _branches(base_rows[split]) for split in ("val", "test")}

    validation = []
    for strategy in STRATEGIES:
        rows, overlap = _arbitrate(base_rows["val"], *branches["val"], strategy)
        validation.append({"strategy": strategy, **_metrics(rows), "overlap": overlap})
    selected = max(validation, key=lambda x: (x["accuracy"], x["attempt_precision"], -x["break_edges"]))

    test_rows, test_overlap = _arbitrate(
        base_rows["test"], *branches["test"], selected["strategy"])
    test = _metrics(test_rows)
    baseline = tri._accuracy(base_rows["test"], "hyper_pred")
    test["delta_pt"] = test["accuracy"] - baseline["accuracy"]
    test.update(album_bootstrap(test_rows))
    target_net_edges = round(0.02 * baseline["total"])

    branch_tests = {}
    for name, pred_key, rows in (
        ("related", "related_pred", branches["test"][0]),
        ("semantic_core", "corrected_pred", branches["test"][1]),
    ):
        normalized = {key: {**row, "corrected_pred": row[pred_key]} for key, row in rows.items()}
        metric = _metrics(normalized)
        metric["delta_pt"] = metric["accuracy"] - baseline["accuracy"]
        branch_tests[name] = metric

    report = {
        "protocol": "branch parameters and arbitration selected on validation; frozen test",
        "candidate_closed": True,
        "baseline": baseline,
        "branch_parameters": {
            "related": {"retrieval_limit": 4, "gamma": 0.20, "margin": 0.20},
            "semantic_core": {"beta": 0.10, "margin": 0.10},
        },
        "validation": validation,
        "selected_strategy": selected["strategy"],
        "branch_tests": branch_tests,
        "test_overlap": test_overlap,
        "test": test,
        "two_point_target": {
            "required_net_edges": target_net_edges,
            "achieved_net_edges": test["net_edges"],
            "remaining_net_edges": target_net_edges - test["net_edges"],
        },
        "remaining_error_audit": _remaining_error_audit(test_rows),
    }
    out = settings.ensure_outputs("phase10")
    (out / "evidence_arbitration.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
