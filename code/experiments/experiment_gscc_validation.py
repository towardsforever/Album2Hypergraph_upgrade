"""Validation-only pilot for minimal GoH Structural Consistency Calibration."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from l0_pipeline import load_test_edges
from models import cycle_hyperedge_constraint as cycle
from models import gscc
import experiment_candidate_hypergraph_selective as selective


def _setup_train_validation():
    """Reconstruct frozen GoH rows without loading the test split."""
    graphs = selective.ch.load_photo_graphs()
    data = selective.ch._build_nodes(graphs, mode="top3")
    data["_index"] = selective.ch._prepare_index(data)
    pair_records = selective.ch._records_by_pair(graphs)
    splits = selective.ch._load_splits()
    train_albums = set(splits["train"])
    val_albums = set(splits["val"])
    x_train, y_train, _ = selective.ch._feature_matrix(
        data, "hypergraph", train_albums
    )
    x_val, y_val, _ = selective.ch._feature_matrix(data, "hypergraph", val_albums)
    reliability, _, _ = selective.ch._fit_reliability(
        x_train, y_train, x_val, y_val
    )
    traced = {}
    for name, albums in (("train", train_albums), ("val", val_albums)):
        rho = selective.ch._node_reliability_map(
            reliability, data, "hypergraph", albums
        )
        traced[name] = selective._pair_trace(
            data,
            rho,
            pair_records,
            load_test_edges(albums),
            mode="top3",
        )
    return traced


def _metrics(rows, decisions):
    total = base_correct = corrected = fixed = broken = wrong = 0
    pairs_with_proposal = changed_pairs = 0
    wrong_pairs = wrong_pairs_with_proposal = 0
    for key, row in rows.items():
        decision = decisions[key]
        base = row.get("hyper_pred")
        pred = decision["prediction"]
        pairs_with_proposal += int(decision["proposal"] is not None)
        changed_pairs += int(pred != base)
        pair_wrong = any(base != gt for gt in row.get("gt") or [])
        wrong_pairs += int(pair_wrong)
        wrong_pairs_with_proposal += int(pair_wrong and decision["proposal"] is not None)
        for gt in row.get("gt") or []:
            total += 1
            before = base == gt
            after = pred == gt
            base_correct += int(before)
            corrected += int(after)
            wrong += int(not before)
            fixed += int(not before and after)
            broken += int(before and not after)
    attempted = fixed + broken
    return {
        "total_edges": total,
        "baseline_correct": base_correct,
        "baseline_accuracy": 100.0 * base_correct / total if total else 0.0,
        "corrected_correct": corrected,
        "corrected_accuracy": 100.0 * corrected / total if total else 0.0,
        "delta_pt": 100.0 * (corrected - base_correct) / total if total else 0.0,
        "fix_edges": fixed,
        "break_edges": broken,
        "net_edges": fixed - broken,
        "changed_pairs": changed_pairs,
        "correction_precision": fixed / attempted if attempted else 0.0,
        "wrong_edge_correction_recall": fixed / wrong if wrong else 0.0,
        "proposal_pairs": pairs_with_proposal,
        "proposal_coverage": pairs_with_proposal / len(rows) if rows else 0.0,
        "action_coverage": changed_pairs / len(rows) if rows else 0.0,
        "wrong_pair_proposal_coverage": (
            wrong_pairs_with_proposal / wrong_pairs if wrong_pairs else 0.0
        ),
    }


def main():
    data = _setup_train_validation()
    train_rows = data["train"]
    val_rows = data["val"]
    train_paths = cycle.enumerate_cycle_paths(train_rows, max_hops=3)
    val_paths = cycle.enumerate_cycle_paths(val_rows, max_hops=3)
    compatibility = gscc.fit_compatibility(train_rows, train_paths, smoothing=1.0)
    decisions = gscc.score_rows(val_rows, val_paths, compatibility)
    metrics = _metrics(val_rows, decisions)

    report = {
        "method": "GoH Structural Consistency Calibration (GSCC)",
        "status": "validation-only pilot; test split not evaluated",
        "protocol": {
            "rule_source": "training labels only",
            "inference_source": "frozen validation GoH predictions on target-excluded paths",
            "candidate_closed": True,
            "target_excluded": True,
            "synchronous_one_shot": True,
            "path_hops": [2, 3],
            "smoothing": 1.0,
            "selection_grid": None,
            "relation_family_weights": None,
            "per_class_thresholds": None,
        },
        "compatibility_patterns": len(compatibility),
        "validation_structure": {
            "pairs": len(val_rows),
            "pairs_with_alternate_paths": sum(bool(val_paths.get(key)) for key in val_rows),
            "alternate_path_instances": sum(len(val_paths.get(key, [])) for key in val_rows),
            "pairs_with_matched_contexts": sum(
                decisions[key]["matched_contexts"] > 0 for key in val_rows
            ),
        },
        "validation": metrics,
    }
    out = settings.ensure_outputs("phase10")
    json_path = out / "gscc_validation_pilot.json"
    md_path = out / "gscc_validation_pilot.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(
        "# GSCC validation-only pilot\n\n"
        f"- GoH baseline: {metrics['baseline_accuracy']:.4f}% "
        f"({metrics['baseline_correct']}/{metrics['total_edges']})\n"
        f"- GSCC: {metrics['corrected_accuracy']:.4f}% "
        f"({metrics['corrected_correct']}/{metrics['total_edges']}), "
        f"delta {metrics['delta_pt']:+.4f} pt\n"
        f"- Fix / break / net: {metrics['fix_edges']} / "
        f"{metrics['break_edges']} / {metrics['net_edges']} edges\n"
        f"- Changed pairs: {metrics['changed_pairs']}\n"
        f"- Correction precision: {100 * metrics['correction_precision']:.2f}%\n"
        f"- Wrong-edge correction recall: "
        f"{100 * metrics['wrong_edge_correction_recall']:.2f}%\n"
        f"- Proposal coverage: {100 * metrics['proposal_coverage']:.2f}%\n"
        f"- Action coverage: {100 * metrics['action_coverage']:.2f}%\n\n"
        "No test labels or test metrics were read by the GSCC experiment.\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
