"""Audit candidate-hypergraph results under multiple accuracy units.

The main pipeline currently reports conservative raw-edge accuracy, where one
album-pair prediction is compared with every raw record attached to that pair.
This script keeps the predictions fixed and recomputes them under:

* raw-edge accuracy;
* unique album-pair accuracy with majority GT;
* strict-consistent pair accuracy;
* album-macro pair-majority accuracy;
* album-macro raw-edge accuracy.

The correction configuration is selected on validation albums by the existing
rule-correction protocol and then frozen for the test audit.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "Album2Hypergraph_v2" / "experiments"
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import experiment_candidate_hypergraph_rule_correction as correction
import experiment_candidate_hypergraph_selective as selective
from l0_pipeline import load_test_edges
from config import settings


def _prepare():
    graphs = selective.ch.load_photo_graphs()
    data = selective.ch._build_nodes(graphs, mode="top3")
    data["_index"] = selective.ch._prepare_index(data)
    pair_records = selective.ch._records_by_pair(graphs)
    splits = selective.ch._load_splits()
    train_ids = set(splits["train"])
    val_ids = set(splits["val"])
    test_ids = set(splits["test"])

    val_pairs = load_test_edges(val_ids)
    test_pairs = load_test_edges(test_ids)
    x_train, y_train, _ = selective.ch._feature_matrix(
        data, "hypergraph", train_ids
    )
    x_val, y_val, _ = selective.ch._feature_matrix(
        data, "hypergraph", val_ids
    )
    clf, selected_model, grid = selective.ch._fit_reliability(
        x_train, y_train, x_val, y_val
    )
    val_rho = selective.ch._node_reliability_map(
        clf, data, "hypergraph", val_ids
    )
    test_rho = selective.ch._node_reliability_map(
        clf, data, "hypergraph", test_ids
    )
    rule_index, _ = correction._load_rules()

    val_raw = selective._pair_trace(
        data, val_rho, pair_records, val_pairs, mode="top3"
    )
    test_raw = selective._pair_trace(
        data, test_rho, pair_records, test_pairs, mode="top3"
    )
    val_rows = correction._attach_rule_hits(
        val_raw, correction._rule_hits(val_raw, rule_index)
    )
    test_rows = correction._attach_rule_hits(
        test_raw, correction._rule_hits(test_raw, rule_index)
    )
    selected, _ = correction._select_validation(val_rows)
    test_eval = correction._evaluate_config(
        test_rows, selected["config"]
    )
    return {
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
        "val_rows": correction._evaluate_config(
            val_rows, selected["config"]
        )["rows"],
        "test_rows": test_eval["rows"],
        "selected_model": selected_model,
        "model_grid": grid,
        "selected_config": selected["config"],
    }


def _majority(labels):
    labels = [label for label in labels if isinstance(label, int)]
    if not labels:
        return None
    counts = Counter(labels)
    return max(counts.items(), key=lambda item: (item[1], -item[0]))[0]


def _metric_block(rows, pred_key):
    """Calculate raw and grouped metrics from pair-level rows."""
    raw_correct = raw_total = 0
    pair_correct = pair_total = 0
    strict_correct = strict_total = 0
    by_album = defaultdict(list)
    by_album_raw = defaultdict(lambda: [0, 0])

    for key, row in rows.items():
        album = key[0]
        labels = [gt for gt in row["gt"] if isinstance(gt, int)]
        pred = row.get(pred_key)
        for gt in labels:
            raw_total += 1
            raw_correct += int(pred == gt)
            by_album_raw[album][1] += 1
            by_album_raw[album][0] += int(pred == gt)

        majority = _majority(labels)
        if majority is not None:
            pair_total += 1
            pair_correct += int(pred == majority)
            by_album[album].append(int(pred == majority))

        if labels and len(set(labels)) == 1:
            strict_total += 1
            strict_correct += int(pred == labels[0])

    album_pair_scores = [
        sum(values) / len(values) for values in by_album.values() if values
    ]
    album_raw_scores = [
        correct / total
        for correct, total in by_album_raw.values()
        if total
    ]
    return {
        "raw_edge": {
            "correct": raw_correct,
            "total": raw_total,
            "accuracy": 100.0 * raw_correct / raw_total if raw_total else 0.0,
        },
        "pair_majority": {
            "correct": pair_correct,
            "total": pair_total,
            "accuracy": 100.0 * pair_correct / pair_total if pair_total else 0.0,
        },
        "strict_consistent_pair": {
            "correct": strict_correct,
            "total": strict_total,
            "coverage_of_pairs": strict_total / pair_total if pair_total else 0.0,
            "accuracy": (
                100.0 * strict_correct / strict_total
                if strict_total else 0.0
            ),
        },
        "album_macro_pair_majority": {
            "albums": len(album_pair_scores),
            "accuracy": (
                100.0 * sum(album_pair_scores) / len(album_pair_scores)
                if album_pair_scores else 0.0
            ),
        },
        "album_macro_raw_edge": {
            "albums": len(album_raw_scores),
            "accuracy": (
                100.0 * sum(album_raw_scores) / len(album_raw_scores)
                if album_raw_scores else 0.0
            ),
        },
    }


def _delta(current, base):
    return {
        key: {
            metric: current[key][metric] - base[key][metric]
            for metric in ("accuracy",)
            if metric in current[key] and metric in base[key]
        }
        for key in current
        if key in base
    }


def main():
    t0 = time.time()
    out = settings.ensure_outputs("phase10")
    prepared = _prepare()
    methods = {
        "album_pooling": "base_pred",
        "candidate_hypergraph": "hyper_pred",
        "hypergraph_rule_correction": "corrected_pred",
    }
    report = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42",
            "prediction_freeze": (
                "all methods use the same candidate traces; only metric unit changes"
            ),
            "pair_majority_tie_break": "lowest label id",
        },
        "selected_model": prepared["selected_model"],
        "selected_correction_config": prepared["selected_config"],
        "validation": {},
        "test": {},
        "runtime_sec": None,
    }
    for split_name, rows in (
        ("validation", prepared["val_rows"]),
        ("test", prepared["test_rows"]),
    ):
        blocks = {
            method: _metric_block(rows, pred_key)
            for method, pred_key in methods.items()
        }
        base = blocks["album_pooling"]
        report[split_name] = {
            "n_pairs": len(rows),
            "n_albums": len({key[0] for key in rows}),
            "methods": blocks,
            "delta_vs_album": {
                method: _delta(block, base)
                for method, block in blocks.items()
                if method != "album_pooling"
            },
        }
    report["runtime_sec"] = round(time.time() - t0, 1)

    json_path = out / "candidate_hypergraph_metric_audit.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Candidate hypergraph metric audit",
        "",
        "The prediction traces are fixed; only the evaluation unit changes.",
        "",
        "## Test metrics",
        "",
        "| method | raw-edge | pair-majority | strict-consistent | album-macro pair | album-macro raw |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, block in report["test"]["methods"].items():
        lines.append(
            f"| {method} | "
            f"{block['raw_edge']['accuracy']:.2f}% | "
            f"{block['pair_majority']['accuracy']:.2f}% | "
            f"{block['strict_consistent_pair']['accuracy']:.2f}% | "
            f"{block['album_macro_pair_majority']['accuracy']:.2f}% | "
            f"{block['album_macro_raw_edge']['accuracy']:.2f}% |"
        )
    lines.extend([
        "",
        "## Test deltas versus album pooling",
        "",
        "| method | raw-edge | pair-majority | strict-consistent | album-macro pair | album-macro raw |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for method, block in report["test"]["delta_vs_album"].items():
        lines.append(
            f"| {method} | "
            f"{block['raw_edge']['accuracy']:+.2f}pt | "
            f"{block['pair_majority']['accuracy']:+.2f}pt | "
            f"{block['strict_consistent_pair']['accuracy']:+.2f}pt | "
            f"{block['album_macro_pair_majority']['accuracy']:+.2f}pt | "
            f"{block['album_macro_raw_edge']['accuracy']:+.2f}pt |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "Raw-edge accuracy is retained for continuity with the existing "
        "acceptance reports. Pair-majority and album-macro values reveal "
        "whether the ranking of methods depends on repeated raw records or "
        "is stable at the album-pair unit.",
    ])
    md_path = out / "candidate_hypergraph_metric_audit.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    for method, block in report["test"]["methods"].items():
        print(
            f"{method}: raw={block['raw_edge']['accuracy']:.2f}% "
            f"pair={block['pair_majority']['accuracy']:.2f}% "
            f"strict={block['strict_consistent_pair']['accuracy']:.2f}% "
            f"album={block['album_macro_pair_majority']['accuracy']:.2f}%"
        )
    return report


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
