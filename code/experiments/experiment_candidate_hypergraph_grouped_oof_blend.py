"""Validation-selected blending of grouped-OOF reliability channels.

Each reliability channel is selected with album-grouped OOF on the training
albums.  A small, pre-declared blend catalog is then selected on validation
accuracy and frozen before the test evaluation.  The experiment asks whether
hypergraph features are useful as a residual correction to local or ordinary
graph reliability, rather than assuming that they should replace both.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from l0_pipeline import load_test_edges

import experiment_candidate_hypergraph_grouped_oof as grouped
import experiment_candidate_hypergraph_reliability as core


BLEND_CATALOG = [
    {"name": "base", "weights": {"base": 1.0}},
    {"name": "graph", "weights": {"graph": 1.0}},
    {"name": "hypergraph", "weights": {"hypergraph": 1.0}},
]
for weight in (0.10, 0.25, 0.50, 0.75, 0.90):
    BLEND_CATALOG.append(
        {
            "name": f"graph_plus_hypergraph_{weight:.2f}",
            "weights": {"graph": 1.0 - weight, "hypergraph": weight},
        }
    )
    BLEND_CATALOG.append(
        {
            "name": f"base_plus_hypergraph_{weight:.2f}",
            "weights": {"base": 1.0 - weight, "hypergraph": weight},
        }
    )


def _load_splits():
    with (settings.CONFIG_DIR / "splits.json").open(encoding="utf-8") as f:
        return json.load(f)


def _mixed_map(maps, weights):
    node_ids = set()
    for name in weights:
        node_ids.update(maps[name])
    return {
        node_id: sum(
            float(weights[name]) * maps[name].get(node_id, 0.0)
            for name in weights
        )
        for node_id in node_ids
    }


def _evaluate_catalog(data, maps, split_pairs):
    rows = []
    for config in BLEND_CATALOG:
        reliability = _mixed_map(maps, config["weights"])
        pred = core._infer_from_hypergraph(
            data, reliability, split_pairs
        )
        rows.append(
            {
                "name": config["name"],
                "weights": config["weights"],
                "accuracy": pred["accuracy"],
                "correct": pred["correct"],
                "total": pred["total"],
                "preds": pred["preds"],
                "node_usage": pred["node_usage"],
            }
        )
    return rows


def _public_row(row, base_accuracy):
    return {
        "name": row["name"],
        "weights": row["weights"],
        "accuracy": row["accuracy"],
        "correct": row["correct"],
        "total": row["total"],
        "delta_vs_album_pt": row["accuracy"] - base_accuracy,
        "node_usage": row["node_usage"],
    }


def main(mode="top3"):
    t0 = time.monotonic()
    graphs = core.load_photo_graphs()
    data = core._build_nodes(graphs, mode=mode)
    data["_index"] = core._prepare_index(data)
    pair_records = core._records_by_pair(graphs)

    splits = _load_splits()
    train_ids = set(str(x) for x in splits["train"])
    val_ids = set(str(x) for x in splits["val"])
    test_ids = set(str(x) for x in splits["test"])
    val_pairs = load_test_edges(val_ids)
    test_pairs = load_test_edges(test_ids)

    album_val = core._predict_album_aggregate(
        pair_records, val_pairs, mode=mode
    )
    album_test = core._predict_album_aggregate(
        pair_records, test_pairs, mode=mode
    )

    result = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42",
            "metric": "edge-level accuracy",
            "candidate_mode": mode,
            "reliability_selection": (
                "5-fold album-grouped OOF on training albums"
            ),
            "blend_selection": (
                "pre-declared small catalog selected on validation accuracy; "
                "test labels are not used for selection"
            ),
        },
        "validation": {
            "album": {
                "accuracy": album_val["accuracy"],
                "correct": album_val["correct"],
                "total": album_val["total"],
            }
        },
        "test": {
            "album": {
                "accuracy": album_test["accuracy"],
                "correct": album_test["correct"],
                "total": album_test["total"],
            }
        },
        "features": {},
    }

    maps = {}
    for feature_set in ("base", "graph", "hypergraph"):
        Xtr, ytr, train_node_ids = core._feature_matrix(
            data, feature_set, train_ids
        )
        groups = grouped._album_groups(data, train_node_ids)
        selected, catalog = grouped._select_params(Xtr, ytr, groups)
        clf = grouped._fit_all(Xtr, ytr, selected)
        maps[feature_set] = {
            "val": core._node_reliability_map(
                clf, data, feature_set, val_ids
            ),
            "test": core._node_reliability_map(
                clf, data, feature_set, test_ids
            ),
        }
        result["features"][feature_set] = {
            "train_rows": int(len(ytr)),
            "train_albums": int(len(set(groups))),
            "positive_rate": float(np.mean(ytr)),
            "selected": {
                "learning_rate": selected["learning_rate"],
                "max_leaf_nodes": selected["max_leaf_nodes"],
                "oof_auc": selected["oof_auc"],
                "oof_ap": selected["oof_ap"],
                "folds": selected["folds"],
            },
            "grid": catalog,
        }

    val_maps = {name: value["val"] for name, value in maps.items()}
    test_maps = {name: value["test"] for name, value in maps.items()}
    val_catalog = _evaluate_catalog(data, val_maps, val_pairs)
    test_catalog = _evaluate_catalog(data, test_maps, test_pairs)
    selected = max(
        val_catalog,
        key=lambda row: (
            row["accuracy"],
            -sum(
                1
                for value in row["weights"].values()
                if value > 0
            ),
            row["name"],
        ),
    )
    selected_test = next(
        row for row in test_catalog if row["name"] == selected["name"]
    )
    result["selection"] = {
        "selected_validation": _public_row(
            selected, album_val["accuracy"]
        ),
        "validation_catalog": [
            _public_row(row, album_val["accuracy"])
            for row in val_catalog
        ],
        "test_selected": _public_row(
            selected_test, album_test["accuracy"]
        ),
        "test_catalog_diagnostic": [
            _public_row(row, album_test["accuracy"])
            for row in test_catalog
        ],
    }

    result["main_flow"] = {
        "input": {
            "name": "album top-3 pooling",
            "accuracy": album_test["accuracy"],
            "correct": album_test["correct"],
            "total": album_test["total"],
        },
        "output": {
            "name": "validation-selected grouped-OOF reliability blend",
            "accuracy": selected_test["accuracy"],
            "correct": selected_test["correct"],
            "total": selected_test["total"],
            "delta_pt": selected_test["accuracy"] - album_test["accuracy"],
        },
        "selected_config": selected["name"],
    }
    result["runtime_sec"] = round(time.monotonic() - t0, 1)

    out_dir = settings.ensure_outputs("phase10")
    json_path = out_dir / f"candidate_hypergraph_grouped_oof_blend_{mode}.json"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Candidate hypergraph grouped-OOF blend",
        "",
        "- dataset: PIPA",
        "- split: 232 / 58 / 97 albums, seed=42",
        "- reliability selection: 5-fold album-grouped OOF on training albums",
        "- blend selection: pre-declared catalog, validation accuracy only",
        "",
        "## Validation selection and frozen test result",
        "",
        "| selected channel | validation | test | test delta vs album |",
        "|---|---:|---:|---:|",
        (
            f"| {selected['name']} | {selected['accuracy']:.2f}% | "
            f"{selected_test['accuracy']:.2f}% | "
            f"{selected_test['accuracy'] - album_test['accuracy']:+.2f}pt |"
        ),
        "",
        "## Validation catalog",
        "",
        "| channel | validation accuracy | delta vs album |",
        "|---|---:|---:|",
    ]
    for row in sorted(
        val_catalog,
        key=lambda item: (-item["accuracy"], item["name"]),
    ):
        lines.append(
            f"| {row['name']} | {row['accuracy']:.2f}% | "
            f"{row['accuracy'] - album_val['accuracy']:+.2f}pt |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The blend weight is selected on validation albums and then "
            "frozen. The test catalog is reported only as a diagnostic; it "
            "must not be used to choose the headline configuration.",
            "",
            f"- runtime: {result['runtime_sec']:.1f}s",
            f"- JSON: `{json_path}`",
        ]
    )
    md_path = out_dir / f"candidate_hypergraph_grouped_oof_blend_{mode}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    compact = {
        "protocol": result["protocol"],
        "validation": result["validation"],
        "test": result["test"],
        "selection": result["selection"],
        "main_flow": result["main_flow"],
        "runtime_sec": result["runtime_sec"],
        "out": str(json_path),
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
