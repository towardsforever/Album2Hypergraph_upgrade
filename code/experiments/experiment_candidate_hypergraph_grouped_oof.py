"""Album-grouped out-of-fold selection for candidate hypergraph reliability.

The original reliability probe selected the classifier configuration on the
validation albums.  This companion experiment moves that selection inside the
training split and uses album-grouped OOF predictions.  The validation and
test albums are then evaluated once with a model refit on all training albums.

No ground-truth field is used by the feature builder.  Labels are used only
for fitting and OOF scoring, and albums never cross an OOF fold.

Outputs:
    outputs/phase10/candidate_hypergraph_grouped_oof_top3.json
    outputs/phase10/candidate_hypergraph_grouped_oof_top3.md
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

import experiment_candidate_hypergraph_reliability as core


SEED = 42
N_SPLITS = 5
GRID = tuple(
    {
        "learning_rate": learning_rate,
        "max_leaf_nodes": max_leaf_nodes,
    }
    for learning_rate in (0.03, 0.06, 0.10)
    for max_leaf_nodes in (15, 31)
)


def _load_splits():
    with (settings.CONFIG_DIR / "splits.json").open(encoding="utf-8") as f:
        return json.load(f)


def _classifier(params, seed=SEED):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        learning_rate=params["learning_rate"],
        max_leaf_nodes=params["max_leaf_nodes"],
        max_iter=220,
        l2_regularization=0.02,
        early_stopping=False,
        random_state=seed,
    )


def _score(y_true, prob):
    from sklearn.metrics import average_precision_score, roc_auc_score

    auc = roc_auc_score(y_true, prob) if len(set(y_true)) > 1 else 0.0
    ap = average_precision_score(y_true, prob)
    return {"auc": float(auc), "ap": float(ap)}


def _grouped_oof(X, y, groups, params, n_splits=N_SPLITS):
    from sklearn.model_selection import GroupKFold

    unique_groups = np.unique(groups)
    n_splits = min(int(n_splits), len(unique_groups))
    if n_splits < 2:
        raise ValueError("At least two training albums are required for OOF.")

    oof = np.full(len(y), np.nan, dtype=float)
    splitter = GroupKFold(n_splits=n_splits)
    fold_rows = []
    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(X, y, groups=groups),
        start=1,
    ):
        clf = _classifier(params, seed=SEED + fold)
        clf.fit(X[train_idx], y[train_idx])
        prob = clf.predict_proba(X[valid_idx])[:, 1]
        oof[valid_idx] = prob
        scores = _score(y[valid_idx], prob)
        fold_rows.append(
            {
                "fold": fold,
                "train_albums": int(len(set(groups[train_idx]))),
                "valid_albums": int(len(set(groups[valid_idx]))),
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                **scores,
            }
        )
    if np.isnan(oof).any():
        raise RuntimeError("Grouped OOF did not score every training row.")
    return oof, fold_rows, _score(y, oof)


def _select_params(X, y, groups):
    catalog = []
    for params in GRID:
        _, folds, scores = _grouped_oof(X, y, groups, params)
        catalog.append(
            {
                **params,
                "oof_auc": scores["auc"],
                "oof_ap": scores["ap"],
                "folds": folds,
            }
        )
    selected = max(
        catalog,
        key=lambda row: (
            row["oof_auc"],
            row["oof_ap"],
            -row["learning_rate"],
            -row["max_leaf_nodes"],
        ),
    )
    return selected, catalog


def _fit_all(X, y, params):
    clf = _classifier(params)
    clf.fit(X, y)
    return clf


def _album_groups(data, node_ids):
    return np.asarray([data["nodes"][node_id].album for node_id in node_ids])


def _compact_eval(value):
    return {
        "accuracy": value["accuracy"],
        "correct": value["correct"],
        "total": value["total"],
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

    raw_val = core._predict_mllm_top1(val_pairs)
    raw_test = core._predict_mllm_top1(test_pairs)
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
            "selection": (
                "5-fold album-grouped OOF on training albums; "
                "validation and test are not used for classifier selection"
            ),
            "oof_splits": N_SPLITS,
            "classifier": (
                "HistGradientBoostingClassifier, early_stopping=False, "
                "max_iter=220, l2_regularization=0.02"
            ),
            "reliability_target": (
                "candidate label equals ground-truth relation; labels are "
                "used only for fitting and OOF scoring"
            ),
        },
        "validation": {
            "mllm_top1": _compact_eval(raw_val),
            "album": _compact_eval(album_val),
        },
        "test": {
            "mllm_top1": _compact_eval(raw_test),
            "album": _compact_eval(album_test),
        },
        "features": {},
        "structure": core._structure_stats(data),
    }

    for feature_set in ("base", "graph", "hypergraph"):
        Xtr, ytr, train_node_ids = core._feature_matrix(
            data, feature_set, train_ids
        )
        groups = _album_groups(data, train_node_ids)
        selected, catalog = _select_params(Xtr, ytr, groups)
        clf = _fit_all(Xtr, ytr, selected)

        val_rho = core._node_reliability_map(
            clf, data, feature_set, val_ids
        )
        test_rho = core._node_reliability_map(
            clf, data, feature_set, test_ids
        )
        val_pred = core._infer_from_hypergraph(data, val_rho, val_pairs)
        test_pred = core._infer_from_hypergraph(data, test_rho, test_pairs)
        result["validation"][feature_set] = {
            "accuracy": val_pred["accuracy"],
            "correct": val_pred["correct"],
            "total": val_pred["total"],
            "delta_vs_album": core._delta_against(
                album_val, val_pred, val_pairs
            ),
        }
        result["test"][feature_set] = {
            "accuracy": test_pred["accuracy"],
            "correct": test_pred["correct"],
            "total": test_pred["total"],
            "delta_vs_album": core._delta_against(
                album_test, test_pred, test_pairs
            ),
        }
        if feature_set == "hypergraph":
            result["test"][feature_set]["subsets"] = core._subset_metrics(
                album_test, test_pred, data, test_pairs
            )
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

    hg_test = result["test"]["hypergraph"]
    result["main_flow"] = {
        "input": {
            "name": "album top-3 pooling",
            **_compact_eval(album_test),
        },
        "output": {
            "name": "grouped-OOF candidate-coupled hypergraph inference",
            "accuracy": hg_test["accuracy"],
            "correct": hg_test["correct"],
            "total": hg_test["total"],
            "delta_pt": hg_test["accuracy"] - album_test["accuracy"],
        },
        "interpretation": (
            "The reliability configuration is selected without using "
            "validation or test labels; the held-out prediction is generated "
            "from a model refit on training albums only."
        ),
    }
    result["runtime_sec"] = round(time.monotonic() - t0, 1)

    out_dir = settings.ensure_outputs("phase10")
    json_path = out_dir / f"candidate_hypergraph_grouped_oof_{mode}.json"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Candidate hypergraph grouped-OOF reliability",
        "",
        "- dataset: PIPA",
        "- split: 232 / 58 / 97 albums, seed=42",
        "- selection: 5-fold album-grouped OOF on the 232 training albums",
        "- classifier: HistGradientBoostingClassifier with early stopping disabled",
        "",
        "## Accuracy",
        "",
        "| method | validation | test | test delta vs album |",
        "|---|---:|---:|---:|",
    ]
    for name, label in (
        ("album", "album top-3 pooling"),
        ("base", "local reliability"),
        ("graph", "ordinary graph reliability"),
        ("hypergraph", "candidate hypergraph reliability"),
    ):
        val = result["validation"][name]["accuracy"]
        test = result["test"][name]["accuracy"]
        delta = test - result["test"]["album"]["accuracy"]
        lines.append(
            f"| {label} | {val:.2f}% | {test:.2f}% | {delta:+.2f}pt |"
        )
    lines.extend(
        [
            "",
            "## Selection",
            "",
            "| feature set | learning rate | max leaf nodes | OOF AUC | OOF AP |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, label in (
        ("base", "local"),
        ("graph", "graph"),
        ("hypergraph", "hypergraph"),
    ):
        selected = result["features"][name]["selected"]
        lines.append(
            f"| {label} | {selected['learning_rate']:.2f} | "
            f"{selected['max_leaf_nodes']} | {selected['oof_auc']:.4f} | "
            f"{selected['oof_ap']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "This experiment tests selection hygiene, not statistical "
            "significance. Its accuracy must be interpreted together with "
            "the album-level bootstrap and the metric audit.",
            "",
            f"- runtime: {result['runtime_sec']:.1f}s",
            f"- JSON: `{json_path}`",
        ]
    )
    md_path = out_dir / f"candidate_hypergraph_grouped_oof_{mode}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    compact = {
        "protocol": result["protocol"],
        "validation": result["validation"],
        "test": result["test"],
        "features": {
            name: {
                "train_rows": value["train_rows"],
                "train_albums": value["train_albums"],
                "positive_rate": value["positive_rate"],
                "selected": value["selected"],
            }
            for name, value in result["features"].items()
        },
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
