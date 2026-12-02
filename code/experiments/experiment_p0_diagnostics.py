"""P0 diagnostics: K sensitivity and a pure album majority-vote baseline."""
from __future__ import annotations

import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]

from config import settings
from config.label_maps import STR_TO_LABEL_PIPA
from graph.evidence_filter import load_photo_graphs
from l0_pipeline import load_test_edges
import experiment_candidate_hypergraph_reliability as exp


def majority_vote(graphs, split_pairs):
    records = {}
    for aid, photos in graphs.items():
        by_pair = defaultdict(list)
        for photo, pdata in photos.items():
            for pair, rec in pdata["pairs"].items():
                by_pair[tuple(pair)].append(rec)
        for pair, rows in by_pair.items():
            records[(str(aid), tuple(pair))] = rows
    correct = total = changed = 0
    predictions = {}
    for key, split_rec in split_pairs.items():
        labels = []
        for rec in records.get((str(key[0]), tuple(key[1])), []):
            cands = rec.get("cands") or []
            if cands and cands[0][0] in STR_TO_LABEL_PIPA:
                labels.append(STR_TO_LABEL_PIPA[cands[0][0]])
        counts = Counter(labels)
        pred = max(counts.items(), key=lambda x: (x[1], -x[0]))[0] if counts else None
        predictions[(str(key[0]), tuple(key[1]))] = pred
        for gt in split_rec.get("edges") or []:
            if isinstance(gt, int):
                total += 1
                correct += int(pred == gt)
        changed += int(pred is not None)
    return {"accuracy": 100 * correct / total if total else 0.0,
            "correct": correct, "total": total,
            "queries_with_prediction": changed, "predictions": predictions}


def run_k(graphs, splits, k):
    mode = f"top{k}"
    data = exp._build_nodes(graphs, mode=mode)
    data["_index"] = exp._prepare_index(data)
    train_ids, val_ids, test_ids = (set(splits[x]) for x in ("train", "val", "test"))
    xtr, ytr, _ = exp._feature_matrix(data, "hypergraph", train_ids)
    xva, yva, _ = exp._feature_matrix(data, "hypergraph", val_ids)
    clf, selected, grid = exp._fit_reliability(xtr, ytr, xva, yva)
    test_pairs = load_test_edges(test_ids)
    rho = exp._node_reliability_map(clf, data, "hypergraph", test_ids)
    result = exp._infer_from_hypergraph(data, rho, test_pairs)
    return {"K": k, "candidate_nodes": len(data["nodes"]),
            "selected": selected, "validation_grid": grid,
            "test": {k: v for k, v in result.items() if k != "preds"}}


def main():
    splits = exp._load_splits()
    graphs = load_photo_graphs()
    max_candidates = 0
    for photos in graphs.values():
        for pdata in photos.values():
            for rec in pdata["pairs"].values():
                max_candidates = max(max_candidates, len(rec.get("cands") or []))
    k_results = []
    for k in (1, 2, 3):
        k_results.append(run_k(graphs, splits, k))
    majority = majority_vote(graphs, load_test_edges(set(splits["test"])))
    majority.pop("predictions", None)
    output = {
        "protocol": {"dataset": "PIPA", "split": "album-level seed=42",
                     "metric": "edge-level accuracy", "software": {
                         "python": platform.python_version(),
                         "numpy": np.__version__,
                     }, "max_candidates_in_input": max_candidates},
        "k_sensitivity": k_results + [{"K": 5, "status": "not executable",
                                        "reason": f"input candidate depth is {max_candidates}; no rank-4/5 candidates"}],
        "majority_vote": majority,
    }
    try:
        import sklearn
        output["protocol"]["software"]["scikit_learn"] = sklearn.__version__
    except Exception:
        pass
    out = settings.ensure_outputs("phase10")
    (out / "p0_k_sensitivity_majority.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# P0 K sensitivity and majority-vote baseline", "",
             f"Input candidate depth: {max_candidates}; K=5 is not executable from this file.", "",
             "| K | Candidate nodes | Validation-selected learning rate | Max leaves | Test accuracy (%) | Correct / total |", "|---:|---:|---:|---:|---:|---:|"]
    for row in k_results:
        lines.append(f"| {row['K']} | {row['candidate_nodes']} | {row['selected']['learning_rate']} | {row['selected']['max_leaf_nodes']} | {row['test']['accuracy']:.4f} | {row['test']['correct']} / {row['test']['total']} |")
    lines += ["", f"| Majority vote over image top-1 labels | — | — | — | {majority['accuracy']:.4f} | {majority['correct']} / {majority['total']} |", "",
              "K is applied before GoH node construction; each K is selected only with the fixed validation split. Majority vote is a non-learned internal baseline."]
    (out / "p0_k_sensitivity_majority.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
