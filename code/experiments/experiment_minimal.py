"""Primary minimal experiment: MLLM -> album evidence aggregation -> gated structural correction.

This entrypoint is intentionally independent of the old four-agent main
experiment. It tunes only the scalar logic weight on validation albums and
evaluates once on the fixed test albums.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from agents.v4.retrieval import Retriever
from l0_pipeline import load_test_edges
from minimal_pipeline import fuse_pair

MEMORY = settings.OUTPUTS_DIR / "phase3" / "memory"
LOGIC_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 1.0)


def _score(pred_fn, pairs):
    correct = total = 0
    for pk, rec in pairs.items():
        pred = pred_fn(pk, rec)
        for gt in rec["edges"]:
            if isinstance(gt, int):
                total += 1
                correct += int(pred == gt)
    return 100.0 * correct / total if total else 0.0


def _evaluate(retriever, pairs, logic_weight):
    mllm_correct = mllm_total = 0
    for rec in pairs.values():
        for gt, top1 in zip(rec["edges"], rec["mllm_top1"]):
            if isinstance(gt, int):
                mllm_total += 1
                mllm_correct += int(top1 == gt)
    mllm = 100.0 * mllm_correct / mllm_total if mllm_total else 0.0
    corrected = _score(
        lambda pk, _rec: fuse_pair(
            retriever.fetch(pk[0], *pk[1]), logic_weight=logic_weight
        )["pred"],
        pairs,
    )
    return {
        "mllm_top1": mllm,
        "minimal_gated": corrected,
        "logic_weight": logic_weight,
    }


def main(memory_root=None):
    memory_root = Path(memory_root or MEMORY)
    with (settings.CONFIG_DIR / "splits.json").open(encoding="utf-8") as f:
        splits = json.load(f)

    retriever = Retriever(memory_root)
    val = load_test_edges(set(splits["val"]))
    test = load_test_edges(set(splits["test"]))

    grid = []
    for logic_weight in LOGIC_GRID:
        row = _evaluate(retriever, val, logic_weight)
        grid.append(row)
    selected = max(grid, key=lambda row: row["minimal_gated"])
    results = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42",
            "test_albums": len(splits["test"]),
            "metric": "edge-level accuracy",
            "unmappable": "counted as wrong",
            "memory": str(memory_root),
            "evidence_mode": "top3" if memory_root == MEMORY else "top1",
        },
        "selection": {
            "grid": list(LOGIC_GRID),
            "selected_logic_weight": selected["logic_weight"],
            "validation": selected,
        },
        "test": _evaluate(retriever, test, selected["logic_weight"]),
    }

    out = settings.ensure_outputs(
        "evaluation" if memory_root == MEMORY else "evaluation_no_top3"
    )
    path = out / (
        "minimal_results.json" if memory_root == MEMORY
        else "minimal_results_no_top3.json"
    )
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nWrote {path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--memory-root",
        default=str(MEMORY),
        help="memory root used by the retriever",
    )
    args = parser.parse_args()
    main(memory_root=Path(args.memory_root))
