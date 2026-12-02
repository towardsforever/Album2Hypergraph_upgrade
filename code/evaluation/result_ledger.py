"""Build the canonical result ledger for the current paper protocol.

The primary comparison surface is the fixed album-level PIPA test split.
Full-corpus numbers are diagnostic only and must not be mixed into the
primary method table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings
from l0_pipeline import load_test_edges


PRIMARY_PROTOCOL = {
    "id": "pipa_album_test_seed42_v1",
    "dataset": "PIPA",
    "split_unit": "album",
    "seed": 42,
    "test_albums": 97,
    "metric": "edge_accuracy",
    "unmappable_policy": "count_as_wrong",
}


def _summary(album_ids):
    rows = load_test_edges(set(album_ids))
    total = 0
    correct = 0
    unmappable = 0
    for rec in rows.values():
        for gt, top1 in zip(rec["edges"], rec["mllm_top1"]):
            if not isinstance(gt, int):
                continue
            total += 1
            if top1 is None:
                unmappable += 1
            correct += int(top1 == gt)
    return {
        "albums": len(album_ids),
        "pairs": len(rows),
        "edges": total,
        "correct": correct,
        "unmappable": unmappable,
        "accuracy_percent": 100.0 * correct / total if total else 0.0,
    }


def build_ledger():
    with (settings.CONFIG_DIR / "splits.json").open(encoding="utf-8") as f:
        splits = json.load(f)

    all_ids = list(dict.fromkeys(splits["train"] + splits["val"] + splits["test"]))
    ledger = {
        "primary_protocol": PRIMARY_PROTOCOL,
        "primary_test": _summary(splits["test"]),
        "diagnostic_full_corpus": _summary(all_ids),
        "split_summary": {
            name: _summary(ids) for name, ids in
            ((key, splits[key]) for key in ("train", "val", "test"))
        },
        "source": {
            "jsonl": str(settings.PIPA_JSONL),
            "splits": str(settings.CONFIG_DIR / "splits.json"),
            "loader": "Album2Hypergraph_v2.l0_pipeline.load_test_edges",
        },
        "interpretation": {
            "primary_baseline": "Use primary_test.accuracy_percent in the main table.",
            "full_corpus": "Use diagnostic_full_corpus only for corpus-level error analysis.",
            "legacy_values": ["78.95", "83.05"],
        },
    }
    minimal_path = settings.OUTPUTS_DIR / "evaluation" / "minimal_results.json"
    if minimal_path.exists():
        with minimal_path.open(encoding="utf-8") as f:
            minimal = json.load(f)
        ledger["primary_results"] = minimal["test"]
        ledger["primary_results_source"] = str(minimal_path)
    return ledger


def main():
    out = settings.ensure_outputs("evaluation")
    path = out / "primary_result_ledger.json"
    ledger = build_ledger()
    path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(ledger, ensure_ascii=False, indent=2))
    print(f"\nWrote {path}")
    return ledger


if __name__ == "__main__":
    main()
