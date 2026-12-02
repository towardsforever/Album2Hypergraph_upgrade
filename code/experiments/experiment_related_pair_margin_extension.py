"""Conservative coverage probe for candidate-closed related-pair consensus."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
import experiment_candidate_hypergraph_rule_correction as tri
import experiment_related_pair_consensus as rpc
from experiment_triangle_semantic_ablation import album_bootstrap


def _normalize(rows):
    return {key: {**row, "corrected_pred": row.get("related_pred")} for key, row in rows.items()}


def main():
    traced = rpc._setup()
    validation = []
    val_cache = {}
    for limit in (2, 4, 8):
        val_cache[limit] = rpc._consensus(traced["val"], limit)
        for gamma in (0.05, 0.10, 0.15, 0.20, 0.30):
            for margin in (0.10, 0.20, 0.30, 0.40, 0.60, 1.00):
                _, metric = rpc._apply(val_cache[limit], gamma, margin)
                validation.append({"retrieval_limit": limit, "gamma": gamma,
                                   "margin": margin, **metric})
    selected = max(validation, key=lambda x: (
        x["accuracy"], x["precision"], -x["changed_pairs"],
        -x["retrieval_limit"], -x["gamma"], -x["margin"]))

    test_with_consensus = rpc._consensus(traced["test"], selected["retrieval_limit"])
    test_rows, test = rpc._apply(
        test_with_consensus, selected["gamma"], selected["margin"])
    normalized = _normalize(test_rows)
    baseline = tri._accuracy(traced["test"], "hyper_pred")
    test["delta_pt"] = test["accuracy"] - baseline["accuracy"]
    test.update(album_bootstrap(normalized))
    report = {
        "protocol": "expanded margin selected on validation; one frozen test evaluation",
        "candidate_closed": True,
        "baseline": baseline,
        "selected": selected,
        "test": test,
        "validation_catalog": validation,
    }
    out = settings.ensure_outputs("phase10")
    (out / "related_pair_margin_extension.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("protocol", "baseline", "selected", "test")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
