"""Validation-only arbitration of cycle and related-pair GoH evidence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as rpc
from experiment_gscc_validation import _setup_train_validation
from experiments.experiment_gpcc import _load_cache


def _metrics(base_rows, predictions):
    total = correct = base_correct = fix = broken = changed = 0
    for key, row in base_rows.items():
        old, new = row.get("hyper_pred"), predictions[key]
        changed += int(old != new)
        for gt in row.get("gt") or []:
            total += 1
            base_correct += int(old == gt)
            correct += int(new == gt)
            fix += int(old != gt and new == gt)
            broken += int(old == gt and new != gt)
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "delta_pt": 100.0 * (correct - base_correct) / total if total else 0.0,
        "fix": fix, "break": broken, "net": fix - broken,
        "changed_pairs": changed,
        "precision": fix / (fix + broken) if fix + broken else 0.0,
    }


def _choose(base, cycle, related, strategy):
    c_change, r_change = cycle != base, related != base
    if strategy == "agreement_only":
        return cycle if c_change and cycle == related else base
    if strategy == "exclusive_union":
        if c_change and r_change:
            return cycle if cycle == related else base
        return cycle if c_change else related
    if strategy == "cycle_priority":
        return cycle if c_change else related
    if strategy == "related_priority":
        return related if r_change else cycle
    raise ValueError(strategy)


def main():
    data = _setup_train_validation()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    for split in ("train", "val"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            view = (cache.get(key) or {}).get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []

    train_paths = chc.enumerate_cycle_paths(data["train"], max_hops=3)
    val_paths = chc.enumerate_cycle_paths(data["val"], max_hops=3)
    rules, prior = chc.mine_composition_rules(data["train"], train_paths)
    frozen = json.loads((settings.OUTPUTS_DIR / "phase10" /
                         "cycle_hyperedge_constraint.json").read_text(encoding="utf-8"))
    profiles = chc.build_cycle_profile(
        data["val"], val_paths, rules, prior,
        **frozen["selected"]["profile_config"])
    cycle_rows = chc.rerank(
        data["val"], profiles, **frozen["selected"]["rerank_config"])
    related_input = rpc._consensus(data["val"], retrieval_limit=4)
    related_rows, _ = rpc._apply(related_input, gamma=0.20, margin_limit=0.20)

    overlap = {"both_change": 0, "agree_change": 0, "conflict": 0,
               "cycle_only": 0, "related_only": 0}
    branch_predictions = {"cycle": {}, "related": {}}
    for key, row in data["val"].items():
        base = row.get("hyper_pred")
        cycle = cycle_rows[key].get("cycle_pred")
        related = related_rows[key].get("related_pred")
        branch_predictions["cycle"][key] = cycle
        branch_predictions["related"][key] = related
        c_change, r_change = cycle != base, related != base
        overlap["both_change"] += int(c_change and r_change)
        overlap["agree_change"] += int(c_change and r_change and cycle == related)
        overlap["conflict"] += int(c_change and r_change and cycle != related)
        overlap["cycle_only"] += int(c_change and not r_change)
        overlap["related_only"] += int(r_change and not c_change)

    branches = {name: _metrics(data["val"], pred)
                for name, pred in branch_predictions.items()}
    strategies = []
    for strategy in ("agreement_only", "exclusive_union",
                     "cycle_priority", "related_priority"):
        pred = {}
        for key, row in data["val"].items():
            pred[key] = _choose(
                row.get("hyper_pred"), branch_predictions["cycle"][key],
                branch_predictions["related"][key], strategy)
        strategies.append({"strategy": strategy, **_metrics(data["val"], pred)})

    report = {
        "status": "validation-only exploratory arbitration; no test split evaluated",
        "candidate_closed": True,
        "cycle_parameters": "frozen stored configuration",
        "related_parameters": {"retrieval_limit": 4, "gamma": 0.20,
                               "margin_limit": 0.20},
        "overlap": overlap,
        "branches": branches,
        "strategies": strategies,
        "best_validation_probe": max(
            strategies, key=lambda x: (x["accuracy"], x["precision"], -x["break"])),
    }
    out = settings.ensure_outputs("phase10")
    (out / "cycle_related_arbitration_val.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
