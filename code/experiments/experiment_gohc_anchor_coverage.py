"""Audit correct GoH edges as structural anchors, not only errors."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as related


def _attach(rows, split):
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    from experiments.experiment_gpcc import _load_cache
    _, cache = _load_cache(splits[split])
    for key, row in rows.items():
        row["selected_hyperedges"] = ((cache.get(key) or {}).get("hypergraph_view") or {}).get(
            "selected_hyperedges") or []


def _audit(rows, train_rows):
    paths_train = chc.enumerate_cycle_paths(train_rows, max_hops=3)
    paths_eval = chc.enumerate_cycle_paths(rows, max_hops=3)
    rules, prior = chc.mine_composition_rules(train_rows, paths_train, smoothing=2.0)
    profiles = chc.build_cycle_profile(rows, paths_eval, rules, prior,
                                       min_support=3, min_album_support=2,
                                       min_confidence=.60, top_labels=2, max_branches=4)
    cycle = chc.rerank(rows, profiles, **json.loads(
        (settings.OUTPUTS_DIR / "phase10" / "cycle_hyperedge_constraint.json").read_text(
            encoding="utf-8"))["selected"]["rerank_config"])
    rel_input = related._consensus(rows, retrieval_limit=4)
    rel_rows, _ = related._apply(rel_input, gamma=.20, margin_limit=.20)
    groups = {"correct": [], "wrong": [], "unresolved": []}
    for key, row in rows.items():
        gt = list(row.get("gt") or [])
        base = row.get("hyper_pred")
        if base is None or not gt:
            group = "unresolved"
        else:
            group = "correct" if all(base == label for label in gt) else "wrong"
        profile = profiles.get(key) or {}
        trace = cycle[key].get("cycle_trace") or {}
        related_scores = rel_input[key].get("related_consensus") or {}
        top_related = max(related_scores.values(), default=0.0)
        branch_preds = [cycle[key].get("cycle_pred"), rel_rows[key].get("related_pred")]
        groups[group].append({
            "key": key, "n_paths": len(paths_eval.get(key) or []),
            "n_independent": int(profile.get("n_independent", 0)),
            "structural_margin": float(trace.get("structural_margin", 0.0)),
            "hyper_margin": float(row.get("hyper_margin", 0.0)),
            "related_mass": float(top_related),
            "branch_agreement": int(branch_preds[0] == branch_preds[1]),
            "cycle_same_as_base": int(branch_preds[0] == base),
            "related_same_as_base": int(branch_preds[1] == base),
        })
    summary = {}
    for group, items in groups.items():
        def mean(name):
            return float(np.mean([x[name] for x in items])) if items else 0.0
        summary[group] = {
            "pairs": len(items),
            "with_paths": sum(x["n_paths"] > 0 for x in items),
            "path_rate": sum(x["n_paths"] > 0 for x in items) / len(items) if items else 0.0,
            "with_two_independent": sum(x["n_independent"] >= 2 for x in items),
            "two_independent_rate": sum(x["n_independent"] >= 2 for x in items) / len(items) if items else 0.0,
            "mean_paths": mean("n_paths"), "mean_independent": mean("n_independent"),
            "mean_structural_margin": mean("structural_margin"),
            "mean_hyper_margin": mean("hyper_margin"), "mean_related_mass": mean("related_mass"),
            "branch_agreement_rate": mean("branch_agreement"),
            "cycle_preserves_base_rate": mean("cycle_same_as_base"),
            "related_preserves_base_rate": mean("related_same_as_base"),
        }
    return summary


def main():
    data = related._setup()
    _attach(data["train"], "train")
    _attach(data["val"], "val")
    _attach(data["test"], "test")
    val = _audit(data["val"], data["train"])
    test = _audit(data["test"], {**data["train"], **data["val"]})
    report = {
        "method": "GoHC correct-edge anchor coverage audit",
        "protocol": {"candidate_closed": True, "target_excluded": True,
                     "correct_edge_definition": "GoH top-1 equals every pair GT label",
                     "test_status": "diagnostic; prior test inspection exists"},
        "validation": val, "test": test,
        "design_implication": {
            "anchor_use": "correct high-confidence edges remain eligible as support evidence for other target edges",
            "target_protection": "a correct target with high margin is protected from replacement",
            "selection": "anchor thresholds must be chosen on validation albums only",
        },
    }
    out = settings.ensure_outputs("phase10")
    (out / "gohc_anchor_coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# GoHC correct-edge anchor coverage", "", "| split | group | pairs | path rate | >=2 independent | branch agreement | mean hyper margin |", "|---|---|---:|---:|---:|---:|---:|"]
    for split, result in (("validation", val), ("test", test)):
        for group, item in result.items():
            lines.append(f"| {split} | {group} | {item['pairs']} | {item['path_rate']:.3f} | {item['two_independent_rate']:.3f} | {item['branch_agreement_rate']:.3f} | {item['mean_hyper_margin']:.3f} |")
    lines += ["", "Correct edges are not discarded: they can serve as target-excluded support anchors. A high-margin correct target is protected from hard replacement, while its evidence remains available to other target profiles."]
    (out / "gohc_anchor_coverage.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
