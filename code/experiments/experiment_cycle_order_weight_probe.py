"""Validation-only probe for structural-order weighting.

This does not touch the test split.  It reuses the frozen train/validation
construction and only changes the relative contribution of triangle versus
quadrilateral branches before the existing GoH fusion step.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as rpc
from experiments.experiment_gpcc import _load_cache


def _accuracy(rows, key):
    total = correct = 0
    for row in rows.values():
        for gt in row.get("gt") or []:
            total += 1
            correct += int(row.get(key) == gt)
    return 100.0 * correct / total if total else 0.0


def _shift(before, after):
    fix = broken = changed = 0
    for key, row in before.items():
        old, new = row.get("hyper_pred"), after[key].get("cycle_pred")
        changed += int(old != new)
        for gt in row.get("gt") or []:
            fix += int(old != gt and new == gt)
            broken += int(old == gt and new != gt)
    return {"fix": fix, "break": broken, "net": fix - broken,
            "changed_pairs": changed,
            "precision": fix / (fix + broken) if fix + broken else 0.0}


def _weighted_profiles(profiles, tri_weight, quad_weight, conflict_power=1.0,
                       strength_weighted=False):
    """Recompute only the branch-order aggregate; all evidence stays frozen."""
    out = {}
    for key, profile in profiles.items():
        branches = profile.get("branches") or []
        if not branches:
            out[key] = profile
            continue
        weights = []
        for branch in branches:
            weight = quad_weight if int(branch.get("order", 0)) == 4 else tri_weight
            if strength_weighted:
                weight *= max(1e-6, float(branch.get("strength", 0.0)))
            weights.append(weight)
        denom = sum(weights) or 1.0
        labels = set()
        for branch in branches:
            labels.update((branch.get("scores") or {}).keys())
        scores = {
            label: sum(w * float(branch.get("scores", {}).get(label, 0.0))
                       for w, branch in zip(weights, branches)) / denom
            for label in labels
        }
        consistency = profile.get("source_consistency") or {}
        for label in scores:
            agreement = max(0.0, 0.5 + 0.5 * float(consistency.get(label, 0.0)))
            scores[label] *= agreement ** float(conflict_power)
        out[key] = {**profile, "scores": scores,
                    "order_weight_probe": {"triangle": tri_weight,
                                            "quadrilateral": quad_weight,
                                            "conflict_power": conflict_power,
                                            "strength_weighted": strength_weighted}}
    return out


def main():
    data = rpc._setup()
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
    profile_cfg = frozen["selected"]["profile_config"]
    rerank_cfg = frozen["selected"]["rerank_config"]
    profiles = chc.build_cycle_profile(data["val"], val_paths, rules, prior, **profile_cfg)

    catalog = []
    probes = [
        (1.0, 1.0, 1.0, False),
        (1.0, 1.25, 1.0, False),
        (1.0, 1.5, 1.0, False),
        (1.0, 1.75, 1.0, False),
        (1.0, 2.0, 1.0, False),
        (0.8, 1.5, 1.0, False),
        (0.8, 2.0, 1.0, False),
        (1.25, 1.5, 1.0, False),
        (1.0, 1.0, 1.5, False),
        (1.0, 1.0, 2.0, False),
        (1.0, 1.0, 3.0, False),
        (1.0, 1.0, 1.0, True),
        (1.0, 1.0, 1.5, True),
        (1.0, 1.0, 2.0, True),
    ]
    for tri_weight, quad_weight, conflict_power, strength_weighted in probes:
        weighted = _weighted_profiles(
            profiles, tri_weight, quad_weight, conflict_power, strength_weighted)
        corrected = chc.rerank(data["val"], weighted, **rerank_cfg)
        shift = _shift(data["val"], corrected)
        catalog.append({"triangle_weight": tri_weight,
                        "quadrilateral_weight": quad_weight,
                        "conflict_power": conflict_power,
                        "strength_weighted": strength_weighted,
                        "accuracy": _accuracy(corrected, "cycle_pred"),
                        **shift})

    baseline = _accuracy(data["val"], "hyper_pred")
    best = max(catalog, key=lambda x: (x["accuracy"], x["precision"], -x["break"]))
    result = {
        "method": "cycle/hyperedge structural-order weighting probe",
        "status": "validation-only; no test split loaded",
        "baseline_accuracy": baseline,
        "frozen_rerank_config": rerank_cfg,
        "catalog": catalog,
        "best_validation_probe": best,
        "selection_warning": "exploratory validation probe; not an unbiased estimate",
    }
    out = settings.ensure_outputs("phase10")
    (out / "cycle_order_weight_probe.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "cycle_order_weight_probe.md").write_text(
        "# Structural-order weighting probe (validation only)\n\n"
        f"GoH baseline: {baseline:.4f}%\n\n"
        f"Best probe: {best['accuracy']:.4f}% ({best['accuracy'] - baseline:+.4f} pt), "
        f"fix/break {best['fix']}/{best['break']}, net {best['net']}.\n\n"
        "No test split was loaded; the probe is exploratory and remains outside the headline result.\n",
        encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
