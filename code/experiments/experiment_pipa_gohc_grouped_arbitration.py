"""Multiplicity-aware grouped validation for PIPA GoHC arbitration.

The GoHC rule bank and structural profiles remain unchanged.  This experiment
only selects a conservative replacement policy on album-grouped validation
folds.  Test labels are not touched until the policy is frozen.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as rpc
from experiments import experiment_pipa_gohc_arbitration_scan as base_scan


def _fold_for_album(album, n_folds=5, seed=42):
    token = f"{seed}:{album}".encode("utf-8")
    return int(hashlib.sha256(token).hexdigest()[:12], 16) % int(n_folds)


def _decision(trace, row, config):
    """Return a candidate-closed decision with multiplicity-aware risk."""
    n_independent = int(trace.get("n_independent", 0))
    stability = float(trace.get("stability", 0.0))
    base_pred = trace.get("base_pred")
    structural_pred = trace.get("structural_pred")
    multiplicity = max(1, int(row.get("n_photos", 0) or len(row.get("gt") or []) or 1))
    risk = math.log2(float(multiplicity))
    replace_threshold = (float(config["replace_delta"])
                         + float(config["multiplicity_penalty"]) * risk)
    structural_threshold = replace_threshold
    max_base_margin = max(
        0.0,
        float(config["max_base_margin"])
        - 0.5 * float(config["multiplicity_penalty"]) * risk,
    )
    if n_independent < int(config["min_independent"]):
        action, reason = "reject", "insufficient_independent_sources"
    elif stability < float(config["min_stability"]):
        action, reason = "reject", "unstable_structural_support"
    elif structural_pred == base_pred:
        action, reason = "confirm", "same_candidate"
    else:
        accepted = (
            float(trace.get("delta", 0.0)) >= replace_threshold
            and float(trace.get("base_margin", 0.0)) <= max_base_margin
            and float(trace.get("structural_margin", 0.0)) >= structural_threshold
        )
        action, reason = (("replace", "accepted") if accepted else
                          ("reject", "multiplicity_adjusted_margin"))
    pred = structural_pred if action == "replace" else base_pred
    return pred, {
        **trace,
        "action": action,
        "reason": reason,
        "multiplicity": multiplicity,
        "multiplicity_risk": risk,
        "effective_replace_delta": replace_threshold,
        "effective_max_base_margin": max_base_margin,
        "candidate_closed": True,
        "target_excluded": True,
    }


def _metrics(rows, prepared, config, keys=None, keep_rows=False):
    keys = list(rows) if keys is None else list(keys)
    edge_total = edge_base = edge_new = edge_fix = edge_break = 0
    pair_fix = pair_break = pair_neutral = changed_pairs = 0
    actions = defaultdict(int)
    output = {}
    for key in keys:
        row = rows[key]
        pred, trace = _decision(prepared[key], row, config)
        old = trace.get("base_pred")
        actions[trace["action"]] += 1
        gt = list(row.get("gt") or [])
        old_correct = sum(old == label for label in gt)
        new_correct = sum(pred == label for label in gt)
        edge_total += len(gt)
        edge_base += old_correct
        edge_new += new_correct
        edge_fix += sum(old != label and pred == label for label in gt)
        edge_break += sum(old == label and pred != label for label in gt)
        if pred != old:
            changed_pairs += 1
            if new_correct > old_correct:
                pair_fix += 1
            elif new_correct < old_correct:
                pair_break += 1
            else:
                pair_neutral += 1
        if keep_rows:
            output[key] = {
                **row,
                "gohc_arbitrated_pred": pred,
                "gohc_arbitration_trace": trace,
            }
    decisive = pair_fix + pair_break
    return output, {
        "accuracy": 100.0 * edge_new / edge_total if edge_total else 0.0,
        "base_accuracy": 100.0 * edge_base / edge_total if edge_total else 0.0,
        "delta_pt": 100.0 * (edge_new - edge_base) / edge_total if edge_total else 0.0,
        "edge_total": edge_total,
        "fix_edges": edge_fix,
        "break_edges": edge_break,
        "net_edges": edge_fix - edge_break,
        "changed_pairs": changed_pairs,
        "pair_fix": pair_fix,
        "pair_break": pair_break,
        "pair_neutral": pair_neutral,
        "pair_precision": pair_fix / decisive if decisive else 0.0,
        "conservative_pair_precision": pair_fix / changed_pairs if changed_pairs else 0.0,
        "pair_coverage": changed_pairs / len(keys) if keys else 0.0,
        "action_counts": dict(actions),
    }


def _grouped_metrics(rows, prepared, config, n_folds=5):
    folds = []
    for fold in range(n_folds):
        keys = [key for key in rows if _fold_for_album(key[0], n_folds) == fold]
        _, metric = _metrics(rows, prepared, config, keys)
        folds.append({"fold": fold, "albums": len({key[0] for key in keys}), **metric})
    aggregate = _metrics(rows, prepared, config)[1]
    active = [fold for fold in folds if fold["changed_pairs"]]
    positive_folds = sum(fold["net_edges"] > 0 for fold in folds)
    nonnegative_folds = sum(fold["net_edges"] >= 0 for fold in folds)
    return {
        "aggregate": aggregate,
        "folds": folds,
        "positive_folds": positive_folds,
        "nonnegative_folds": nonnegative_folds,
        "active_folds": len(active),
        "worst_fold_net_edges": min(fold["net_edges"] for fold in folds),
        "worst_fold_delta_pt": min(fold["delta_pt"] for fold in folds),
        "worst_active_pair_precision": min(
            (fold["conservative_pair_precision"] for fold in active), default=0.0),
    }


def _rank_key(item):
    """Prefer stability first, then precision and useful coverage."""
    return (
        item["nonnegative_folds"],
        item["positive_folds"],
        item["worst_fold_net_edges"],
        item["worst_active_pair_precision"],
        item["aggregate"]["pair_precision"],
        item["aggregate"]["net_edges"],
        item["aggregate"]["changed_pairs"],
        -item["multiplicity_penalty"],
    )


def _deployment_gate(grouped):
    """Require evidence in every fold before hard replacement is deployable."""
    checks = {
        "all_folds_active": grouped["active_folds"] == len(grouped["folds"]),
        "at_least_four_positive_folds": grouped["positive_folds"] >= 4,
        "no_negative_fold": grouped["worst_fold_net_edges"] >= 0,
        "worst_active_pair_precision_at_least_60pct": (
            grouped["worst_active_pair_precision"] >= 0.60),
        "at_least_ten_changed_validation_pairs": (
            grouped["aggregate"]["changed_pairs"] >= 10),
    }
    return all(checks.values()), checks


def _bootstrap(before, after, repeats=5000, seed=42):
    by_album = defaultdict(list)
    for key, row in before.items():
        by_album[str(key[0])].append((row, after[key]))
    albums = sorted(by_album)
    rng = random.Random(seed)
    deltas = []
    for _ in range(repeats):
        old = new = total = 0
        for _ in albums:
            album = albums[rng.randrange(len(albums))]
            for row, corrected in by_album[album]:
                pred = corrected["gohc_arbitrated_pred"]
                for gt in row.get("gt") or []:
                    total += 1
                    old += int(row.get("hyper_pred") == gt)
                    new += int(pred == gt)
        deltas.append(100.0 * (new - old) / total if total else 0.0)
    ordered = sorted(deltas)
    return {
        "delta_ci95": [ordered[int(0.025 * repeats)],
                       ordered[min(repeats - 1, int(0.975 * repeats))]],
        "cluster_bootstrap_p": min(1.0, 2.0 * min(
            sum(x <= 0 for x in deltas) / repeats,
            sum(x >= 0 for x in deltas) / repeats)),
        "repeats": repeats,
        "unit": "album",
    }


def main():
    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    base_scan._attach_selected_hyperedges(data, splits)
    train_paths = chc.enumerate_cycle_paths(data["train"], max_hops=3)
    val_paths = chc.enumerate_cycle_paths(data["val"], max_hops=3)
    rules, prior = chc.mine_composition_rules(data["train"], train_paths)
    frozen = json.loads((settings.OUTPUTS_DIR / "phase10" /
                         "cycle_hyperedge_constraint.json").read_text(encoding="utf-8"))
    profile_config = frozen["selected"]["profile_config"]
    val_profiles = chc.build_cycle_profile(
        data["val"], val_paths, rules, prior, **profile_config)
    val_prepared = base_scan._prepare(data["val"], val_profiles)

    catalog = []
    for min_independent, min_stability, replace_delta, max_base_margin, penalty in product(
            (2, 3, 4), (0.40, 0.60, 0.80), (0.02, 0.05, 0.08, 0.12),
            (0.15, 0.25, 0.35), (0.00, 0.02, 0.05, 0.08)):
        config = {
            "min_independent": min_independent,
            "min_stability": min_stability,
            "replace_delta": replace_delta,
            "max_base_margin": max_base_margin,
            "multiplicity_penalty": penalty,
        }
        catalog.append({**config, **_grouped_metrics(data["val"], val_prepared, config)})
    selected = max(catalog, key=_rank_key)
    frozen_config = {key: selected[key] for key in (
        "min_independent", "min_stability", "replace_delta",
        "max_base_margin", "multiplicity_penalty")}
    deploy_hard_arbitration, deployment_checks = _deployment_gate(selected)

    # Test construction and label evaluation happen only after selection.
    test_paths = chc.enumerate_cycle_paths(data["test"], max_hops=3)
    test_profiles = chc.build_cycle_profile(
        data["test"], test_paths, rules, prior, **profile_config)
    test_prepared = base_scan._prepare(data["test"], test_profiles)
    test_rows, test_metric = _metrics(
        data["test"], test_prepared, frozen_config, keep_rows=True)
    test_metric["bootstrap"] = _bootstrap(data["test"], test_rows)

    continuous = frozen["test"]
    report = {
        "method": "PIPA GoHC multiplicity-aware grouped arbitration",
        "protocol": {
            "selection": "five album-grouped validation folds; worst-fold stability first",
            "test_status": "one evaluation after freezing the selected configuration",
            "candidate_closed": True,
            "target_excluded": True,
            "minimum_independent_sources": 2,
            "independent_classifier": False,
            "multiplicity_control": "log2(n_photos) raises replacement threshold and tightens base-margin allowance",
        },
        "gohc_profile_config": profile_config,
        "selected_config": frozen_config,
        "deployment": {
            "hard_arbitration_accepted": deploy_hard_arbitration,
            "checks": deployment_checks,
            "fallback": "frozen continuous GoHC" if not deploy_hard_arbitration else None,
        },
        "selected_validation": {key: selected[key] for key in (
            "aggregate", "folds", "positive_folds", "nonnegative_folds",
            "active_folds", "worst_fold_net_edges", "worst_fold_delta_pt",
            "worst_active_pair_precision")},
        "test": test_metric,
        "continuous_gohc_reference": {
            "accuracy": continuous["accuracy"],
            "delta_pt": continuous["delta_pt"],
            "fix_edges": continuous["fix_edges"],
            "break_edges": continuous["break_edges"],
            "attempt_precision": continuous["attempt_precision"],
        },
        "scan": {
            "configurations": len(catalog),
            "top_grouped_validation": sorted(catalog, key=_rank_key, reverse=True)[:20],
        },
    }
    out = settings.ensure_outputs("phase10")
    (out / "pipa_gohc_grouped_arbitration.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    validation = report["selected_validation"]
    bootstrap = test_metric["bootstrap"]
    (out / "pipa_gohc_grouped_arbitration.md").write_text(
        "# PIPA GoHC grouped arbitration\n\n"
        "The GoHC generator is unchanged. Arbitration is selected on five "
        "album-grouped validation folds using worst-fold stability before "
        "aggregate precision or coverage. Test labels are evaluated only after "
        "the operating point is frozen.\n\n"
        f"- Validation nonnegative folds: {validation['nonnegative_folds']}/5; "
        f"positive folds: {validation['positive_folds']}/5.\n"
        f"- Validation worst-fold net: {validation['worst_fold_net_edges']} edges; "
        f"worst active pair precision: "
        f"{100*validation['worst_active_pair_precision']:.2f}%.\n"
        f"- Frozen test: {test_metric['accuracy']:.4f}% "
        f"({test_metric['delta_pt']:+.4f}pt), {test_metric['fix_edges']} fix / "
        f"{test_metric['break_edges']} break.\n"
        f"- Frozen test pair decisions: {test_metric['pair_fix']} beneficial / "
        f"{test_metric['pair_break']} harmful / {test_metric['pair_neutral']} neutral.\n"
        f"- Album bootstrap 95% CI: [{bootstrap['delta_ci95'][0]:+.4f}, "
        f"{bootstrap['delta_ci95'][1]:+.4f}]pt; "
        f"p={bootstrap['cluster_bootstrap_p']:.4f}.\n"
        f"- Continuous GoHC reference: {continuous['accuracy']:.4f}% "
        f"({continuous['delta_pt']:+.4f}pt), {continuous['fix_edges']} fix / "
        f"{continuous['break_edges']} break.\n\n"
        f"Deployment decision: **{'accept hard arbitration' if deploy_hard_arbitration else 'reject hard arbitration; keep continuous GoHC'}**.\n\n"
        "Frozen configuration:\n\n"
        f"```json\n{json.dumps(frozen_config, ensure_ascii=False, indent=2)}\n```\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "selected_config": frozen_config,
        "selected_validation": report["selected_validation"],
        "test": test_metric,
        "continuous_gohc_reference": report["continuous_gohc_reference"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
