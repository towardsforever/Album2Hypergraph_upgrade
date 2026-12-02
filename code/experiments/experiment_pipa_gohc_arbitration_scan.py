"""Validation-selected GoHC arbitration scan on the frozen PIPA GoH path.

The GoHC rule bank and target-excluded profiles are fixed from train albums.
Only the post-GoHC arbitration operating point is selected on validation;
the test split is evaluated once with that frozen point.  Outputs remain
inside each row's original candidate set.
"""
from __future__ import annotations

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
from models.gohc import _softmax, structural_channel, generate as generate_gohc
import experiment_related_pair_consensus as rpc
from experiments.experiment_gpcc import _load_cache


def _attach_selected_hyperedges(data, splits):
    for split in ("train", "val", "test"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            view = (cache.get(key) or {}).get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []


def _base_scores(row):
    candidates = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    return {label: float((row.get("hyper_scores") or {}).get(label, 0.0))
            for label in candidates}


def _decide(row, profile, config):
    """Apply the arbitration policy without changing GoHC generation."""
    candidates = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    base = _softmax(row.get("hyper_scores") or {}, candidates)
    structural, _, trace = structural_channel(
        profile, candidates, related_weight=config.get("related_weight", 0.0))
    labels = sorted(set(base) & set(structural))
    if not labels:
        return row.get("hyper_pred"), {"action": "reject", "reason": "no_shared_candidates"}
    base = {label: base[label] for label in labels}
    structural = {label: structural[label] for label in labels}
    base_pred = max(base, key=lambda label: (base[label], -label))
    structural_pred = max(structural, key=lambda label: (structural[label], -label))
    values = sorted(base.values(), reverse=True)
    base_margin = values[0] - values[1] if len(values) > 1 else values[0]
    values = sorted(structural.values(), reverse=True)
    structural_margin = values[0] - values[1] if len(values) > 1 else values[0]
    n_independent = int(trace["n_independent"])
    stability = float(trace["stability"])
    delta = structural[structural_pred] - base.get(structural_pred, 0.0)
    if n_independent < int(config["min_independent"]):
        action, reason = "reject", "insufficient_independent_sources"
    elif stability < float(config["min_stability"]):
        action, reason = "reject", "unstable_structural_support"
    elif structural_pred == base_pred:
        action = "confirm" if delta >= float(config["confirm_delta"]) else "reject"
        reason = "accepted" if action == "confirm" else "confirm_margin"
    else:
        ok = (delta >= float(config["replace_delta"])
              and base_margin <= float(config["max_base_margin"])
              and structural_margin >= float(config["replace_delta"]))
        action, reason = ("replace", "accepted") if ok else ("reject", "replace_margin")
    pred = structural_pred if action == "replace" else base_pred
    return pred, {
        **trace,
        "action": action,
        "reason": reason,
        "base_pred": base_pred,
        "structural_pred": structural_pred,
        "delta": delta,
        "base_margin": base_margin,
        "structural_margin": structural_margin,
        "candidate_closed": True,
    }


def _evaluate(rows, profiles, config):
    total = correct = base_correct = fix = broken = changed = 0
    eligible = eligible_wrong = 0
    actions = defaultdict(int)
    out = {}
    for key, row in rows.items():
        pred, trace = _decide(row, profiles.get(key) or {}, config)
        out[key] = {**row, "gohc_arbitrated_pred": pred,
                    "gohc_arbitration_trace": trace}
        actions[trace["action"]] += 1
        eligible += int(trace.get("action") != "reject")
        for gt in row.get("gt") or []:
            old = row.get("hyper_pred")
            total += 1
            base_correct += int(old == gt)
            correct += int(pred == gt)
            fix += int(old != gt and pred == gt)
            broken += int(old == gt and pred != gt)
            eligible_wrong += int(old != gt and trace.get("action") == "replace")
            changed += int(old != pred)
    n_changes = fix + broken
    return out, {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "correct": correct, "total": total,
        "base_accuracy": 100.0 * base_correct / total if total else 0.0,
        "delta_pt": 100.0 * (correct - base_correct) / total if total else 0.0,
        "fix_edges": fix, "break_edges": broken, "net_edges": fix - broken,
        "changed_pairs": changed,
        "attempt_precision": fix / n_changes if n_changes else 0.0,
        "replace_eligible": eligible,
        "wrong_edges_with_replace": eligible_wrong,
        "action_counts": dict(actions),
    }


def _prepare(rows, profiles):
    """Cache all quantities independent of arbitration thresholds."""
    prepared = {}
    permissive = {"min_independent": 0, "min_stability": 0.0,
                  "replace_delta": 0.0, "confirm_delta": 0.0,
                  "max_base_margin": 1.0, "related_weight": 0.0}
    for key, row in rows.items():
        _, trace = _decide(row, profiles.get(key) or {}, permissive)
        prepared[key] = trace
    return prepared


def _evaluate_prepared(rows, prepared, config):
    total = correct = base_correct = fix = broken = changed = 0
    eligible = eligible_wrong = 0
    actions = defaultdict(int)
    out = {}
    for key, row in rows.items():
        trace = dict(prepared[key])
        n_independent = int(trace.get("n_independent", 0))
        stability = float(trace.get("stability", 0.0))
        structural_pred = trace.get("structural_pred")
        base_pred = trace.get("base_pred")
        delta = float(trace.get("delta", 0.0))
        if n_independent < int(config["min_independent"]):
            action = "reject"
        elif stability < float(config["min_stability"]):
            action = "reject"
        elif structural_pred == base_pred:
            action = ("confirm" if delta >= float(config["confirm_delta"])
                      else "reject")
        else:
            action = ("replace" if delta >= float(config["replace_delta"])
                      and float(trace.get("base_margin", 0.0)) <= float(config["max_base_margin"])
                      and float(trace.get("structural_margin", 0.0)) >= float(config["replace_delta"])
                      else "reject")
        pred = structural_pred if action == "replace" else base_pred
        trace["action"] = action
        trace["candidate_closed"] = True
        out[key] = {**row, "gohc_arbitrated_pred": pred,
                    "gohc_arbitration_trace": trace}
        actions[action] += 1
        eligible += int(action != "reject")
        for gt in row.get("gt") or []:
            old = row.get("hyper_pred")
            total += 1
            base_correct += int(old == gt)
            correct += int(pred == gt)
            fix += int(old != gt and pred == gt)
            broken += int(old == gt and pred != gt)
            eligible_wrong += int(old != gt and action == "replace")
            changed += int(old != pred)
    n_changes = fix + broken
    return out, {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "correct": correct, "total": total,
        "base_accuracy": 100.0 * base_correct / total if total else 0.0,
        "delta_pt": 100.0 * (correct - base_correct) / total if total else 0.0,
        "fix_edges": fix, "break_edges": broken, "net_edges": fix - broken,
        "changed_pairs": changed,
        "attempt_precision": fix / n_changes if n_changes else 0.0,
        "replace_eligible": eligible,
        "wrong_edges_with_replace": eligible_wrong,
        "action_counts": dict(actions),
    }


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
                for gt in row.get("gt") or []:
                    total += 1
                    old += int(row.get("hyper_pred") == gt)
                    new += int(corrected.get("gohc_arbitrated_pred") == gt)
        deltas.append(100.0 * (new - old) / total if total else 0.0)
    ordered = sorted(deltas)
    nonpositive = sum(x <= 0 for x in deltas) / repeats
    nonnegative = sum(x >= 0 for x in deltas) / repeats
    return {
        "delta_ci95": [ordered[int(.025 * repeats)],
                        ordered[min(repeats - 1, int(.975 * repeats))]],
        "cluster_bootstrap_p": min(1.0, 2.0 * min(nonpositive, nonnegative)),
        "repeats": repeats, "unit": "album",
    }


def _coverage(rows, profiles):
    pairs = paths = wrong = wrong_paths = 0
    for key, row in rows.items():
        profile = profiles.get(key) or {}
        has_path = bool(profile.get("branches"))
        pairs += 1
        paths += int(has_path)
        for gt in row.get("gt") or []:
            is_wrong = row.get("hyper_pred") != gt
            wrong += int(is_wrong)
            wrong_paths += int(is_wrong and has_path)
    return {
        "pairs": pairs,
        "pairs_with_structural_evidence": paths,
        "pair_coverage": paths / pairs if pairs else 0.0,
        "wrong_edges": wrong,
        "wrong_edges_with_structural_evidence": wrong_paths,
        "wrong_edge_coverage": wrong_paths / wrong if wrong else 0.0,
    }


def main():
    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    _attach_selected_hyperedges(data, splits)
    paths = {split: chc.enumerate_cycle_paths(data[split], max_hops=3)
             for split in ("train", "val", "test")}
    rules, prior = chc.mine_composition_rules(data["train"], paths["train"])
    frozen = json.loads((settings.OUTPUTS_DIR / "phase10" /
                         "cycle_hyperedge_constraint.json").read_text(encoding="utf-8"))
    profile_config = frozen["selected"]["profile_config"]
    profiles = {split: generate_gohc(
        data[split], paths[split], rules, prior, **profile_config)
        for split in ("val", "test")}
    prepared = {split: _prepare(data[split], profiles[split])
                for split in ("val", "test")}

    catalog = []
    # GoHC is a higher-order constraint: at least two independent channels
    # are part of the method definition, not a tunable convenience.
    for min_independent, min_stability, replace_delta, confirm_delta, max_base_margin in product(
            (2, 3, 4), (0.25, 0.40, 0.60, 0.80),
            (0.00, 0.02, 0.05, 0.08, 0.12),
            (0.00, 0.01, 0.02, 0.05), (0.20, 0.35, 0.50, 0.80, 1.00)):
        config = {"min_independent": min_independent,
                  "min_stability": min_stability,
                  "replace_delta": replace_delta,
                  "confirm_delta": confirm_delta,
                  "max_base_margin": max_base_margin,
                  "related_weight": 0.0}
        _, metric = _evaluate_prepared(data["val"], prepared["val"], config)
        catalog.append({**config, **metric})
    selected = max(catalog, key=lambda x: (
        x["accuracy"], x["attempt_precision"], -x["break_edges"],
        -x["replace_eligible"]))
    val_rows, val_metric = _evaluate_prepared(data["val"], prepared["val"], selected)
    test_rows, test_metric = _evaluate_prepared(data["test"], prepared["test"], selected)
    reference_configs = [
        {"name": "original_arbitration_defaults", "min_independent": 2,
         "min_stability": 0.60, "replace_delta": 0.08,
         "confirm_delta": 0.02, "max_base_margin": 0.35},
        {"name": "strict_replace", "min_independent": 2,
         "min_stability": 0.60, "replace_delta": 0.12,
         "confirm_delta": 0.02, "max_base_margin": 0.35},
        {"name": "high_stability", "min_independent": 2,
         "min_stability": 0.80, "replace_delta": 0.08,
         "confirm_delta": 0.02, "max_base_margin": 0.35},
        {"name": "three_sources", "min_independent": 3,
         "min_stability": 0.60, "replace_delta": 0.08,
         "confirm_delta": 0.02, "max_base_margin": 0.35},
    ]
    reference_results = []
    for reference in reference_configs:
        cfg = {k: reference[k] for k in ("min_independent", "min_stability",
                                         "replace_delta", "confirm_delta",
                                         "max_base_margin")}
        _, vm = _evaluate_prepared(data["val"], prepared["val"], cfg)
        _, tm = _evaluate_prepared(data["test"], prepared["test"], cfg)
        reference_results.append({"name": reference["name"], "config": cfg,
                                  "validation": vm, "test": tm})
    report = {
        "method": "GoHC structural evidence with post-GoHC arbitration",
        "protocol": {
            "dataset": "PIPA",
            "baseline": "frozen 83.10% candidate-coupled GoH hyper_pred",
            "rule_source": "train albums GT only",
            "selection": "arbitration operating point selected on validation albums",
            "test_status": "single frozen evaluation",
            "candidate_closed": True,
            "target_excluded": True,
            "candidate_set_unchanged": True,
        },
        "gohc_profile_config": profile_config,
        "coverage": {split: _coverage(data[split], profiles[split])
                      for split in ("val", "test")},
        "selected": selected,
        "validation": val_metric,
        "test": {**test_metric, "bootstrap": _bootstrap(data["test"], test_rows)},
        "reference_working_points": reference_results,
        "scan": {
            "configurations": len(catalog),
            "top_validation": sorted(catalog, key=lambda x: (
                -x["accuracy"], -x["attempt_precision"], x["break_edges"],
                x["replace_eligible"]))[:20],
        },
    }
    out = settings.ensure_outputs("phase10")
    (out / "pipa_gohc_arbitration_scan.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "pipa_gohc_arbitration_scan.md").write_text(
        "# PIPA GoHC arbitration scan\n\n"
        "GoHC profiles and target-excluded rules are fixed from train albums; "
        "only arbitration thresholds are selected on validation. The test split "
        "is evaluated once and remains candidate-closed.\n\n"
        f"- Validation: {val_metric['accuracy']:.4f}% "
        f"({val_metric['delta_pt']:+.4f}pt), "
        f"{val_metric['fix_edges']} fix / {val_metric['break_edges']} break.\n"
        f"- Test: {test_metric['accuracy']:.4f}% "
        f"({test_metric['delta_pt']:+.4f}pt), "
        f"{test_metric['fix_edges']} fix / {test_metric['break_edges']} break, "
        f"precision {100*test_metric['attempt_precision']:.2f}%.\n"
        f"- Test structural wrong-edge coverage: "
        f"{100*report['coverage']['test']['wrong_edge_coverage']:.2f}%.\n"
        f"- Album bootstrap 95% CI: "
        f"[{report['test']['bootstrap']['delta_ci95'][0]:+.4f}, "
        f"{report['test']['bootstrap']['delta_ci95'][1]:+.4f}]pt; "
        f"p={report['test']['bootstrap']['cluster_bootstrap_p']:.4f}.\n\n"
        "Selected arbitration configuration:\n\n"
        f"```json\n{json.dumps(selected, ensure_ascii=False, indent=2)}\n```\n",
        encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("protocol", "coverage", "selected", "validation", "test")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
