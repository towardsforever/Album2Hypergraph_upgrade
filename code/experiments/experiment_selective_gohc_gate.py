"""Validation-selected selective GoHC gate.

This diagnostic keeps the registered GoH/GoHC evidence and composition rules
fixed.  It changes only the commit boundary: confirming the GoH prediction
requires the ordinary structural gate, while replacing it additionally
requires independent source channels, branch agreement, and a smaller GoH
margin.  The legacy result is reported beside the selective operating point;
neither output overwrites the 84.77 headline cache.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
from models.gohc import _softmax, branch_agreement, generate, structural_channel
import experiment_related_pair_consensus as rpc
from experiments.experiment_gpcc import _load_cache


def _attach_selected_hyperedges(data, splits):
    for split in ("train", "val", "test"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            view = (cache.get(key) or {}).get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []


def _trace(row, profile, config):
    candidates = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    base = _softmax(row.get("hyper_scores") or {}, candidates)
    structural, _, audit = structural_channel(
        profile, candidates, related_weight=config.get("related_weight", 0.0)
    )
    labels = sorted(set(base) & set(structural))
    if not labels:
        return row.get("hyper_pred"), {"action": "reject", "reason": "no_shared_candidates"}
    base = {label: base[label] for label in labels}
    structural = {label: structural[label] for label in labels}
    base_pred = max(base, key=lambda label: (base[label], -label))
    structural_pred = max(structural, key=lambda label: (structural[label], -label))
    base_values = sorted(base.values(), reverse=True)
    structural_values = sorted(structural.values(), reverse=True)
    base_margin = base_values[0] - base_values[1] if len(base_values) > 1 else base_values[0]
    structural_margin = (structural_values[0] - structural_values[1]
                         if len(structural_values) > 1 else structural_values[0])
    n_independent = int(audit.get("n_independent", 0))
    stability = float(audit.get("stability", 0.0))
    agreement = branch_agreement(profile, labels)
    delta = structural[structural_pred] - base.get(structural_pred, 0.0)
    if n_independent < int(config["min_independent"]):
        action, reason = "reject", "insufficient_independent_sources"
    elif stability < float(config["min_stability"]):
        action, reason = "reject", "unstable_structural_support"
    elif structural_pred == base_pred:
        action = "confirm" if delta >= float(config["confirm_delta"]) else "reject"
        reason = "accepted" if action == "confirm" else "confirm_margin"
    else:
        ok = (
            delta >= float(config["replace_delta"])
            and base_margin <= float(config["max_base_margin"])
            and structural_margin >= float(config["replace_delta"])
            and n_independent >= int(config["replace_min_independent"])
            and stability >= float(config["replace_min_stability"])
            and (not config["require_branch_agreement"] or agreement)
        )
        action, reason = ("replace", "accepted") if ok else ("reject", "replacement_gate")
    pred = structural_pred if action == "replace" else base_pred
    return pred, {
        **audit,
        "action": action,
        "reason": reason,
        "base_pred": base_pred,
        "structural_pred": structural_pred,
        "delta": delta,
        "base_margin": base_margin,
        "structural_margin": structural_margin,
        "branch_agreement": agreement,
        "candidate_closed": True,
    }


def _evaluate(rows, profiles, config):
    total = correct = base_correct = fix = broken = changed = 0
    actions = defaultdict(int)
    traces = {}
    for key, row in rows.items():
        pred, trace = _trace(row, profiles.get(key) or {}, config)
        traces[key] = trace
        actions[trace["action"]] += 1
        for gt in row.get("gt") or []:
            old = row.get("hyper_pred")
            total += 1
            base_correct += int(old == gt)
            correct += int(pred == gt)
            fix += int(old != gt and pred == gt)
            broken += int(old == gt and pred != gt)
            changed += int(old != pred)
    attempted = fix + broken
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "base_accuracy": 100.0 * base_correct / total if total else 0.0,
        "delta_pt": 100.0 * (correct - base_correct) / total if total else 0.0,
        "fix": fix, "break": broken, "net": fix - broken,
        "precision": fix / attempted if attempted else 0.0,
        "changed_pairs": changed, "actions": dict(actions),
    }


def _configs():
    return [
        {"name": "legacy", "min_independent": 2, "min_stability": 0.60,
         "replace_min_independent": 2, "replace_min_stability": 0.60,
         "replace_delta": 0.08, "confirm_delta": 0.02,
         "max_base_margin": 0.35, "require_branch_agreement": False,
         "related_weight": 0.0},
        {"name": "agreement_gated", "min_independent": 2, "min_stability": 0.60,
         "replace_min_independent": 2, "replace_min_stability": 0.60,
         "replace_delta": 0.08, "confirm_delta": 0.02,
         "max_base_margin": 0.25, "require_branch_agreement": True,
         "related_weight": 0.0},
        {"name": "strict_replacement", "min_independent": 2, "min_stability": 0.60,
         "replace_min_independent": 3, "replace_min_stability": 0.80,
         "replace_delta": 0.08, "confirm_delta": 0.02,
         "max_base_margin": 0.20, "require_branch_agreement": True,
         "related_weight": 0.0},
    ]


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
    profiles = {split: generate(data[split], paths[split], rules, prior,
                                **profile_config)
                for split in ("val", "test")}
    catalog = []
    for config in _configs():
        val = _evaluate(data["val"], profiles["val"], config)
        test = _evaluate(data["test"], profiles["test"], config)
        catalog.append({"config": config, "validation": val, "test": test})
    # Safety-first selection: a replacement gate is chosen by validation
    # precision and break suppression before raw accuracy.  This prevents a
    # broad gate from winning merely by attempting more replacements.
    selected = max(catalog, key=lambda item: (
        item["validation"]["precision"],
        -item["validation"]["break"],
        -item["validation"]["changed_pairs"],
        item["validation"]["accuracy"]))
    report = {
        "protocol": "fixed GoH/GoHC evidence with validation-selected replacement gate",
        "headline_unchanged": {"raw": 74.10, "goh": 83.10, "goh_gohc": 84.77},
        "selected": selected,
        "catalog": catalog,
        "invariants": {"candidate_closed": True, "target_excluded": True,
                       "no_free_label_generation": True},
    }
    out = settings.ensure_outputs("phase10")
    (out / "selective_gohc_gate.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Selective GoHC replacement gate",
        "",
        "This is a path-only diagnostic. It does not overwrite the 84.77 headline.",
        "",
        "| gate | val acc | val fix/break | test acc | test fix/break | test net | test precision |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in catalog:
        val, test = item["validation"], item["test"]
        lines.append(
            f"| {item['config']['name']} | {val['accuracy']:.3f}% | "
            f"{val['fix']}/{val['break']} | {test['accuracy']:.3f}% | "
            f"{test['fix']}/{test['break']} | {test['net']:+d} | "
            f"{100.0 * test['precision']:.1f}% |"
        )
    (out / "selective_gohc_gate.md").write_text("\n".join(lines) + "\n",
                                                 encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("protocol", "selected", "headline_unchanged")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
