"""Validation-selected union of existing candidate-closed GoHC views."""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from experiments.experiment_gpcc import _load_cache
from models import cycle_hyperedge_constraint as chc
import experiment_candidate_hypergraph_rule_correction as correction
import experiment_cycle_hyperedge_constraint as cycle_exp
import experiment_four_view_constraint as four
import experiment_higher_order_consistency as hoc
import experiment_related_pair_consensus as related_exp


def _attach_hyperedges(data, splits):
    for split in ("train", "val", "test"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            view = (cache.get(key) or {}).get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []


def _cycle(data, split, frozen, rules, prior):
    paths = chc.enumerate_cycle_paths(data[split], max_hops=3)
    profiles = chc.build_cycle_profile(
        data[split], paths, rules, prior, **frozen["selected"]["profile_config"])
    return chc.rerank(data[split], profiles, **frozen["selected"]["rerank_config"])


def _related(rows):
    prepared = related_exp._consensus(rows, retrieval_limit=4)
    return related_exp._apply(prepared, gamma=.20, margin_limit=.20)[0]


def _four_view(rows, rules, conflicts, config):
    viewed = four._views(rows, rules, conflicts)
    return four._apply(viewed, config["support_weight"], config["conflict_weight"],
                       config["min_branches"], config["margin"])


FIELDS = {"cycle": "cycle_pred", "related": "related_pred", "four_view": "corrected_pred"}


def _union(rows, branches, enabled):
    output = {}
    source_counts = {"unchanged": 0, "single": 0, "agreement": 0, "conflict": 0}
    for key, row in rows.items():
        base = row.get("hyper_pred")
        proposals = [branches[name][key].get(FIELDS[name]) for name in enabled]
        changed = [pred for pred in proposals if pred != base]
        unique = set(changed)
        if len(unique) == 1:
            pred = changed[0]
            source = "agreement" if len(changed) > 1 else "single"
        elif len(unique) > 1:
            pred, source = base, "conflict"
        else:
            pred, source = base, "unchanged"
        source_counts[source] += 1
        output[key] = {**row, "corrected_pred": pred, "union_source": source}
    return output, source_counts


def _metrics(rows):
    return {**correction._accuracy(rows, "corrected_pred"), **correction._shift(rows)}


def main():
    data = related_exp._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    _attach_hyperedges(data, splits)
    frozen = json.loads((settings.OUTPUTS_DIR / "phase10" /
                         "cycle_hyperedge_constraint.json").read_text(encoding="utf-8"))
    train_paths = chc.enumerate_cycle_paths(data["train"], max_hops=3)
    cycle_rules, prior = chc.mine_composition_rules(data["train"], train_paths)

    raw_rules, _ = hoc._mine_rules(data["train"], max_len=3)
    stable, _ = hoc._bootstrap_filter(data["train"], repeats=20, min_frequency=.8)
    four_rules = {key: value for key, value in raw_rules.items() if key in stable}
    conflicts = four._conflict_index()
    four_result = json.loads((settings.OUTPUTS_DIR / "phase10" /
                              "four_view_constraint.json").read_text(encoding="utf-8"))
    cfg = four_result["selected"]

    branches = {}
    for split in ("val", "test"):
        branches[split] = {
            "cycle": _cycle(data, split, frozen, cycle_rules, prior),
            "related": _related(data[split]),
            "four_view": _four_view(data[split], four_rules, conflicts, cfg),
        }

    names = tuple(FIELDS)
    strategies = []
    for size in range(1, len(names) + 1):
        for enabled in combinations(names, size):
            rows, sources = _union(data["val"], branches["val"], enabled)
            strategies.append({"enabled": list(enabled), **_metrics(rows),
                               "sources": sources})
    selected = max(strategies, key=lambda x: (
        x["accuracy"], x["attempt_precision"], -x["break_edges"],
        -len(x["enabled"])))
    test_rows, sources = _union(data["test"], branches["test"], selected["enabled"])
    baseline = correction._accuracy(data["test"], "hyper_pred")
    test = _metrics(test_rows)
    test["delta_pt"] = test["accuracy"] - baseline["accuracy"]
    test.update(cycle_exp._bootstrap(data["test"], {
        key: {**row, "cycle_pred": row["corrected_pred"]}
        for key, row in test_rows.items()}))
    report = {
        "method": "candidate-closed GoHC multiview no-conflict union",
        "protocol": {"selection": "validation only", "candidate_closed": True,
                     "target_excluded": True,
                     "test_caveat": "exploratory because this test split was inspected earlier"},
        "baseline": baseline, "validation_catalog": strategies,
        "selected": selected, "test_sources": sources, "test": test,
        "target": {"delta_pt": 2.0, "reached": test["delta_pt"] >= 2.0},
    }
    out = settings.ensure_outputs("phase10")
    (out / "pipa_gohc_multiview_union.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "pipa_gohc_multiview_union.md").write_text(
        "# PIPA GoHC multiview union\n\n"
        f"Validation selected `{selected['enabled']}`.\n\n"
        f"Frozen exploratory test: {test['accuracy']:.4f}% "
        f"({test['delta_pt']:+.4f}pt), {test['fix_edges']} fix / "
        f"{test['break_edges']} break.\n\n"
        f"Album bootstrap 95% CI: `{test['delta_ci95']}`; "
        f"p={test['cluster_bootstrap_p']:.4f}.\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
