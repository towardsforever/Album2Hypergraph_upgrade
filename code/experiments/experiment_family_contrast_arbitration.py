"""Validation-selected arbitration including relation-family contrast."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA
from models import relation_family_contrast as rfc
import experiment_candidate_hypergraph_rule_correction as tri
import experiment_relation_family_contrast as family_exp
import experiment_related_pair_consensus as rpc
import experiment_semantic_core_plus_consensus as semantic_exp
from experiment_triangle_semantic_ablation import album_bootstrap


STRATEGIES = ("related", "related_semantic", "related_family",
              "related_semantic_family")


def _build_branches(rows, contexts, profiles, margin_threshold):
    consensus = rpc._consensus(rows, retrieval_limit=4)
    related, _ = rpc._apply(consensus, gamma=0.20, margin_limit=0.20)
    semantic = semantic_exp.apply(consensus, beta=0.10, gamma=0.0, margin=0.10)
    family = family_exp._apply(rows, contexts, profiles, LABEL_TO_STR_PIPA, {
        "weight": 0.20, "min_channels": 2, "risk_quantile": 0.10,
        "margin": margin_threshold,
    })
    return related, semantic, family


def _apply_priority(rows, branches, strategy):
    names = strategy.split("_")
    fields = {"related": "related_pred", "semantic": "corrected_pred",
              "family": "corrected_pred"}
    branch_index = {"related": 0, "semantic": 1, "family": 2}
    out = {}
    source_counts = {name: 0 for name in ("related", "semantic", "family")}
    source_counts["unchanged"] = 0
    for key, row in rows.items():
        base = row.get("hyper_pred")
        pred = base
        source = "unchanged"
        for name in names:
            candidate = branches[branch_index[name]][key].get(fields[name])
            if candidate != base:
                pred, source = candidate, name
                break
        source_counts[source] += 1
        out[key] = {**row, "corrected_pred": pred, "arbitration_source": source}
    return out, source_counts


def _metrics(rows):
    return {**tri._accuracy(rows, "corrected_pred"), **tri._shift(rows)}


def main():
    traced = rpc._setup()
    profiles = rfc.fit_profiles(traced["train"], LABEL_TO_STR_PIPA, alpha=1.0)
    contexts = {split: rfc.context_by_third_person(traced[split], LABEL_TO_STR_PIPA)
                for split in ("val", "test")}
    margin_threshold = family_exp._margin_threshold(traced["train"], 0.10)
    branches = {split: _build_branches(
        traced[split], contexts[split], profiles, margin_threshold)
        for split in ("val", "test")}

    validation = []
    for strategy in STRATEGIES:
        rows, sources = _apply_priority(traced["val"], branches["val"], strategy)
        validation.append({"strategy": strategy, **_metrics(rows), "sources": sources})
    selected = max(validation, key=lambda x: (
        x["accuracy"], x["attempt_precision"], -x["break_edges"], -x["changed_pairs"]))

    test_rows, sources = _apply_priority(
        traced["test"], branches["test"], selected["strategy"])
    baseline = tri._accuracy(traced["test"], "hyper_pred")
    test = _metrics(test_rows)
    test["delta_pt"] = test["accuracy"] - baseline["accuracy"]
    test.update(album_bootstrap(test_rows))
    report = {
        "protocol": "branch parameters and priority selected on validation; test frozen",
        "candidate_closed": True,
        "target_edge_excluded_from_family_context": True,
        "baseline": baseline,
        "validation": validation,
        "selected_strategy": selected["strategy"],
        "test_sources": sources,
        "test": test,
    }
    out = settings.ensure_outputs("phase10")
    (out / "family_contrast_arbitration.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
