"""Coverage expansion: evidence proposal as a third candidate-closed GoHC view."""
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
import experiment_candidate_hypergraph_rule_correction as correction
import experiment_cycle_related_union_test as union_test
import experiment_pipa_evidence_gohc_fusion as evidence_exp
import experiment_related_pair_consensus as related


def _structure(rows, train_rows):
    paths_train = chc.enumerate_cycle_paths(train_rows, max_hops=3)
    paths_eval = chc.enumerate_cycle_paths(rows, max_hops=3)
    rules, prior = chc.mine_composition_rules(train_rows, paths_train, smoothing=2.0)
    profiles = chc.build_cycle_profile(rows, paths_eval, rules, prior,
                                       min_support=3, min_album_support=2,
                                       min_confidence=.60, top_labels=2, max_branches=4)
    frozen = json.loads((settings.OUTPUTS_DIR / "phase10" /
                         "cycle_hyperedge_constraint.json").read_text(encoding="utf-8"))
    return chc.rerank(rows, profiles, **frozen["selected"]["rerank_config"])


def _evidence_branch(rows, edge_records, train_records, evidence_scores):
    pair_scores = evidence_exp._pair_evidence(edge_records, evidence_scores)
    prepared = evidence_exp._rows(rows, pair_scores)
    out = {}
    for key, row in prepared.items():
        out[key] = {**row, "evidence_pred": int(np.argmax(row["evidence_scores"]))}
    return out


def _merge(rows, branches, enabled):
    fields = {"cycle": "cycle_pred", "related": "related_pred", "evidence": "evidence_pred"}
    output, source = {}, Counter()
    for key, row in rows.items():
        base = row.get("hyper_pred")
        proposals = [branches[name][key].get(fields[name]) for name in enabled]
        changed = [x for x in proposals if x != base]
        unique = set(changed)
        if len(unique) == 1:
            pred = changed[0]
            source["agreement" if len(changed) > 1 else "single"] += 1
        elif len(unique) > 1:
            pred = base
            source["conflict"] += 1
        else:
            pred = base
            source["unchanged"] += 1
        output[key] = {**row, "corrected_pred": pred}
    return output, dict(source)


def _metrics(rows):
    return {**correction._accuracy(rows, "corrected_pred"), **correction._shift(rows)}


def main():
    traced = related._setup()
    edges, albums = evidence_exp._load_edges()
    train_ids, val_ids, test_ids = evidence_exp._split(albums)
    train_records = [x for x in edges if x["album"] in train_ids]
    val_records = [x for x in edges if x["album"] in val_ids]
    test_records = [x for x in edges if x["album"] in test_ids]

    val_evidence = evidence_exp._fit(train_records, val_records)
    test_evidence = evidence_exp._fit(train_records + val_records, test_records)
    branches = {}
    for split, records, fit_rows, scores in (
            ("val", val_records, traced["train"], val_evidence),
            ("test", test_records, {**traced["train"], **traced["val"]}, test_evidence)):
        branches[split] = {
            "cycle": _structure(traced[split], fit_rows),
            "related": related._apply(related._consensus(traced[split], retrieval_limit=4),
                                       gamma=.20, margin_limit=.20)[0],
            "evidence": _evidence_branch(traced[split], records, [], scores),
        }

    catalogs = []
    options = (("cycle", "related"), ("cycle", "evidence"),
               ("related", "evidence"), ("cycle", "related", "evidence"))
    for enabled in options:
        rows, source = _merge(traced["val"], branches["val"], enabled)
        catalogs.append({"enabled": list(enabled), **_metrics(rows), "sources": source})
    selected = max(catalogs, key=lambda x: (x["accuracy"], x["attempt_precision"],
                                             -x["break_edges"], -len(x["enabled"])))
    test_rows, source = _merge(traced["test"], branches["test"], selected["enabled"])
    baseline = correction._accuracy(traced["test"], "hyper_pred")
    test = _metrics(test_rows)
    test["delta_pt"] = test["accuracy"] - baseline["accuracy"]
    report = {
        "method": "GoHC coverage expansion with evidence proposal",
        "protocol": {"selection": "validation only", "candidate_closed": True,
                     "target_excluded": True, "test_status": "diagnostic"},
        "baseline": baseline, "validation_catalog": catalogs, "selected": selected,
        "test": {**test, "sources": source},
        "coverage": {"validation_changed_pairs": selected["changed_pairs"],
                     "test_changed_pairs": test["changed_pairs"],
                     "test_pair_rate": test["changed_pairs"] / len(traced["test"])},
    }
    out = settings.ensure_outputs("phase10")
    (out / "pipa_gohc_coverage_expansion.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "pipa_gohc_coverage_expansion.md").write_text(
        "# PIPA GoHC coverage expansion\n\n"
        f"Validation selected `{selected['enabled']}`.\n\n"
        f"Test diagnostic: {test['accuracy']:.4f}% ({test['delta_pt']:+.4f}pt), "
        f"{test['fix_edges']} fix / {test['break_edges']} break, "
        f"changed pair rate {100*report['coverage']['test_pair_rate']:.2f}%.\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
