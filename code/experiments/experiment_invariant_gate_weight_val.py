"""Validation-only sensitivity pilot for source-constraint gates and weight."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(Path(__file__).parent)]

from config import settings
from models import invariant_source_constraint as isc
import experiment_related_pair_consensus as rpc
from experiment_gpcc import _load_cache


def measure(rows):
    total = correct = fixed = broken = changed = applied = 0
    changed_pairs = []
    for key, row in rows.items():
        old, new = row["hyper_pred"], row["invariant_pred"]
        applied += bool(row["invariant_applied"])
        if old != new:
            changed += 1
            changed_pairs.append([key[0], list(key[1])])
        for gt in row.get("gt") or []:
            total += 1
            correct += new == gt
            fixed += old != gt and new == gt
            broken += old == gt and new != gt
    return {
        "accuracy": 100.0 * correct / total,
        "correct": correct,
        "total": total,
        "applied_pairs": applied,
        "changed_pairs": changed,
        "fix_edges": fixed,
        "break_edges": broken,
        "net_edges": fixed - broken,
        "changed_pair_keys": changed_pairs,
    }


def main():
    data = rpc._setup()
    val = data["val"]
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    _, cache = _load_cache(splits["val"])

    # Freeze the profile construction used by the preceding invariant-source pilot.
    profile_config = {"overlap": 0.4, "aggregation": "arithmetic", "conflict_penalty": 0.0}
    profiles = {
        key: isc.build_profile(
            row["candidate_labels"],
            ((cache.get(key) or {}).get("hypergraph_view") or {}).get("selected_hyperedges"),
            key[1],
            **profile_config,
        )
        for key, row in val.items()
    }
    base = measure(isc.rerank(val, {}, alpha=0.0))

    regimes = {
        "original_gates": {"min_sources": 2, "stability_gate": 0.5,
                           "agreement_gate": 0.5, "base_margin_limit": 0.2},
        "relaxed_quality_gates": {"min_sources": 2, "stability_gate": 0.0,
                                  "agreement_gate": 0.0, "base_margin_limit": 1.0},
        "single_source_diagnostic": {"min_sources": 1, "stability_gate": 0.0,
                                     "agreement_gate": 0.0, "base_margin_limit": 1.0},
    }
    alphas = [0.25, 0.35, 0.4, 0.5, 0.6, 0.75, 1.0]
    trials = []
    for regime, gates in regimes.items():
        for alpha in alphas:
            result = measure(isc.rerank(val, profiles, alpha=alpha, **gates))
            trials.append({"regime": regime, "alpha": alpha, **gates, **result,
                           "delta_pt": result["accuracy"] - base["accuracy"]})

    disagreement = 0
    disagreement_two_source = 0
    for key, profile in profiles.items():
        scores = profile.get("scores") or {}
        if scores and max(scores, key=scores.get) != val[key]["hyper_pred"]:
            disagreement += 1
            disagreement_two_source += profile["n_sources"] >= 2

    report = {
        "scope": "validation only; test not loaded",
        "profile_config": profile_config,
        "baseline": base,
        "coverage": {
            "query_pairs": len(val),
            "pairs_with_one_source": sum(p["n_sources"] >= 1 for p in profiles.values()),
            "pairs_with_two_sources": sum(p["n_sources"] >= 2 for p in profiles.values()),
            "structure_disagrees_with_goh": disagreement,
            "two_source_structure_disagrees_with_goh": disagreement_two_source,
        },
        "trials": trials,
        "best_by_regime": {
            regime: max((t for t in trials if t["regime"] == regime),
                        key=lambda t: (t["accuracy"], -t["break_edges"], -t["alpha"]))
            for regime in regimes
        },
    }
    out = settings.ensure_outputs("phase10") / "invariant_gate_weight_val.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))


if __name__ == "__main__":
    main()
