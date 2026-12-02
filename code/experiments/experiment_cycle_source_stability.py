"""Validation-selected, label-agnostic source-stability gate for GoH cycles."""
from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as rpc
from experiments.experiment_cycle_hyperedge_constraint import _accuracy, _shift
from experiments.experiment_gpcc import _load_cache


def _winner(scores):
    return max(scores, key=lambda x: (scores[x], -x)) if scores else None


def source_stability(profile):
    """Return agreement and leave-one-source-out stability without using labels."""
    branches = profile.get("branches") or []
    aggregate = profile.get("scores") or {}
    target = _winner(aggregate)
    if target is None or not branches:
        return {"agreement": 0.0, "loo_stability": 0.0, "winner_entropy": 1.0}
    winners = [_winner(branch.get("scores") or {}) for branch in branches]
    agreement = sum(x == target for x in winners) / len(winners)
    counts = Counter(x for x in winners if x is not None)
    entropy = 0.0
    if counts and len(counts) > 1:
        import math
        total = sum(counts.values())
        entropy = -sum((n / total) * math.log(n / total) for n in counts.values())
        entropy /= math.log(len(counts))
    stable = 0
    if len(branches) == 1:
        stable = int(winners[0] == target)
    else:
        labels = set(aggregate)
        for removed in range(len(branches)):
            remaining = [b for i, b in enumerate(branches) if i != removed]
            scores = {label: sum(b.get("scores", {}).get(label, 0.0)
                                 for b in remaining) / len(remaining)
                      for label in labels}
            stable += int(_winner(scores) == target)
    return {
        "agreement": agreement,
        "loo_stability": stable / len(branches),
        "winner_entropy": entropy,
    }


def gated_profiles(profiles, *, min_agreement, min_loo, max_entropy,
                   min_sources):
    output = {}
    for key, profile in profiles.items():
        stats = source_stability(profile)
        keep = (profile.get("n_source_channels", 0) >= min_sources
                and stats["agreement"] >= min_agreement
                and stats["loo_stability"] >= min_loo
                and stats["winner_entropy"] <= max_entropy)
        output[key] = {**profile, **stats}
        if not keep:
            output[key]["scores"] = {}
            output[key]["n_independent"] = 0
    return output


def _attach_sources(data, splits):
    for split in ("train", "val", "test"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            view = (cache.get(key) or {}).get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []


def main():
    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    _attach_sources(data, splits)
    paths = {split: chc.enumerate_cycle_paths(data[split], max_hops=3)
             for split in ("train", "val", "test")}
    rules, prior = chc.mine_composition_rules(data["train"], paths["train"])

    # Freeze the existing cycle profile/reranking configuration. Remove the
    # relation-family weights so this gate remains label-name agnostic.
    profile_cfg = {"min_support": 3, "min_album_support": 2,
                   "min_confidence": 0.6, "top_labels": 2, "max_branches": 4}
    rerank_cfg = {"alpha": 0.25, "replacement_alpha": 0.75,
                  "confirmation_alpha": 0.1, "min_independent": 2,
                  "structural_margin": 0.02, "family_weights": None}
    profiles = {split: chc.build_cycle_profile(
        data[split], paths[split], rules, prior, **profile_cfg)
        for split in ("val", "test")}

    catalog = []
    for min_agreement, min_loo, max_entropy, min_sources in product(
            (0.50, 0.67, 1.0), (0.50, 0.75, 1.0), (0.0, 0.5, 1.0), (2, 3)):
        gate = {"min_agreement": min_agreement, "min_loo": min_loo,
                "max_entropy": max_entropy, "min_sources": min_sources}
        gp = gated_profiles(profiles["val"], **gate)
        corrected = chc.rerank(data["val"], gp, **rerank_cfg)
        metric = _accuracy(corrected, "cycle_pred")
        shift = _shift(data["val"], corrected)
        catalog.append({"gate": gate, **metric, **shift})
    selected = max(catalog, key=lambda x: (
        x["accuracy"], x["attempt_precision"], -x["break_edges"],
        -x["changed_pairs"], x["gate"]["min_sources"]))

    gp = gated_profiles(profiles["test"], **selected["gate"])
    corrected = chc.rerank(data["test"], gp, **rerank_cfg)
    base = _accuracy(data["test"], "hyper_pred")
    metric = _accuracy(corrected, "cycle_pred")
    shift = _shift(data["test"], corrected)
    kept = sum(bool(p.get("scores")) for p in gp.values())
    report = {
        "method": "label-agnostic leave-one-source-out stability gate",
        "protocol": {"selection": "validation only", "test_frozen": True,
                     "relation_family_weights": False,
                     "target_edge_excluded": True, "candidate_closed": True},
        "profile_config": profile_cfg,
        "rerank_config": rerank_cfg,
        "selected": selected,
        "test_base": base,
        "test": {**metric, **shift,
                 "delta_pt": metric["accuracy"] - base["accuracy"]},
        "coverage": {"kept_pairs": kept, "total_pairs": len(gp),
                     "rate": kept / len(gp) if gp else 0.0},
        "validation_catalog": catalog,
    }
    out = settings.ensure_outputs("phase10")
    (out / "cycle_source_stability.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "protocol", "selected", "test_base", "test", "coverage")},
        ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
