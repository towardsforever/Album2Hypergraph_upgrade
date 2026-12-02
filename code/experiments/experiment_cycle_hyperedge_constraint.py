"""Exploratory train-GT soft-cycle correction over the GoH pair graph."""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as rpc
from experiments.experiment_gpcc import _load_cache


def _accuracy(rows, pred_key):
    correct = total = 0
    for row in rows.values():
        for gt in row.get("gt") or []:
            total += 1
            correct += int(row.get(pred_key) == gt)
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total}


def _shift(before, after):
    fixed = broken = changed_pairs = 0
    for key, row in before.items():
        old, new = row.get("hyper_pred"), after[key].get("cycle_pred")
        changed_pairs += int(old != new)
        for gt in row.get("gt") or []:
            fixed += int(old != gt and new == gt)
            broken += int(old == gt and new != gt)
    n = fixed + broken
    tail = (sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / 2 ** n
            if n else 0.5)
    return {"fix_edges": fixed, "break_edges": broken,
            "net_edges": fixed - broken, "changed_pairs": changed_pairs,
            "attempt_precision": fixed / n if n else 0.0,
            "mcnemar_p": min(1.0, 2.0 * tail)}


def _evaluate(rows, profiles, config):
    corrected = chc.rerank(rows, profiles, **config)
    return corrected, _accuracy(corrected, "cycle_pred"), _shift(rows, corrected)


def _derive_family_weights(rows, profiles, config):
    """Downweight families whose validation replacements break too often."""
    trial = chc.rerank(rows, profiles, **config)
    totals = Counter()
    breaks = Counter()
    for key, row in rows.items():
        old, new = row.get("hyper_pred"), trial[key].get("cycle_pred")
        if old == new:
            continue
        family = chc.relation_family(new)
        for gt in row.get("gt") or []:
            totals[family] += 1
            breaks[family] += int(old == gt and new != gt)
    # Shrink the empirical rate toward 0.5; small validation families must not
    # create an aggressive dataset-specific gate.
    weights = {
        family: max(0.80, min(1.05,
            1.05 - 0.25 * ((breaks[family] + 2.0) / (totals[family] + 4.0))))
        for family in totals
    }
    return weights, {family: {"breaks": breaks[family], "attempts": totals[family],
                              "break_rate": breaks[family] / totals[family]}
                     for family in totals}


def _oracle(rows, profiles):
    base_correct = rule_correct = candidate_correct = free_correct = total = 0
    gain_pairs = 0
    for key, row in rows.items():
        counts = Counter(int(x) for x in (row.get("gt") or []))
        total += sum(counts.values())
        base = counts.get(row.get("hyper_pred"), 0)
        supported = set(int(x) for x in (profiles[key].get("supported_heads") or []))
        base_set = ({int(row["hyper_pred"])} if row.get("hyper_pred") is not None else set())
        rule_best = max([counts.get(x, 0) for x in supported | base_set] or [base])
        candidate_best = max([counts.get(int(x), 0)
                              for x in (row.get("candidate_labels") or [])] or [base])
        free_best = max(counts.values(), default=0)
        base_correct += base
        rule_correct += rule_best
        candidate_correct += max(base, candidate_best)
        free_correct += free_best
        gain_pairs += int(rule_best > base)
    def item(correct):
        return {"correct": correct, "accuracy": 100.0 * correct / total,
                "delta_pt": 100.0 * (correct - base_correct) / total}
    return {"base": item(base_correct), "rule_action": item(rule_correct),
            "candidate": item(candidate_correct), "single_pair_label": item(free_correct),
            "pairs_with_positive_rule_gain": gain_pairs, "total": total}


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
                    new += int(corrected.get("cycle_pred") == gt)
        deltas.append(100.0 * (new - old) / total if total else 0.0)
    ordered = sorted(deltas)
    return {"delta_ci95": [ordered[int(.025 * repeats)],
                            ordered[min(repeats - 1, int(.975 * repeats))]],
            "cluster_bootstrap_p": min(1.0, 2.0 * min(
                sum(x <= 0 for x in deltas) / repeats,
                sum(x >= 0 for x in deltas) / repeats)),
            "repeats": repeats, "unit": "album"}


def main():
    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    # Attach the frozen retrieval view so cycle branches can use real
    # hyperedge IDs rather than a topology proxy. No labels are read here.
    for split in ("train", "val", "test"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            raw = cache.get(key) or {}
            view = raw.get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []
    paths = {split: chc.enumerate_cycle_paths(data[split], max_hops=3)
             for split in ("train", "val", "test")}
    rules, prior = chc.mine_composition_rules(data["train"], paths["train"])

    profile_catalog = []
    for min_support, min_album_support, min_confidence, max_branches in product(
            (3, 5, 10), (2, 3), (0.40, 0.50, 0.60), (2, 4)):
        profile_cfg = {
            "min_support": min_support,
            "min_album_support": min_album_support,
            "min_confidence": min_confidence,
            "top_labels": 2,
            "max_branches": max_branches,
        }
        profiles = chc.build_cycle_profile(
            data["val"], paths["val"], rules, prior, **profile_cfg)
        for alpha, replacement_alpha, confirmation_alpha, min_independent, structural_margin in product(
                (0.25, 0.40, 0.55, 0.70), (0.55, 0.75, 0.90),
                (0.10, 0.25), (2,), (0.02, 0.05, 0.10)):
            rerank_cfg = {"alpha": alpha, "replacement_alpha": replacement_alpha,
                          "confirmation_alpha": confirmation_alpha,
                          "min_independent": min_independent,
                          "structural_margin": structural_margin}
            family_weights, family_diagnostics = _derive_family_weights(
                data["val"], profiles, rerank_cfg)
            rerank_cfg["family_weights"] = family_weights
            _, metric, shift = _evaluate(data["val"], profiles, rerank_cfg)
            profile_catalog.append({"profile_config": profile_cfg,
                                    "rerank_config": rerank_cfg,
                                    "family_diagnostics": family_diagnostics,
                                    "accuracy": metric["accuracy"], **shift})
    selected = max(profile_catalog, key=lambda x: (
        x["accuracy"], x["attempt_precision"], -x["break_edges"],
        -x["changed_pairs"]))

    val_profiles = chc.build_cycle_profile(
        data["val"], paths["val"], rules, prior, **selected["profile_config"])
    test_profiles = chc.build_cycle_profile(
        data["test"], paths["test"], rules, prior, **selected["profile_config"])
    corrected_val, val_metric, val_shift = _evaluate(
        data["val"], val_profiles, selected["rerank_config"])
    corrected_test, test_metric, test_shift = _evaluate(
        data["test"], test_profiles, selected["rerank_config"])
    deleted = chc.rerank(data["test"], {}, **selected["rerank_config"])
    base_test = _accuracy(data["test"], "hyper_pred")
    report = {
        "method": "train-GT soft cycle constraint over GoH pair graph",
        "protocol": {
            "rule_source": "train albums GT only",
            "selection": "validation albums only",
            "test_status": "exploratory audit; previously inspected test set",
            "target_excluded": True,
            "candidate_closed": True,
            "cycles": "triangles and quadrilaterals (2/3-hop alternate paths)",
        },
        "rules": {"count": len(rules),
                  "order_hist": dict(Counter(len(k) for k in rules))},
        "coverage": {split: {
            "pairs": len(data[split]),
            "pairs_with_paths": sum(bool(paths[split].get(k)) for k in data[split]),
            "path_instances": sum(len(x) for x in paths[split].values()),
        } for split in ("train", "val", "test")},
        "selected": selected,
        "validation": {**val_metric, **val_shift},
        "test_base": base_test,
        "test": {**test_metric, **test_shift,
                 "delta_pt": test_metric["accuracy"] - base_test["accuracy"]},
        "test_oracle": _oracle(data["test"], test_profiles),
        "selected_family_diagnostics": selected.get("family_diagnostics", {}),
        "deleted_evidence_control": _accuracy(deleted, "cycle_pred"),
        "album_bootstrap": _bootstrap(data["test"], corrected_test),
        "validation_catalog": profile_catalog,
    }
    out = settings.ensure_outputs("phase10")
    (out / "cycle_hyperedge_constraint.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "protocol", "rules", "coverage", "selected", "validation",
        "test_base", "test", "test_oracle", "deleted_evidence_control",
        "album_bootstrap")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
