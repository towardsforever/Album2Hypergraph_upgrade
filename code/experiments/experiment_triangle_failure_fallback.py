"""Robustness test: triangle fallback for hypergraph-inference degradation.

The fallback retains album-level top-k candidate aggregation, so this is not a
complete GoH-construction outage. Hyperparameters are chosen on validation
and frozen before all test severities are evaluated.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import triangle_fallback
import experiment_candidate_hypergraph_rule_correction as tri
import experiment_related_pair_consensus as rpc


SEVERITIES = (0.0, 0.25, 0.50, 0.75, 1.0)
SEEDS = (42, 43, 44, 45, 46)


def _album_view(rows):
    """Expose album candidate aggregation through the triangle hit interface."""
    return {
        key: {
            **row,
            "hyper_scores": dict(row.get("base_scores") or {}),
            "hyper_pred": row.get("base_pred"),
            "hyper_top": float(row.get("base_top", 0.0)),
            "hyper_margin": float(row.get("base_margin", 0.0)),
        }
        for key, row in rows.items()
    }


def _album_triangle_hits(rows, rules):
    album_rows = _album_view(rows)
    return tri._rule_hits(album_rows, rules)


def _failed_albums(rows, severity, seed):
    albums = sorted({str(key[0]) for key in rows})
    if severity <= 0:
        return set()
    if severity >= 1:
        return set(albums)
    shuffled = list(albums)
    random.Random(seed).shuffle(shuffled)
    return set(shuffled[:round(float(severity) * len(shuffled))])


def _no_triangle(rows, failed):
    return triangle_fallback.apply(
        rows, {}, failed, beta=0.0, margin_limit=0.0,
        min_hits=1, min_strength=1.0,
    )


def _metrics(rows):
    return {**tri._accuracy(rows, "corrected_pred"),
            **tri._shift(rows, before_key="hyper_pred", after_key="corrected_pred"),
            "failed_pairs": sum(bool(row.get("hypergraph_inference_failed"))
                                for row in rows.values()),
            "fallback_pairs": sum(bool(row.get("triangle_fallback_applied"))
                                  for row in rows.values())}


def _paired_shift(before_rows, after_rows):
    fixed = broken = 0
    for key, before in before_rows.items():
        after = after_rows[key]
        for gt in before.get("gt", []):
            was_correct = before.get("corrected_pred") == gt
            is_correct = after.get("corrected_pred") == gt
            fixed += int(not was_correct and is_correct)
            broken += int(was_correct and not is_correct)
    n = fixed + broken
    tail = (sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / (2 ** n)
            if n else 0.5)
    return {"fix_edges": fixed, "break_edges": broken,
            "net_edges": fixed - broken,
            "attempt_precision": fixed / n if n else 0.0,
            "edge_mcnemar_p_descriptive": min(1.0, 2.0 * tail)}


def _paired_album_bootstrap(base_rows, fallback_rows, repeats=5000, seed=42):
    by_album = defaultdict(list)
    for key, row in base_rows.items():
        by_album[str(key[0])].append((row, fallback_rows[key]))
    albums = sorted(by_album)
    rng = random.Random(seed)
    deltas = []
    for _ in range(repeats):
        base_correct = fallback_correct = total = 0
        for _ in albums:
            album = albums[rng.randrange(len(albums))]
            for base, fallback in by_album[album]:
                for gt in base.get("gt", []):
                    total += 1
                    base_correct += int(base.get("corrected_pred") == gt)
                    fallback_correct += int(fallback.get("corrected_pred") == gt)
        deltas.append(100.0 * (fallback_correct - base_correct) / total if total else 0.0)
    ordered = sorted(deltas)
    return {
        "delta_ci95": [ordered[int(0.025 * repeats)],
                       ordered[min(repeats - 1, int(0.975 * repeats))]],
        "cluster_bootstrap_p": min(
            1.0, 2.0 * min(sum(x <= 0 for x in deltas) / repeats,
                           sum(x >= 0 for x in deltas) / repeats)),
        "unit": "album", "repeats": repeats,
    }


def _select_config(val_rows, val_hits):
    all_failed = {key[0] for key in val_rows}
    catalog = []
    for config in tri._config_catalog():
        corrected = triangle_fallback.apply(val_rows, val_hits, all_failed, **config)
        metric = _metrics(corrected)
        catalog.append({"config": config, **metric})
    selected = max(catalog, key=lambda item: (
        item["accuracy"], item["attempt_precision"],
        -item["break_edges"], -item["fallback_pairs"]))
    return selected, catalog


def main():
    traced = rpc._setup()
    rules, rules_doc = tri._load_rules()
    hits = {split: _album_triangle_hits(traced[split], rules)
            for split in ("val", "test")}
    selected, catalog = _select_config(traced["val"], hits["val"])

    rows = []
    paired_reference = None
    for severity in SEVERITIES:
        seed_rows = []
        for seed in SEEDS:
            failed = _failed_albums(traced["test"], severity, seed)
            base = _no_triangle(traced["test"], failed)
            fallback = triangle_fallback.apply(
                traced["test"], hits["test"], failed, **selected["config"])
            base_metric, fallback_metric = _metrics(base), _metrics(fallback)
            seed_rows.append({
                "seed": seed,
                "failed_albums": len(failed),
                "without_fallback": base_metric,
                "with_triangle_fallback": fallback_metric,
                "fallback_effect": _paired_shift(base, fallback),
                "recovery_pt": fallback_metric["accuracy"] - base_metric["accuracy"],
            })
            if severity == 1.0 and seed == 42:
                paired_reference = _paired_album_bootstrap(base, fallback)
        base_acc = [x["without_fallback"]["accuracy"] for x in seed_rows]
        fallback_acc = [x["with_triangle_fallback"]["accuracy"] for x in seed_rows]
        recovery = [x["recovery_pt"] for x in seed_rows]
        rows.append({
            "severity": severity,
            "without_fallback_mean": statistics.mean(base_acc),
            "with_triangle_fallback_mean": statistics.mean(fallback_acc),
            "recovery_mean_pt": statistics.mean(recovery),
            "recovery_std_pt": statistics.pstdev(recovery),
            "seed_rows": seed_rows,
        })

    clean_accuracy = rows[0]["without_fallback_mean"]
    for row in rows:
        drop = clean_accuracy - row["without_fallback_mean"]
        row["drop_without_fallback_pt"] = drop
        row["drop_with_fallback_pt"] = clean_accuracy - row["with_triangle_fallback_mean"]
        row["drop_recovery_rate"] = (row["recovery_mean_pt"] / drop if drop > 0 else None)

    report = {
        "hypothesis": "album-candidate triangles recover accuracy when hypergraph reliability inference is unavailable",
        "protocol": {
            "failure_unit": "album",
            "severities": list(SEVERITIES),
            "seeds": list(SEEDS),
            "selection": "full-outage validation only; frozen for test",
            "failure_scope": "hypergraph topology/reliability inference; top-k aggregation retained",
            "not_modeled": "complete GoH construction failure",
            "triangle_evidence": "retained album top-k candidate aggregation; independent of hypergraph reliability scores",
            "candidate_closed": True,
            "rule_source": rules_doc.get("meta", {}).get("source"),
        },
        "clean_goh": tri._accuracy(traced["test"], "hyper_pred"),
        "album_only": tri._accuracy(traced["test"], "base_pred"),
        "selected_validation": selected,
        "robustness": rows,
        "full_outage_paired_inference": paired_reference,
        "validation_catalog": catalog,
    }
    out = settings.ensure_outputs("phase10")
    (out / "triangle_failure_fallback.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "protocol", "clean_goh", "album_only", "selected_validation",
        "robustness", "full_outage_paired_inference")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
