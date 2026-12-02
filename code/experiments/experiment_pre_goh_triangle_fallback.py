"""True GoH-outage fallback using only raw per-photo MLLM candidates."""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from config.label_maps import STR_TO_LABEL_PIPA
from graph.evidence_filter import soft_distribution
from models import photo_triangle_fallback
import experiment_candidate_hypergraph_rule_correction as tri
import experiment_related_pair_consensus as rpc


SEVERITIES = (0.0, 0.25, 0.50, 0.75, 1.0)
SEEDS = (42, 43, 44, 45, 46)


def _config_catalog():
    """Small grid matched to the raw top-k score scale, including a no-op."""
    yield {"beta": 0.0, "margin_limit": 1.0,
           "min_hits": 1, "min_strength": 0.1}
    for beta, margin_limit, min_hits, min_strength in product(
            (0.30, 0.50, 0.75, 1.00),
            (0.40, 0.50, 0.55, 0.65, 0.75, 1.00),
            (1, 2), (0.10, 0.20, 0.50)):
        yield {"beta": beta, "margin_limit": margin_limit,
               "min_hits": min_hits, "min_strength": min_strength}


def _normalise(values):
    total = sum(float(v) for v in values.values())
    return {int(k): float(v) / total for k, v in values.items()} if total else {}


def _margin(scores):
    ranked = sorted(scores.values(), reverse=True)
    return ranked[0] - ranked[1] if len(ranked) > 1 else (ranked[0] if ranked else 0.0)


def _load_raw_rows(album_ids):
    rows = {}
    with settings.PIPA_JSONL.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            doc = json.loads(line)
            album = str(doc["album_id"])
            if album not in album_ids or not isinstance(doc.get("ground_truth"), int):
                continue
            candidates = [(item.get("relation"), item.get("confidence", ""))
                          for item in (doc.get("pseudo_labels") or [])[:3]]
            scores = _normalise(soft_distribution(candidates, mode="top3"))
            top_name = candidates[0][0] if candidates else None
            top1 = STR_TO_LABEL_PIPA.get(top_name)
            local_pred = max(scores, key=lambda x: (scores[x], -x)) if scores else None
            edge_id = str(doc.get("edge_id") or f"line-{line_no}")
            rows[edge_id] = {
                "edge_id": edge_id, "album": album, "photo": str(doc["photo_id"]),
                "pair": tuple(sorted((str(doc["person1_id"]), str(doc["person2_id"])))),
                "gt": int(doc["ground_truth"]), "top1_pred": top1,
                "local_pred": local_pred, "local_scores": scores,
                "candidate_labels": list(scores),
                "local_top": max(scores.values(), default=0.0),
                "local_margin": _margin(scores),
            }
    return rows


def _metrics(rows, pred_key):
    total = len(rows)
    correct = sum(row.get(pred_key) == row["gt"] for row in rows.values())
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total}


def _shift(before, after, before_key="local_pred", after_key="corrected_pred"):
    fixed = broken = changed = 0
    for edge_id, row in before.items():
        pred_before = row.get(before_key)
        pred_after = after[edge_id].get(after_key)
        fixed += int(pred_before != row["gt"] and pred_after == row["gt"])
        broken += int(pred_before == row["gt"] and pred_after != row["gt"])
        changed += int(pred_before != pred_after)
    n = fixed + broken
    tail = (sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / (2 ** n)
            if n else 0.5)
    return {"fix_edges": fixed, "break_edges": broken, "net_edges": fixed - broken,
            "changed_edges": changed, "attempt_precision": fixed / n if n else 0.0,
            "mcnemar_p": min(1.0, 2.0 * tail)}


def _bootstrap(before, after, repeats=5000, seed=42):
    by_album = defaultdict(list)
    for edge_id, row in before.items():
        by_album[row["album"]].append((row, after[edge_id]))
    albums = sorted(by_album)
    rng = random.Random(seed)
    deltas = []
    for _ in range(repeats):
        cb = ca = total = 0
        for _ in albums:
            album = albums[rng.randrange(len(albums))]
            for base, corrected in by_album[album]:
                total += 1
                cb += int(base["local_pred"] == base["gt"])
                ca += int(corrected["corrected_pred"] == base["gt"])
        deltas.append(100.0 * (ca - cb) / total if total else 0.0)
    ordered = sorted(deltas)
    return {"delta_ci95": [ordered[int(0.025 * repeats)],
                           ordered[min(repeats - 1, int(0.975 * repeats))]],
            "cluster_bootstrap_p": min(
                1.0, 2.0 * min(sum(x <= 0 for x in deltas) / repeats,
                               sum(x >= 0 for x in deltas) / repeats)),
            "unit": "album", "repeats": repeats}


def _select(val_rows, val_hits):
    catalog = []
    for config in _config_catalog():
        corrected = photo_triangle_fallback.apply(val_rows, val_hits, **config)
        metric = _metrics(corrected, "corrected_pred")
        shift = _shift(val_rows, corrected)
        applied = sum(row["triangle_applied"] for row in corrected.values())
        catalog.append({"config": config, **metric, **shift, "applied_edges": applied})
    selected = max(catalog, key=lambda x: (
        x["accuracy"], x["attempt_precision"], -x["break_edges"], -x["applied_edges"]))
    return selected, catalog


def _coverage_diagnostics(rows, hits):
    covered = [edge_id for edge_id in rows if hits.get(edge_id)]
    wrong = [edge_id for edge_id in covered
             if rows[edge_id]["local_pred"] != rows[edge_id]["gt"]]
    candidate_recoverable = [edge_id for edge_id in wrong
                             if rows[edge_id]["gt"] in rows[edge_id]["candidate_labels"]]
    rule_supports_gt = [edge_id for edge_id in candidate_recoverable
                        if any(int(hit["head"]) == rows[edge_id]["gt"]
                               for hit in hits[edge_id])]
    conflicts = [edge_id for edge_id in covered
                 if any(int(hit["head"]) != rows[edge_id]["local_pred"]
                        for hit in hits[edge_id])]
    total = len(rows) or 1
    return {
        "total_edges": len(rows),
        "edges_with_hits": len(covered),
        "hit_coverage": len(covered) / total,
        "wrong_edges_with_hits": len(wrong),
        "wrong_edges_candidate_recoverable": len(candidate_recoverable),
        "wrong_edges_with_rule_support_for_gt": len(rule_supports_gt),
        "edges_where_rule_conflicts_with_local_pred": len(conflicts),
    }


def _failed_albums(rows, severity, seed):
    albums = sorted({row["album"] for row in rows.values()})
    if severity <= 0:
        return set()
    if severity >= 1:
        return set(albums)
    shuffled = list(albums)
    random.Random(seed).shuffle(shuffled)
    return set(shuffled[:round(severity * len(shuffled))])


def _hybrid_metrics(raw_rows, corrected_rows, goh_rows, failed, use_triangle):
    correct = total = 0
    for edge_id, row in raw_rows.items():
        if row["album"] in failed:
            pred = corrected_rows[edge_id]["corrected_pred"] if use_triangle else row["local_pred"]
        else:
            pred = goh_rows[(row["album"], row["pair"])]["hyper_pred"]
        total += 1
        correct += int(pred == row["gt"])
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total}


def main():
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    val_rows = _load_raw_rows(set(str(x) for x in splits["val"]))
    test_rows = _load_raw_rows(set(str(x) for x in splits["test"]))
    rules, rules_doc = tri._load_rules()
    val_hits = photo_triangle_fallback.collect_hits(val_rows, rules)
    test_hits = photo_triangle_fallback.collect_hits(test_rows, rules)
    selected, catalog = _select(val_rows, val_hits)
    corrected_test = photo_triangle_fallback.apply(test_rows, test_hits, **selected["config"])
    deleted_evidence = photo_triangle_fallback.apply(
        test_rows, {}, **selected["config"])
    direct = {
        "mllm_top1": _metrics(test_rows, "top1_pred"),
        "local_topk": _metrics(test_rows, "local_pred"),
        "local_topk_triangle": _metrics(corrected_test, "corrected_pred"),
        "triangle_shift": _shift(test_rows, corrected_test),
        "triangle_coverage": {
            "edges_with_hits": sum(bool(test_hits.get(k)) for k in test_rows),
            "applied_edges": sum(row["triangle_applied"] for row in corrected_test.values()),
        },
        "coverage_diagnostics": _coverage_diagnostics(test_rows, test_hits),
        "deleted_evidence_control": _metrics(deleted_evidence, "corrected_pred"),
    }
    direct["triangle_delta_pt"] = (
        direct["local_topk_triangle"]["accuracy"] - direct["local_topk"]["accuracy"])
    direct["album_bootstrap"] = _bootstrap(test_rows, corrected_test)

    traced = rpc._setup()
    robustness = []
    for severity in SEVERITIES:
        seed_rows = []
        for seed in SEEDS:
            failed = _failed_albums(test_rows, severity, seed)
            no_triangle = _hybrid_metrics(test_rows, corrected_test, traced["test"], failed, False)
            with_triangle = _hybrid_metrics(test_rows, corrected_test, traced["test"], failed, True)
            seed_rows.append({"seed": seed, "failed_albums": len(failed),
                              "without_triangle": no_triangle,
                              "with_triangle": with_triangle,
                              "recovery_pt": with_triangle["accuracy"] - no_triangle["accuracy"]})
        robustness.append({
            "severity": severity,
            "without_triangle_mean": statistics.mean(x["without_triangle"]["accuracy"] for x in seed_rows),
            "with_triangle_mean": statistics.mean(x["with_triangle"]["accuracy"] for x in seed_rows),
            "recovery_mean_pt": statistics.mean(x["recovery_pt"] for x in seed_rows),
            "recovery_std_pt": statistics.pstdev(x["recovery_pt"] for x in seed_rows),
            "seed_rows": seed_rows,
        })

    report = {
        "method": "pre-GoH same-photo triangle fallback",
        "protocol": {
            "uses_album_topk_merge": False,
            "uses_candidate_hypergraph": False,
            "uses_goh_memory_or_scores": False,
            "uses_raw_per_photo_mllm_topk": True,
            "candidate_closed": True,
            "rule_source": rules_doc.get("meta", {}).get("source"),
            "selection": "validation albums only",
            "claim_status": (
                "exploratory test audit; test diagnostics were inspected during "
                "implementation, so independent confirmation is required"),
        },
        "selected_validation": selected,
        "direct_full_outage": direct,
        "hybrid_outage_robustness": robustness,
        "validation_catalog": catalog,
    }
    out = settings.ensure_outputs("phase10")
    (out / "pre_goh_triangle_fallback.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "protocol", "selected_validation", "direct_full_outage",
        "hybrid_outage_robustness")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
