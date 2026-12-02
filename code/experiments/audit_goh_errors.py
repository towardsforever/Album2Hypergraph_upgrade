"""Systematic audit of errors remaining after GoH inference."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
import experiment_higher_order_consistency as hoc
import experiment_related_pair_consensus as rpc
import experiment_candidate_hypergraph_rule_correction as correction
from config import settings
from config.label_maps import LABEL_TO_STR_PIPA


def _quantile(values, q):
    if not values:
        return 0.0
    vals = sorted(values)
    return vals[min(len(vals) - 1, int(q * len(vals)))]


def main():
    traced = rpc._setup()
    test = traced["test"]
    raw_rules, _ = hoc._mine_rules(traced["train"], max_len=3)
    stable, _ = hoc._bootstrap_filter(traced["train"], repeats=20, min_frequency=0.8)
    rules = {k: v for k, v in raw_rules.items() if k in stable}
    hits = hoc._rule_hits(test, rules, max_len=3)
    paths = hoc._collect_paths(test, max_len=3)
    memory = settings.OUTPUTS_DIR / "phase3" / "memory"
    conflict_doc = json.loads((memory / "conflict_index.json").read_text(encoding="utf-8"))
    conflict_pairs = {(str(x.get("album")), tuple(sorted(str(p) for p in x.get("pair", []))))
                      for x in conflict_doc.get("inconsistent_pairs", [])}
    errors = []
    album_pairs = defaultdict(set)
    for aid, pair in test:
        album_pairs[aid].add(tuple(pair))
    confusion = Counter()
    by_gt = defaultdict(lambda: {"total": 0, "wrong": 0, "correct_in_candidates": 0,
                                 "path": 0, "rule_hit": 0, "conflict": 0,
                                 "related": 0, "low_margin": 0, "rows": []})
    for key, row in test.items():
        for gt in row.get("gt", []):
            pred = row.get("hyper_pred")
            if pred == gt:
                continue
            candidates = {int(x) for x in (row.get("candidate_labels") or [])}
            rec = {
                "album": key[0], "pair": list(key[1]), "gt": int(gt), "gt_name": LABEL_TO_STR_PIPA.get(int(gt), str(gt)),
                "pred": pred, "pred_name": LABEL_TO_STR_PIPA.get(pred, str(pred)),
                "candidate_labels": sorted(candidates),
                "candidate_names": [LABEL_TO_STR_PIPA.get(x, str(x)) for x in sorted(candidates)],
                "gt_in_candidates": int(gt in candidates),
                "hyper_top": float(row.get("hyper_top", 0.0)),
                "hyper_margin": float(row.get("hyper_margin", 0.0)),
                "hyper_entropy": float(row.get("hyper_entropy", 0.0)),
                "n_photos": int(row.get("n_photos", 0)),
                "n_nodes": int(row.get("n_nodes", 0)),
                "n_triads": int(row.get("n_triads", 0)),
                "path_instances": len(paths.get(key, [])),
                "rule_hits": len(hits.get(key, [])),
                "conflict": int((str(key[0]), tuple(key[1])) in conflict_pairs),
                "related_pairs": sum(
                    int(bool(set(key[1]) & set(other)))
                    for other in album_pairs[key[0]] if tuple(other) != tuple(key[1])
                ),
            }
            errors.append(rec)
            confusion[(int(gt), int(pred) if pred is not None else -1)] += 1
            g = by_gt[int(gt)]
            g["total"] += 1; g["wrong"] += 1
            g["correct_in_candidates"] += rec["gt_in_candidates"]
            g["path"] += int(rec["path_instances"] > 0)
            g["rule_hit"] += int(rec["rule_hits"] > 0)
            g["conflict"] += rec["conflict"]
            g["related"] += int(rec["related_pairs"] > 0)
            g["low_margin"] += int(rec["hyper_margin"] <= 0.2)
            g["rows"].append(rec)
    for label, g in by_gt.items():
        n = g["wrong"] or 1
        g["rates"] = {k: g[k] / n for k in ("correct_in_candidates", "path", "rule_hit", "conflict", "related", "low_margin")}
        g.pop("rows", None)
    category = {
        "candidate_missing": sum(1 for r in errors if not r["gt_in_candidates"]),
        "candidate_present_but_goh_wrong": sum(1 for r in errors if r["gt_in_candidates"]),
        "reachable_without_stable_rule": sum(1 for r in errors if r["path_instances"] and not r["rule_hits"]),
        "rule_hit_wrong": sum(1 for r in errors if r["rule_hits"]),
        "conflict_involved": sum(r["conflict"] for r in errors),
        "low_margin": sum(r["hyper_margin"] <= 0.2 for r in errors),
    }
    # Select representative errors: candidate-missing, conflict, and rule-hit.
    reps = []
    for predicate in (lambda r: not r["gt_in_candidates"], lambda r: r["conflict"], lambda r: r["rule_hits"] > 0):
        reps.extend([r for r in errors if predicate(r)][:5])
    report = {
        "protocol": "PIPA test GoH error audit; frozen predictions",
        "test_pairs": len(test), "wrong_pairs": len({(r["album"], tuple(r["pair"])) for r in errors}), "wrong_edges": len(errors),
        "category_counts": category, "by_ground_truth": {str(k): v for k, v in sorted(by_gt.items())},
        "confusion": [{"gt": a, "gt_name": LABEL_TO_STR_PIPA.get(a, str(a)),
                       "pred": b, "pred_name": LABEL_TO_STR_PIPA.get(b, str(b)), "count": n}
                      for (a, b), n in confusion.most_common(30)],
        "distribution": {
            "hyper_margin_median": _quantile([r["hyper_margin"] for r in errors], 0.5),
            "hyper_margin_p90": _quantile([r["hyper_margin"] for r in errors], 0.9),
            "photos_median": _quantile([r["n_photos"] for r in errors], 0.5),
            "path_instances_median": _quantile([r["path_instances"] for r in errors], 0.5),
            "related_pair_coverage": sum(r["related_pairs"] > 0 for r in errors) / len(errors) if errors else 0.0,
        },
        "representative_errors": reps,
        "correction_implications": {
            "candidate_missing": "requires better MLLM candidate generation or calibrated candidate expansion; GoH reranking alone cannot recover these edges",
            "candidate_present": "eligible for candidate-level reranking; inspect direct distribution versus structural support",
            "reachable_without_stable_rule": "rule-mining coverage bottleneck; use soft branch/motif evidence rather than more global transitivity rules",
            "conflict_involved": "use conflict as abstention/suppression evidence, not a positive label vote",
        },
    }
    out = settings.ensure_outputs("phase10")
    (out / "goh_error_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# GoH error audit", "", f"Wrong edges: {len(errors)}", "", "## Category counts", "", "```json", json.dumps(category, ensure_ascii=False, indent=2), "```", "", "## Ground-truth breakdown", "", "```json", json.dumps(report["by_ground_truth"], ensure_ascii=False, indent=2), "```", "", "## Representative errors", "", "```json", json.dumps(reps, ensure_ascii=False, indent=2), "```", ""]
    (out / "goh_error_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
