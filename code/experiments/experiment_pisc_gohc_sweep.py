"""Validation-only GoHC strength sweep for the PISC extreme-GoH protocol.

The structural mechanism is unchanged.  Only its operating point is selected
on the unused validation photos; the test split is evaluated once with the
selected configuration.
"""
from __future__ import annotations

import json
import itertools
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]

from experiments import experiment_pisc_extreme_goh as exp
from models import cycle_hyperedge_constraint as chc
from config.label_maps import LABEL_TO_STR_PISC


def metrics(rows, pred_key, score_key):
    labels = sorted(LABEL_TO_STR_PISC)
    truth, scores = [], []
    correct = changed = fix = broken = 0
    for row in rows.values():
        gt = int(row["gt"][0])
        base = row["hyper_pred"]
        pred = int(row[pred_key])
        correct += pred == gt
        changed += pred != base
        fix += base != gt and pred == gt
        broken += base == gt and pred != gt
        truth.append([int(gt == label) for label in labels])
        score = row.get(score_key) or {}
        values = np.asarray([float(score.get(label, 0.0)) for label in labels], dtype=float)
        # ``cycle_scores`` are already a convex mixture of distributions;
        # only normalize for numerical safety before AP evaluation.
        values = values / (values.sum() or 1.0)
        scores.append(values.tolist())
    y, s = np.asarray(truth), np.asarray(scores)
    ap = [average_precision_score(y[:, i], s[:, i]) for i in range(len(labels))]
    return {
        "accuracy": 100.0 * correct / len(rows),
        "mAP": 100.0 * float(np.mean(ap)),
        "fix": fix, "break": broken, "changed": changed,
        "precision": fix / (fix + broken) if fix + broken else 0.0,
    }


def run_config(rows, paths, rules, prior, cfg):
    profiles = chc.build_cycle_profile(
        rows, paths, rules, prior,
        min_support=3, min_album_support=2, min_confidence=0.60,
        top_labels=2, max_branches=4)
    out = chc.rerank(
        rows, profiles,
        alpha=cfg["alpha"], replacement_alpha=cfg["replacement_alpha"],
        confirmation_alpha=cfg["confirmation_alpha"],
        min_independent=cfg["min_independent"],
        structural_margin=cfg["structural_margin"], family_weights=None)
    return out, profiles


def coverage(rows, profiles):
    wrong = sum(row["hyper_pred"] != row["gt"][0] for row in rows.values())
    path = sum(row["hyper_pred"] != row["gt"][0] and (profiles.get(k) or {}).get("n_independent", 0) > 0
               for k, row in rows.items())
    applied = sum(bool(r.get("cycle_applied")) for r in rows.values())
    return {"wrong": wrong, "wrong_path_coverage": path / wrong if wrong else 0.0,
            "applied": applied, "applied_rate": applied / len(rows)}


def main():
    all_rows, photos = exp._load_rows()
    train_ids, val_ids, test_ids = exp._split(photos)
    train = exp._subset(all_rows, train_ids)
    val = exp._subset(all_rows, val_ids)
    test = exp._subset(all_rows, test_ids)
    train_paths = chc.enumerate_cycle_paths(train, max_hops=3)
    rules, prior = chc.mine_composition_rules(train, train_paths, smoothing=2.0)
    val_paths = chc.enumerate_cycle_paths(val, max_hops=3)
    test_paths = chc.enumerate_cycle_paths(test, max_hops=3)
    configs = []
    for values in itertools.product(
        (0.15, 0.25, 0.35), (0.50, 0.65, 0.75), (0.05, 0.10),
        (1, 2), (0.00, 0.02, 0.05)):
        a, ra, ca, mi, margin = values
        configs.append({"alpha": a, "replacement_alpha": ra,
                        "confirmation_alpha": ca, "min_independent": mi,
                        "structural_margin": margin})
    catalog = []
    for cfg in configs:
        val_out, val_profiles = run_config(val, val_paths, rules, prior, cfg)
        m = metrics(val_out, "cycle_pred", "cycle_scores")
        catalog.append({**cfg, **m, "coverage": coverage(val_out, val_profiles)})
    # Accuracy is the correction objective; mAP is a secondary tie-breaker.
    # This prevents a no-op configuration from winning solely by preserving
    # the baseline ranking while we explicitly study correction coverage.
    selected = max(catalog, key=lambda x: (x["accuracy"], x["mAP"], x["precision"], -x["break"]))
    test_out, test_profiles = run_config(test, test_paths, rules, prior, selected)
    baseline = {"accuracy": 100.0 * sum(r["hyper_pred"] == r["gt"][0] for r in test.values()) / len(test)}
    result = {
        "protocol": "train rules + validation strength selection + frozen test",
        "split": {"train_photos": len(train_ids), "val_photos": len(val_ids), "test_photos": len(test_ids)},
        "n_rules": len(rules), "n_configs": len(configs),
        "selected": selected,
        "test": {**metrics(test_out, "cycle_pred", "cycle_scores"),
                  "coverage": coverage(test_out, test_profiles)},
        "test_baseline_accuracy": baseline["accuracy"],
        "note": "GoHC structure and candidate closure unchanged; only operating point selected on validation.",
    }
    outdir = exp.settings.ensure_outputs("phase10")
    (outdir / "pisc_gohc_sweep.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# PISC GoHC validation sweep", "", "| split/method | accuracy | mAP | fix | break | precision | wrong-edge path coverage | applied |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    s = selected
    lines.append(f"| validation selected | {s['accuracy']:.2f}% | {s['mAP']:.2f}% | {s['fix']} | {s['break']} | {s['precision']:.3f} | {s['coverage']['wrong_path_coverage']:.3f} | {s['coverage']['applied']} |")
    t = result["test"]
    lines.append(f"| frozen test | {t['accuracy']:.2f}% | {t['mAP']:.2f}% | {t['fix']} | {t['break']} | {t['precision']:.3f} | {t['coverage']['wrong_path_coverage']:.3f} | {t['coverage']['applied']} |")
    lines += ["", f"Selected configuration: `{json.dumps(selected, ensure_ascii=False)}`", "", "The sweep changes only GoHC's operating point; it does not add labels, paths, or a separate reranker."]
    (outdir / "pisc_gohc_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
