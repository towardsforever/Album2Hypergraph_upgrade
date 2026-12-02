"""PISC GoHC arbitration sweep with validation-only selection.

The experiment keeps the GoHC path generator fixed.  Arbitration is the only
selected component: it decides whether a candidate-closed structural opinion
confirms, replaces, or rejects the MLLM top-1.  Rules are mined from train
photos, operating points are selected on validation photos, and the test split
is evaluated once with the frozen point.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]

from config import settings
from config.label_maps import LABEL_TO_STR_PISC
from experiments import experiment_pisc_extreme_goh as exp
from models import cycle_hyperedge_constraint as chc
from models import gohc
from models import pisc_extreme_goh as peg


CLASSES = tuple(LABEL_TO_STR_PISC[index] for index in sorted(LABEL_TO_STR_PISC))


def _metrics(rows):
    labels = sorted(LABEL_TO_STR_PISC)
    truth, scores = [], []
    correct = changed = fix = broken = 0
    for row in rows.values():
        gt = int(row["gt"][0])
        base = int(row["hyper_pred"])
        pred = int(row["gohc_pred"])
        changed += pred != base
        correct += pred == gt
        fix += base != gt and pred == gt
        broken += base == gt and pred != gt
        truth.append([int(gt == label) for label in labels])
        score = peg.normalise(row.get("gohc_scores") or row.get("hyper_scores") or {})
        scores.append([score.get(label, 0.0) for label in labels])
    y, s = np.asarray(truth), np.asarray(scores)
    ap = {name: 100.0 * float(average_precision_score(y[:, i], s[:, i]))
          for i, name in enumerate(CLASSES)}
    actions = Counter((row.get("gohc_trace") or {}).get("arbitration", {}).get(
        "action", "missing") for row in rows.values())
    return {
        "n_edges": len(rows),
        "accuracy": 100.0 * correct / len(rows) if rows else 0.0,
        "mAP": float(np.mean(list(ap.values()))) if ap else 0.0,
        "AP": ap,
        "changed": changed, "fix": fix, "break": broken, "net": fix - broken,
        "precision": fix / (fix + broken) if fix + broken else 0.0,
        "arbitration_actions": dict(actions),
    }


def _coverage(rows, paths, profiles):
    wrong = sum(row["hyper_pred"] != row["gt"][0] for row in rows.values())
    with_paths = sum(row["hyper_pred"] != row["gt"][0] and bool(paths.get(key))
                     for key, row in rows.items())
    with_context = sum(row["hyper_pred"] != row["gt"][0] and
                       int((profiles.get(key) or {}).get("n_independent", 0)) > 0
                       for key, row in rows.items())
    accepted = sum(row["hyper_pred"] != row["gt"][0] and
                   (row.get("gohc_trace") or {}).get("arbitration", {}).get(
                       "action") in {"confirm", "replace"}
                   for row in rows.values())
    return {
        "pairs": len(rows),
        "pairs_with_paths": sum(bool(paths.get(key)) for key in rows),
        "pairs_with_selected_context": sum(
            int((profiles.get(key) or {}).get("n_independent", 0)) > 0
            for key in rows),
        "wrong_pairs": wrong,
        "wrong_path_coverage": with_paths / wrong if wrong else 0.0,
        "wrong_selected_context_coverage": with_context / wrong if wrong else 0.0,
        "wrong_accepted_coverage": accepted / wrong if wrong else 0.0,
    }


def _bootstrap_delta(base_rows, corrected_rows, repeats=2000, seed=42):
    by_photo = {}
    for key in base_rows:
        by_photo.setdefault(key[0], []).append(key)
    photos = sorted(by_photo)
    labels = sorted(LABEL_TO_STR_PISC)
    rng = random.Random(seed)
    deltas = []
    for _ in range(repeats):
        truth, base_scores, corrected_scores = [], [], []
        for _ in photos:
            photo = photos[rng.randrange(len(photos))]
            for key in by_photo[photo]:
                gt = int(base_rows[key]["gt"][0])
                truth.append([int(gt == label) for label in labels])
                base = base_rows[key].get("hyper_scores") or {}
                corr = corrected_rows[key].get("gohc_scores") or base
                base = peg.normalise(base)
                corr = peg.normalise(corr)
                base_scores.append([base.get(label, 0.0) for label in labels])
                corrected_scores.append([corr.get(label, 0.0) for label in labels])
        y, b, c = np.asarray(truth), np.asarray(base_scores), np.asarray(corrected_scores)
        base_map = np.mean([average_precision_score(y[:, i], b[:, i])
                            for i in range(len(labels))])
        corr_map = np.mean([average_precision_score(y[:, i], c[:, i])
                            for i in range(len(labels))])
        deltas.append(100.0 * float(corr_map - base_map))
    ordered = sorted(deltas)
    nonpositive = sum(value <= 0 for value in deltas) / repeats
    nonnegative = sum(value >= 0 for value in deltas) / repeats
    return {
        "delta_mAP_ci95": [ordered[int(0.025 * repeats)],
                            ordered[min(repeats - 1, int(0.975 * repeats))]],
        "two_sided_p": min(1.0, 2.0 * min(nonpositive, nonnegative)),
        "repeats": repeats, "unit": "source photo",
    }


def _run(rows, profiles, cfg):
    corrected = gohc.correct_rows(
        rows, profiles, structural_weight=cfg["structural_weight"],
        arbitration=True, min_independent=cfg["min_independent"],
        min_stability=cfg["min_stability"],
        replace_delta=cfg["replace_delta"],
        confirm_delta=cfg["confirm_delta"],
        max_base_margin=cfg["max_base_margin"])
    return corrected, profiles


def main():
    all_rows, photos = exp._load_rows()
    train_ids, val_ids, test_ids = exp._split(photos)
    train = exp._subset(all_rows, train_ids)
    val = exp._subset(all_rows, val_ids)
    test = exp._subset(all_rows, test_ids)
    train_paths = chc.enumerate_cycle_paths(train, max_hops=3)
    val_paths = chc.enumerate_cycle_paths(val, max_hops=3)
    test_paths = chc.enumerate_cycle_paths(test, max_hops=3)
    rules, prior = chc.mine_composition_rules(train, train_paths, smoothing=2.0)
    val_profiles = gohc.generate(
        val, val_paths, rules, prior,
        min_support=3, min_album_support=2, min_confidence=0.60,
        top_labels=2, max_branches=4)
    test_profiles = gohc.generate(
        test, test_paths, rules, prior,
        min_support=3, min_album_support=2, min_confidence=0.60,
        top_labels=2, max_branches=4)

    configs = []
    for structural_weight in (0.25, 0.50, 0.75):
        for min_independent in (1, 2):
            for min_stability in (0.00, 0.60):
                for replace_delta in (0.02, 0.05, 0.08):
                    for confirm_delta in (0.00, 0.02):
                        for max_base_margin in (0.20, 0.35, 0.50):
                            configs.append({
                                "structural_weight": structural_weight,
                                "min_independent": min_independent,
                                "min_stability": min_stability,
                                "replace_delta": replace_delta,
                                "confirm_delta": confirm_delta,
                                "max_base_margin": max_base_margin,
                            })
    catalog = []
    for cfg in configs:
        val_out, _ = _run(val, val_profiles, cfg)
        vm = _metrics(val_out)
        catalog.append({**cfg, **vm, "coverage": _coverage(val_out, val_paths, val_profiles)})

    # Select on validation only. Accuracy is primary; mAP and break control are
    # tie-breakers. Test labels are never consulted before this point.
    selected = max(catalog, key=lambda x: (
        x["accuracy"], x["mAP"], -x["break"], x["precision"]))
    test_out, _ = _run(test, test_profiles, selected)
    base_test = {}
    for key, row in test.items():
        base_test[key] = {**row, "gohc_scores": row["hyper_scores"],
                          "gohc_pred": row["hyper_pred"],
                          "gohc_trace": {"arbitration": {"action": "base"}}}
    result = {
        "method": "PISC same-image extreme GoH + GoHC arbitration",
        "protocol": {
            "split": {"train_photos": len(train_ids), "val_photos": len(val_ids),
                      "test_photos": len(test_ids)},
            "selection": "validation only; test frozen once",
            "candidate_closed": True,
            "target_excluded": True,
            "synchronous_single_update": True,
            "pseudo_album": "one source photo; pair-specific relation edges",
            "independence_caveat": "same pixels are shared across relation views",
        },
        "rules": len(rules), "n_configs": len(configs),
        "selected": selected,
        "validation": {"metrics": {k: selected[k] for k in (
            "accuracy", "mAP", "AP", "changed", "fix", "break", "net", "precision",
            "arbitration_actions")}, "coverage": selected["coverage"]},
        "test": {"metrics": _metrics(test_out),
                 "coverage": _coverage(test_out, test_paths, test_profiles)},
        "test_baseline": _metrics(base_test),
    }
    result["test_bootstrap"] = _bootstrap_delta(base_test, test_out)
    result["delta"] = {
        "accuracy_pt": result["test"]["metrics"]["accuracy"] -
                       result["test_baseline"]["accuracy"],
        "mAP_pt": result["test"]["metrics"]["mAP"] -
                  result["test_baseline"]["mAP"],
    }
    out = settings.ensure_outputs("phase10")
    (out / "pisc_gohc_arbitration.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    t, b = result["test"]["metrics"], result["test_baseline"]
    lines = ["# PISC GoHC arbitration sweep", "",
             "Validation selects arbitration only; test is evaluated with the frozen operating point.", "",
             "| split/method | accuracy | mAP | fix | break | precision | wrong-edge path coverage | wrong-edge accepted coverage |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    v = result["validation"]["metrics"]
    vc = result["validation"]["coverage"]
    lines.append(f"| validation selected | {v['accuracy']:.2f}% | {v['mAP']:.2f}% | {v['fix']} | {v['break']} | {v['precision']:.3f} | {vc['wrong_path_coverage']:.3f} | {vc['wrong_accepted_coverage']:.3f} |")
    tc = result["test"]["coverage"]
    lines.append(f"| frozen test | {t['accuracy']:.2f}% | {t['mAP']:.2f}% | {t['fix']} | {t['break']} | {t['precision']:.3f} | {tc['wrong_path_coverage']:.3f} | {tc['wrong_accepted_coverage']:.3f} |")
    lines += ["", f"Selected configuration: `{json.dumps({k: selected[k] for k in configs[0]}, ensure_ascii=False)}`", "",
              f"Test delta: accuracy {result['delta']['accuracy_pt']:+.2f}pt; mAP {result['delta']['mAP_pt']:+.2f}pt.",
              f"Photo bootstrap 95% CI for mAP delta: `{result['test_bootstrap']['delta_mAP_ci95']}`; p={result['test_bootstrap']['two_sided_p']:.4f}.",
              "GoHC remains candidate-closed, target-excluded, and synchronously applied once per target edge."]
    (out / "pisc_gohc_arbitration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
