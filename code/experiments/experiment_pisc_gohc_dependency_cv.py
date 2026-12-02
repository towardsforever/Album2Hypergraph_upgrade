"""Grouped-CV PISC evaluation of dependency-aware GoHC arbitration.

All operating-point selection is performed on development photos.  The held-
out test partition is evaluated once after the configuration is frozen.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from itertools import product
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
from models import gohc_dependency_arbitration as arbitration
from models import pisc_extreme_goh as peg


LABELS = sorted(LABEL_TO_STR_PISC)
CLASSES = tuple(LABEL_TO_STR_PISC[i] for i in LABELS)
SEED = 42
N_FOLDS = 4


def _baseline(rows):
    return {key: {**row, "gohc_scores": row["hyper_scores"],
                  "gohc_pred": row["hyper_pred"],
                  "gohc_trace": {"arbitration": {"action": "base"}}}
            for key, row in rows.items()}


def _metrics(rows):
    truth, scores = [], []
    correct = changed = fix = broken = 0
    actions = Counter()
    for row in rows.values():
        gt, base, pred = int(row["gt"][0]), int(row["hyper_pred"]), int(row["gohc_pred"])
        correct += pred == gt
        changed += pred != base
        fix += base != gt and pred == gt
        broken += base == gt and pred != gt
        actions[(row.get("gohc_trace") or {}).get("arbitration", {}).get(
            "action", "missing")] += 1
        truth.append([int(gt == label) for label in LABELS])
        dist = peg.normalise(row.get("gohc_scores") or row.get("hyper_scores") or {})
        scores.append([dist.get(label, 0.0) for label in LABELS])
    y, s = np.asarray(truth), np.asarray(scores)
    ap = {name: 100.0 * float(average_precision_score(y[:, i], s[:, i]))
          for i, name in enumerate(CLASSES)}
    return {
        "n_edges": len(rows), "accuracy": 100.0 * correct / len(rows),
        "mAP": float(np.mean(list(ap.values()))), "AP": ap,
        "changed": changed, "fix": fix, "break": broken, "net": fix - broken,
        "precision": fix / (fix + broken) if fix + broken else 0.0,
        "actions": dict(actions),
    }


def _profiles(train_rows, eval_rows):
    train_paths = chc.enumerate_cycle_paths(train_rows, max_hops=3)
    eval_paths = chc.enumerate_cycle_paths(eval_rows, max_hops=3)
    rules, prior = chc.mine_composition_rules(train_rows, train_paths, smoothing=2.0)
    profiles = gohc.generate(
        eval_rows, eval_paths, rules, prior, min_support=3,
        min_album_support=2, min_confidence=0.60, top_labels=2,
        max_branches=4)
    return profiles, eval_paths, len(rules)


def _coverage(rows, paths, profiles):
    wrong_keys = [key for key, row in rows.items()
                  if int(row["hyper_pred"]) != int(row["gt"][0])]
    accepted = [key for key in wrong_keys if
                (rows[key].get("gohc_trace") or {}).get("arbitration", {}).get(
                    "action") == "replace"]
    audits = [arbitration.dependency_audit(profiles.get(key) or {}) for key in rows]
    return {
        "wrong_edges": len(wrong_keys),
        "wrong_path_coverage": (sum(bool(paths.get(k)) for k in wrong_keys) / len(wrong_keys)
                                if wrong_keys else 0.0),
        "wrong_replace_coverage": len(accepted) / len(wrong_keys) if wrong_keys else 0.0,
        "edges_with_paths": sum(bool(paths.get(k)) for k in rows),
        "edges_with_two_raw_paths": sum(a["n_paths"] >= 2 for a in audits),
        "edges_with_two_edge_disjoint_paths": sum(a["n_edge_disjoint"] >= 2 for a in audits),
        "mean_effective_sources": float(np.mean([a["effective_sources"] for a in audits])),
    }


def _folds(photo_ids):
    ids = sorted(photo_ids)
    random.Random(SEED + 19).shuffle(ids)
    return [set(ids[index::N_FOLDS]) for index in range(N_FOLDS)]


def _configs():
    keys = ("soft_weight", "replace_weight", "same_source_discount",
            "min_effective_sources", "min_agreement", "min_reversal")
    values = product((0.20, 0.30), (0.65, 0.80), (0.25, 0.50),
                     (1.25, 1.50), (0.67, 0.90), (0.05, 0.10))
    return [{**dict(zip(keys, vals)), "max_base_margin": 0.50} for vals in values]


def _select(catalog):
    eligible = [item for item in catalog
                if item["min_delta_mAP"] >= -0.25
                and item["min_delta_accuracy"] >= -0.75
                and item["changed"] >= 8
                and item["precision"] >= 0.55]
    pool = eligible or catalog
    return max(pool, key=lambda x: (
        x["robust_score"], x["mean_delta_mAP"], x["mean_delta_accuracy"],
        x["precision"], -x["break"]))


def _bootstrap(base_rows, corrected_rows, repeats=2000):
    by_photo = {}
    for key in base_rows:
        by_photo.setdefault(key[0], []).append(key)
    photos = sorted(by_photo)
    rng = random.Random(SEED + 101)
    map_delta, acc_delta = [], []
    for _ in range(repeats):
        keys = []
        for _ in photos:
            keys.extend(by_photo[photos[rng.randrange(len(photos))]])
        truth, bs, cs = [], [], []
        b_correct = c_correct = 0
        for key in keys:
            gt = int(base_rows[key]["gt"][0])
            b_correct += int(base_rows[key]["gohc_pred"] == gt)
            c_correct += int(corrected_rows[key]["gohc_pred"] == gt)
            truth.append([int(gt == label) for label in LABELS])
            b = peg.normalise(base_rows[key]["gohc_scores"])
            c = peg.normalise(corrected_rows[key]["gohc_scores"])
            bs.append([b.get(label, 0.0) for label in LABELS])
            cs.append([c.get(label, 0.0) for label in LABELS])
        y, b, c = np.asarray(truth), np.asarray(bs), np.asarray(cs)
        bm = np.mean([average_precision_score(y[:, i], b[:, i]) for i in range(len(LABELS))])
        cm = np.mean([average_precision_score(y[:, i], c[:, i]) for i in range(len(LABELS))])
        map_delta.append(100.0 * float(cm - bm))
        acc_delta.append(100.0 * (c_correct - b_correct) / len(keys))

    def summary(values):
        ordered = sorted(values)
        p = min(1.0, 2.0 * min(sum(x <= 0 for x in values) / repeats,
                               sum(x >= 0 for x in values) / repeats))
        return {"ci95": [ordered[int(.025 * repeats)],
                         ordered[min(repeats - 1, int(.975 * repeats))]],
                "two_sided_p": p}
    return {"mAP_delta": summary(map_delta), "accuracy_delta": summary(acc_delta),
            "repeats": repeats, "unit": "source photo"}


def main():
    all_rows, photos = exp._load_rows()
    train_ids, val_ids, test_ids = exp._split(photos)
    dev_ids = set(train_ids) | set(val_ids)
    folds = _folds(dev_ids)

    prepared = []
    for index, held_ids in enumerate(folds):
        fit = exp._subset(all_rows, dev_ids - held_ids)
        held = exp._subset(all_rows, held_ids)
        profiles, paths, n_rules = _profiles(fit, held)
        prepared.append({"index": index, "rows": held, "profiles": profiles,
                         "paths": paths, "rules": n_rules,
                         "baseline": _metrics(_baseline(held))})

    catalog = []
    for cfg in _configs():
        fold_results = []
        total_fix = total_break = total_changed = 0
        for fold in prepared:
            output = arbitration.correct_rows(fold["rows"], fold["profiles"], **cfg)
            metric = _metrics(output)
            fold_results.append({
                "fold": fold["index"], "n_edges": metric["n_edges"],
                "delta_accuracy": metric["accuracy"] - fold["baseline"]["accuracy"],
                "delta_mAP": metric["mAP"] - fold["baseline"]["mAP"],
                "fix": metric["fix"], "break": metric["break"],
                "changed": metric["changed"],
            })
            total_fix += metric["fix"]
            total_break += metric["break"]
            total_changed += metric["changed"]
        da = np.asarray([x["delta_accuracy"] for x in fold_results])
        dm = np.asarray([x["delta_mAP"] for x in fold_results])
        precision = total_fix / (total_fix + total_break) if total_fix + total_break else 0.0
        robust = (float(dm.mean()) + 0.75 * float(da.mean())
                  - 0.50 * float(dm.std()) - 0.35 * float(da.std())
                  + 0.25 * float(dm.min()) + 0.25 * float(da.min()))
        catalog.append({
            **cfg, "folds": fold_results, "mean_delta_accuracy": float(da.mean()),
            "mean_delta_mAP": float(dm.mean()), "min_delta_accuracy": float(da.min()),
            "min_delta_mAP": float(dm.min()), "std_delta_accuracy": float(da.std()),
            "std_delta_mAP": float(dm.std()), "fix": total_fix, "break": total_break,
            "changed": total_changed, "precision": precision, "robust_score": robust,
        })
    selected = _select(catalog)
    config_keys = tuple(_configs()[0])
    frozen = {key: selected[key] for key in config_keys}

    # Test is first touched after the grouped-CV operating point is frozen.
    dev = exp._subset(all_rows, dev_ids)
    test = exp._subset(all_rows, test_ids)
    test_profiles, test_paths, n_rules = _profiles(dev, test)
    test_output = arbitration.correct_rows(test, test_profiles, **frozen)
    test_base = _baseline(test)
    base_metrics, test_metrics = _metrics(test_base), _metrics(test_output)
    result = {
        "method": "PISC same-image GoHC dependency-calibrated arbitration",
        "protocol": {
            "development_photos": len(dev_ids), "test_photos": len(test_ids),
            "grouped_cv_folds": N_FOLDS, "selection_unit": "source photo",
            "selection": "grouped development CV; frozen test once",
            "candidate_closed": True, "target_excluded": True,
            "synchronous_single_update": True, "free_text_model": False,
        },
        "selection_objective": {
            "description": "joint mAP/accuracy gain penalized by fold variance and worst fold",
            "eligibility": {"min_fold_mAP_delta": -0.25,
                            "min_fold_accuracy_delta": -0.75,
                            "minimum_changes": 8, "minimum_precision": 0.55},
        },
        "n_configs": len(catalog), "selected_config": frozen,
        "selected_cv": {k: selected[k] for k in selected if k not in config_keys},
        "rules_final": n_rules, "test_baseline": base_metrics,
        "test": test_metrics, "coverage": _coverage(test_output, test_paths, test_profiles),
        "delta": {"accuracy_pt": test_metrics["accuracy"] - base_metrics["accuracy"],
                  "mAP_pt": test_metrics["mAP"] - base_metrics["mAP"]},
        "bootstrap": _bootstrap(test_base, test_output),
    }
    out = settings.ensure_outputs("phase10")
    json_path = out / "pisc_gohc_dependency_cv.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# PISC dependency-calibrated GoHC", "",
        "Parameters were selected with source-photo grouped development folds. The test split was evaluated once after freezing.", "",
        "| method | accuracy | mAP | fix | break | precision |",
        "|---|---:|---:|---:|---:|---:|",
        f"| baseline | {base_metrics['accuracy']:.2f}% | {base_metrics['mAP']:.2f}% | 0 | 0 | - |",
        f"| dependency-calibrated GoHC | {test_metrics['accuracy']:.2f}% | {test_metrics['mAP']:.2f}% | {test_metrics['fix']} | {test_metrics['break']} | {test_metrics['precision']:.3f} |",
        "", f"Accuracy delta: **{result['delta']['accuracy_pt']:+.2f}pt**; mAP delta: **{result['delta']['mAP_pt']:+.2f}pt**.", "",
        "## Six-class AP", "",
        "| class | baseline | GoHC | delta |", "|---|---:|---:|---:|",
    ]
    for name in CLASSES:
        lines.append(f"| {name} | {base_metrics['AP'][name]:.2f}% | {test_metrics['AP'][name]:.2f}% | {test_metrics['AP'][name] - base_metrics['AP'][name]:+.2f}pt |")
    lines += ["", "## Frozen configuration", "", f"`{json.dumps(frozen, ensure_ascii=False)}`", "",
              "The independence audit counts edge-disjoint routes, then discounts every additional route because all relation views share the same source image.",
              "Soft candidate calibration is retained for AP, while a rejected replacement is prevented from changing top-1.", "",
              f"Photo bootstrap mAP delta 95% CI: `{result['bootstrap']['mAP_delta']['ci95']}`; p={result['bootstrap']['mAP_delta']['two_sided_p']:.4f}.",
              f"Photo bootstrap accuracy delta 95% CI: `{result['bootstrap']['accuracy_delta']['ci95']}`; p={result['bootstrap']['accuracy_delta']['two_sided_p']:.4f}."]
    (out / "pisc_gohc_dependency_cv.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
