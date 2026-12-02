"""No-retuning PISC evaluation of the same-image extreme GoH."""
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
from config.label_maps import STR_TO_LABEL_PISC, LABEL_TO_STR_PISC
from models import cycle_hyperedge_constraint as chc
from models import pisc_extreme_goh as peg


CLASSES = tuple(LABEL_TO_STR_PISC[index] for index in sorted(LABEL_TO_STR_PISC))
CONFIDENCE = {"High": 1.0, "Moderately High": 0.75, "Medium": 0.50,
              "Moderately Low": 0.25, "Low": 0.10, "": 0.10}
RANK = (0.60, 0.30, 0.10)
SEED = 42


def _split(photo_ids):
    ids = sorted(str(x) for x in photo_ids)
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    return (set(ids[:int(0.60 * n)]), set(ids[int(0.60 * n):int(0.75 * n)]),
            set(ids[int(0.75 * n):]))


def _load_rows():
    rows = {}
    photos = set()
    with Path(settings.PISC_JSONL).open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            photo = str(item["photo_id"])
            pair = tuple(sorted((str(item["person1_id"]), str(item["person2_id"]))))
            scores = Counter()
            candidates = []
            for rank, candidate in enumerate((item.get("pseudo_labels") or [])[:3]):
                name = candidate.get("relation")
                if name not in STR_TO_LABEL_PISC:
                    continue
                label = STR_TO_LABEL_PISC[name]
                candidates.append(label)
                scores[label] += RANK[rank] * CONFIDENCE.get(
                    candidate.get("confidence", ""), 0.10)
            gt_name = item.get("ground_truth")
            if not candidates or gt_name not in STR_TO_LABEL_PISC:
                continue
            scores = peg.normalise(scores)
            pred = max(scores, key=lambda x: (scores[x], -x))
            rows[(photo, pair)] = {
                "gt": [STR_TO_LABEL_PISC[gt_name]],
                "hyper_scores": scores,
                "hyper_pred": pred,
                "hyper_margin": peg.margin(scores),
                "candidate_labels": sorted(set(candidates)),
            }
            photos.add(photo)
    return rows, photos


def _subset(rows, photo_ids):
    return {key: row for key, row in rows.items() if key[0] in photo_ids}


def _metrics(rows, pred_key, score_key):
    truth, score_matrix = [], []
    correct = fix = broken = changed = 0
    source_counts = Counter()
    for row in rows.values():
        gt = int(row["gt"][0])
        base = row.get("hyper_pred")
        pred = row.get(pred_key)
        changed += int(pred != base)
        correct += int(pred == gt)
        fix += int(base != gt and pred == gt)
        broken += int(base == gt and pred != gt)
        source_counts[row.get("union_source", "n/a")] += 1
        truth.append([int(gt == idx) for idx in sorted(LABEL_TO_STR_PISC)])
        scores = peg.normalise(row.get(score_key))
        score_matrix.append([scores.get(idx, 0.0) for idx in sorted(LABEL_TO_STR_PISC)])
    y = np.asarray(truth)
    s = np.asarray(score_matrix)
    ap = {name: 100.0 * float(average_precision_score(y[:, i], s[:, i]))
          for i, name in enumerate(CLASSES)}
    return {
        "n_edges": len(rows),
        "accuracy": 100.0 * correct / len(rows) if rows else 0.0,
        "mAP": float(np.mean(list(ap.values()))) if ap else 0.0,
        "AP": ap,
        "changed": changed, "fix": fix, "break": broken, "net": fix - broken,
        "precision": fix / (fix + broken) if fix + broken else 0.0,
        "sources": dict(source_counts),
    }


def _coverage(rows, paths, profiles):
    wrong = sum(row["hyper_pred"] != row["gt"][0] for row in rows.values())
    wrong_path = sum(row["hyper_pred"] != row["gt"][0] and bool(paths.get(key))
                     for key, row in rows.items())
    wrong_profile = sum(row["hyper_pred"] != row["gt"][0] and
                        bool((profiles.get(key) or {}).get("n_independent"))
                        for key, row in rows.items())
    return {
        "pairs": len(rows),
        "pairs_with_paths": sum(bool(paths.get(key)) for key in rows),
        "pairs_with_selected_context": sum(
            bool((profiles.get(key) or {}).get("n_independent")) for key in rows),
        "wrong_pairs": wrong,
        "wrong_path_coverage": wrong_path / wrong if wrong else 0.0,
        "wrong_selected_context_coverage": wrong_profile / wrong if wrong else 0.0,
    }


def _cluster_bootstrap_map(base_rows, corrected_rows, repeats=2000, seed=42):
    by_photo = {}
    for key in base_rows:
        by_photo.setdefault(key[0], []).append(key)
    photos = sorted(by_photo)
    rng = random.Random(seed)
    deltas = []
    labels = sorted(LABEL_TO_STR_PISC)
    for _ in range(repeats):
        truth, base_scores, corrected_scores = [], [], []
        for _ in photos:
            photo = photos[rng.randrange(len(photos))]
            for key in by_photo[photo]:
                gt = int(base_rows[key]["gt"][0])
                truth.append([int(gt == label) for label in labels])
                base = peg.normalise(base_rows[key].get("hyper_scores"))
                corrected = peg.normalise(corrected_rows[key].get("cycle_scores"))
                base_scores.append([base.get(label, 0.0) for label in labels])
                corrected_scores.append([corrected.get(label, 0.0) for label in labels])
        y = np.asarray(truth)
        b = np.asarray(base_scores)
        c = np.asarray(corrected_scores)
        base_map = np.mean([average_precision_score(y[:, i], b[:, i])
                            for i in range(len(labels))])
        corrected_map = np.mean([average_precision_score(y[:, i], c[:, i])
                                 for i in range(len(labels))])
        deltas.append(100.0 * float(corrected_map - base_map))
    ordered = sorted(deltas)
    return {
        "delta_mAP_ci95": [ordered[int(0.025 * repeats)],
                            ordered[min(repeats - 1, int(0.975 * repeats))]],
        "two_sided_p": min(1.0, 2.0 * min(
            sum(value <= 0 for value in deltas) / repeats,
            sum(value >= 0 for value in deltas) / repeats)),
        "repeats": repeats,
        "unit": "source photo",
    }


def main():
    all_rows, photos = _load_rows()
    train_ids, val_ids, test_ids = _split(photos)
    train, test = _subset(all_rows, train_ids), _subset(all_rows, test_ids)
    train_paths = chc.enumerate_cycle_paths(train, max_hops=3)
    test_paths = chc.enumerate_cycle_paths(test, max_hops=3)
    rules, prior = chc.mine_composition_rules(train, train_paths, smoothing=2.0)

    # PIPA settings are transferred unchanged except label-family weights,
    # which have no valid cross-dataset label mapping and are therefore absent.
    profile_cfg = {"min_support": 3, "min_album_support": 2,
                   "min_confidence": 0.60, "top_labels": 2,
                   "max_branches": 4}
    rerank_cfg = {"alpha": 0.25, "replacement_alpha": 0.75,
                  "confirmation_alpha": 0.10, "min_independent": 2,
                  "structural_margin": 0.02, "family_weights": None}
    profiles = chc.build_cycle_profile(test, test_paths, rules, prior, **profile_cfg)
    cycle = chc.rerank(test, profiles, **rerank_cfg)
    related = peg.related_pair_rerank(
        test, gamma=0.20, margin_limit=0.20, retrieval_limit=4)
    union = peg.no_conflict_union(test, cycle, related)

    baseline_rows = {key: {**row, "baseline_pred": row["hyper_pred"]}
                     for key, row in test.items()}
    report = {
        "method": "same-image extreme GoH + GoHC high-order evidence correction",
        "protocol": {
            "split": {"train_photos": len(train_ids), "val_photos_unused": len(val_ids),
                      "test_photos": len(test_ids)},
            "pisc_validation_tuning": False,
            "parameters": "transferred from PIPA",
            "candidate_closed": True,
            "pseudo_album": "one source photo; pair-specific MLLM queries are graph edges",
            "independence_caveat": "queries share pixels and are relational views, not independent images",
        },
        "rules": len(rules),
        "coverage": _coverage(test, test_paths, profiles),
        "baseline": _metrics(baseline_rows, "baseline_pred", "hyper_scores"),
        # ``cycle_hyperedge`` is the implementation name; in the paper this
        # is the GoHC-Generate/GoHC-Correct high-order structural channel.
        "gohc": _metrics(cycle, "cycle_pred", "cycle_scores"),
        "related_pair": _metrics(related, "related_pred", "related_scores"),
        "union": _metrics(union, "union_pred", "union_scores"),
    }
    report["cycle_bootstrap"] = _cluster_bootstrap_map(test, cycle)
    report["delta"] = {
        "gohc_mAP_pt": report["gohc"]["mAP"] - report["baseline"]["mAP"],
        "gohc_accuracy_pt": (report["gohc"]["accuracy"]
                              - report["baseline"]["accuracy"]),
        "hard_union_mAP_pt": report["union"]["mAP"] - report["baseline"]["mAP"],
    }
    report["recommendation"] = (
        "Use GoHC as the PISC structural result: mAP rewards continuous candidate "
        "reranking even when top-1 is unchanged. The PIPA hard union discards that "
        "information, while related-pair causes no top-1 changes under frozen settings."
    )
    out = settings.ensure_outputs("phase10")
    (out / "pisc_extreme_goh.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
