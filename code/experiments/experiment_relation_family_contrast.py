"""PIPA validation and PISC transfer test for relation-family contrast."""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA
from models import relation_family_contrast as rfc
import experiment_candidate_hypergraph_rule_correction as tri
import experiment_p_pisc as pisc
import experiment_related_pair_consensus as rpc
from experiment_triangle_semantic_ablation import album_bootstrap


PISC_CLASSES = ("friends", "family-members", "couple", "professional",
                "commercial", "no-relationship")


def _normalise(values):
    total = sum(max(0.0, float(v)) for v in values.values())
    return ({k: max(0.0, float(v)) / total for k, v in values.items()}
            if total else {})


def _margin(scores):
    ranked = sorted(scores.values(), reverse=True)
    return ranked[0] - ranked[1] if len(ranked) > 1 else (ranked[0] if ranked else 0.0)


def _margin_threshold(rows, risk_quantile):
    """Unlabelled score-scale calibration used identically across datasets."""
    margins = [float(row.get("hyper_margin", 0.0)) for row in rows.values()]
    return float(np.quantile(margins, float(risk_quantile))) if margins else 0.0


def _apply(rows, contexts, profiles, label_to_name, config):
    out = {}
    for key, row in rows.items():
        pred, scores, trace = rfc.rerank(
            row, contexts.get(key, {}), profiles, label_to_name,
            weight=config["weight"], min_channels=config["min_channels"],
            margin_limit=config["margin"],
        )
        out[key] = {**row, "corrected_pred": pred, "corrected_scores": scores,
                    "family_contrast_trace": trace}
    return out


def _shuffled_contexts(contexts, seed=42):
    keys = sorted(contexts, key=str)
    values = [contexts[key] for key in keys]
    random.Random(seed).shuffle(values)
    return dict(zip(keys, values))


def _pipa_metrics(rows):
    return {**tri._accuracy(rows, "corrected_pred"), **tri._shift(rows),
            "evidence_pairs": sum(bool(r["family_contrast_trace"].get("applied"))
                                  for r in rows.values())}


def _pisc_rows(photo_ids, photos):
    rows = {}
    for photo in photo_ids:
        for pair, records in photos[photo]["pairs"].items():
            gt = records[0].get("gt")
            raw = pisc.pair_m1(records)
            scores = _normalise(raw)
            if not gt or not scores:
                continue
            pred = max(scores, key=lambda x: (scores[x], x))
            rows[(str(photo), tuple(pair))] = {
                "gt": [gt], "hyper_scores": scores, "scores": scores,
                "hyper_pred": pred, "candidate_labels": list(scores),
                "hyper_margin": _margin(scores),
            }
    return rows


def _pisc_metrics(rows, pred_key, score_key):
    y_true = []
    score_matrix = []
    correct = 0
    for row in rows.values():
        gt = row["gt"][0]
        pred = row[pred_key]
        correct += int(pred == gt)
        y_true.append([int(gt == name) for name in PISC_CLASSES])
        scores = _normalise(row.get(score_key) or {})
        score_matrix.append([scores.get(name, 0.0) for name in PISC_CLASSES])
    y = np.asarray(y_true)
    score = np.asarray(score_matrix)
    per_class = {name: float(average_precision_score(y[:, idx], score[:, idx]))
                 for idx, name in enumerate(PISC_CLASSES)}
    return {
        "accuracy": 100.0 * correct / len(rows) if rows else 0.0,
        "mAP": 100.0 * float(np.mean(list(per_class.values()))),
        "AP": {name: 100.0 * value for name, value in per_class.items()},
        "n_edges": len(rows),
    }


def main():
    traced = rpc._setup()
    pipa_profiles = rfc.fit_profiles(traced["train"], LABEL_TO_STR_PIPA, alpha=1.0)
    pipa_context = {split: rfc.context_by_third_person(traced[split], LABEL_TO_STR_PIPA)
                    for split in ("val", "test")}
    validation = []
    for weight in (0.02, 0.05, 0.10, 0.15, 0.20):
        for min_channels in (1, 2, 3):
            for risk_quantile in (0.10, 0.20, 0.30, 0.50, 1.00):
                margin = _margin_threshold(traced["train"], risk_quantile)
                config = {"weight": weight, "min_channels": min_channels,
                          "risk_quantile": risk_quantile, "margin": margin}
                candidate = _apply(traced["val"], pipa_context["val"], pipa_profiles,
                                   LABEL_TO_STR_PIPA, config)
                validation.append({"config": config, **_pipa_metrics(candidate)})
    selected = max(validation, key=lambda x: (
        x["accuracy"], x["attempt_precision"], -x["break_edges"],
        -x["evidence_pairs"], -x["config"]["weight"]))

    pipa_test_rows = _apply(traced["test"], pipa_context["test"], pipa_profiles,
                            LABEL_TO_STR_PIPA, selected["config"])
    pipa_base = tri._accuracy(traced["test"], "hyper_pred")
    pipa_test = _pipa_metrics(pipa_test_rows)
    pipa_test["delta_pt"] = pipa_test["accuracy"] - pipa_base["accuracy"]
    pipa_test.update(album_bootstrap(pipa_test_rows))
    shuffled_pipa = _apply(
        traced["test"], _shuffled_contexts(pipa_context["test"]), pipa_profiles,
        LABEL_TO_STR_PIPA, selected["config"])
    deleted_pipa = _apply(
        traced["test"], {}, pipa_profiles, LABEL_TO_STR_PIPA, selected["config"])

    photos = pisc.load_pisc()
    train_ids, _, test_ids = pisc.split_photos(photos.keys())
    pisc_train = _pisc_rows(train_ids, photos)
    pisc_test = _pisc_rows(test_ids, photos)
    pisc_label_names = {name: name for name in PISC_CLASSES}
    pisc_context_train = rfc.context_by_third_person(pisc_train, pisc_label_names)
    pisc_context_test = rfc.context_by_third_person(pisc_test, pisc_label_names)
    pisc_profiles = rfc.fit_profiles(pisc_train, pisc_label_names, alpha=1.0)

    # Same PIPA-selected inference parameters; PISC validation labels are unused.
    pisc_config = dict(selected["config"])
    pisc_config["margin"] = _margin_threshold(
        pisc_train, selected["config"]["risk_quantile"])
    pisc_local_rows = _apply(pisc_test, pisc_context_test, pisc_profiles,
                             pisc_label_names, pisc_config)
    pisc_zero_shot_rows = _apply(pisc_test, pisc_context_test, pipa_profiles,
                                 pisc_label_names, pisc_config)
    pisc_base = _pisc_metrics(pisc_test, "hyper_pred", "hyper_scores")
    pisc_local = _pisc_metrics(pisc_local_rows, "corrected_pred", "corrected_scores")
    pisc_zero_shot = _pisc_metrics(
        pisc_zero_shot_rows, "corrected_pred", "corrected_scores")

    report = {
        "method": "leave-one-edge-out relation-family contrast",
        "invariants": {
            "candidate_closed": True,
            "target_edge_excluded": True,
            "independence_unit": "third person",
            "numeric_label_ids_shared_across_datasets": False,
        },
        "pipa": {
            "baseline": pipa_base,
            "selected_on_validation": selected,
            "test": pipa_test,
            "negative_controls": {
                "shuffled_context": _pipa_metrics(shuffled_pipa),
                "deleted_context": _pipa_metrics(deleted_pipa),
            },
            "profile_samples": pipa_profiles["samples_per_family"],
            "validation_catalog": validation,
        },
        "pisc": {
            "protocol": "PIPA hyperparameters frozen; no PISC validation tuning",
            "runtime_config": pisc_config,
            "baseline": pisc_base,
            "train_profile_transfer": pisc_local,
            "zero_shot_pipa_profile": pisc_zero_shot,
            "profile_samples": pisc_profiles["samples_per_family"],
        },
    }
    out = settings.ensure_outputs("phase10")
    (out / "relation_family_contrast.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "invariants": report["invariants"],
        "pipa": {k: report["pipa"][k] for k in ("baseline", "selected_on_validation", "test")},
        "pisc": report["pisc"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
