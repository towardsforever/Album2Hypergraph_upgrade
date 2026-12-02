"""Audit the historical PISC 85.58 mAP artifact.

The audit intentionally separates three quantities that were previously mixed:
top-1 classification, top-3 candidate containment, and AP obtained from simple
top-3 score pooling.  It does not tune on the test split and does not claim to
reproduce the historical trace-reader model, whose training script and
per-edge probabilities are absent from the workspace.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "PISC" / "processed_ml_edges_results.jsonl"
OUT = ROOT / "outputs" / "phase10"
CLASSES = ("friends", "family-members", "couple", "professional", "commercial", "no-relationship")
CI = {name: i for i, name in enumerate(CLASSES)}
RANK_W = (0.6, 0.3, 0.1)
CONF_W = {"High": 3.0, "Moderately High": 2.0, "Medium": 1.0,
          "Moderate": 1.0, "Moderately Low": 0.0, "Low": 0.0}
HISTORICAL_AP = {
    "friends": 0.7731, "family-members": 0.7965, "couple": 0.9277,
    "professional": 0.9017, "commercial": 0.8835, "no-relationship": 0.8525,
}


def load_rows():
    rows = [json.loads(line) for line in DATA.open(encoding="utf-8")]
    by_photo = defaultdict(list)
    for row in rows:
        by_photo[str(row["photo_id"])].append(row)
    return rows, by_photo


def test_photos(photo_ids):
    ids = sorted(photo_ids)
    rng = random.Random(42)
    rng.shuffle(ids)
    cut = int(len(ids) * 0.75)
    return set(ids[cut:])


def score_row(row, mode):
    scores = np.zeros(len(CLASSES), dtype=float)
    labels = row.get("pseudo_labels") or []
    for rank, item in enumerate(labels[:3]):
        label = item.get("relation")
        if label not in CI:
            continue
        if mode == "top1" and rank > 0:
            continue
        rank_weight = 1.0 if mode == "confidence" else RANK_W[rank]
        conf_weight = 1.0 if mode == "rank" else CONF_W.get(item.get("confidence", ""), 0.0)
        scores[CI[label]] += rank_weight * conf_weight
    return scores


def evaluate(rows, name):
    y = np.zeros((len(rows), len(CLASSES)), dtype=int)
    for i, row in enumerate(rows):
        if row.get("ground_truth") in CI:
            y[i, CI[row["ground_truth"]]] = 1
    result = {"n_edges": len(rows), "methods": {}}
    for mode in ("top1", "rank", "confidence", "rank_conf"):
        scores = np.vstack([score_row(row, mode) for row in rows])
        pred = scores.argmax(axis=1)
        truth = y.argmax(axis=1)
        aps = [float(average_precision_score(y[:, i], scores[:, i])) for i in range(len(CLASSES))]
        result["methods"][mode] = {
            "accuracy": float(np.mean(pred == truth)),
            "mAP": float(np.mean(aps)),
            "AP": {CLASSES[i]: aps[i] for i in range(len(CLASSES))},
        }
    result["containment"] = {
        "top1": float(sum((row.get("pseudo_labels") or [{}])[0].get("relation") == row.get("ground_truth") for row in rows) / len(rows)),
        "top3": float(sum(row.get("ground_truth") in {x.get("relation") for x in (row.get("pseudo_labels") or [])[:3]} for row in rows) / len(rows)),
    }
    return result


def main():
    rows, by_photo = load_rows()
    test = test_photos(by_photo)
    test_rows = [row for row in rows if str(row["photo_id"]) in test]
    full = evaluate(rows, "full")
    heldout = evaluate(test_rows, "test")
    historical = {
        "mAP": float(np.mean(list(HISTORICAL_AP.values()))),
        "AP": HISTORICAL_AP,
        "source": "outputs/phase7/coverage_map_results.json",
        "reproducible": False,
        "missing": ["generating script", "per-edge probability file", "exact evaluator/split manifest"],
    }
    out = {
        "protocol": {"seed": 42, "split": "60/15/25 photo-level; audit uses held-out 25%", "n_rows": len(rows), "n_test_rows": len(test_rows)},
        "full_dataset": full,
        "designated_test": heldout,
        "historical_85_58": historical,
        "interpretation": {
            "top3_is_candidate_evidence": True,
            "simple_top3_vote_reproduces_85_58": False,
            "recommended_reuse": "Use top-3 rank/confidence scores as a candidate-closed input channel to GoH/L3; do not copy historical AP as a reproduced result.",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pisc_85_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# PISC 85.58 audit", "", "历史值是宏平均 mAP，不是准确率，也不是已复现的 top-1/top-3 投票结果。", ""]
    for title, block in (("Full dataset", full), ("Designated test split", heldout)):
        lines += [f"## {title}", "", "| method | accuracy | mAP |", "|---|---:|---:|"]
        for method, value in block["methods"].items():
            lines.append(f"| {method} | {value['accuracy'] * 100:.2f}% | {value['mAP'] * 100:.2f}% |")
        lines += [f"", "top-1 containment: %.2f%%; top-3 containment: %.2f%%." % (block["containment"]["top1"] * 100, block["containment"]["top3"] * 100), ""]
    lines += ["## Historical artifact", "", "| class | AP |", "|---|---:|"]
    for label, value in HISTORICAL_AP.items():
        lines.append(f"| {label} | {value * 100:.2f}% |")
    lines += ["| **mAP** | **85.58%** |", "", "The artifact has no generating script, per-edge probabilities, or exact split/evaluator manifest. It should guide feature design, not be merged into the reproducible headline.", "", "Recommended reuse: retain top-3 rank/confidence scores as candidate-closed evidence for the PISC extreme-GoH/L3 branch; the historical gain came from an additional reasoning-trace reader, not simple vote pooling alone."]
    (OUT / "pisc_85_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"full": full["methods"], "test": heldout["methods"], "historical_mAP": historical["mAP"]}, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    main()
