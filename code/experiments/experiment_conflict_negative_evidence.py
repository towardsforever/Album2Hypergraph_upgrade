"""Isolated conflict-only negative-evidence probe for GoH.

Protocol:
  * fit the existing GoH reliability model on train albums;
  * choose one pre-registered conflict penalty on validation albums;
  * freeze it and evaluate test exactly once.

No consensus, text, path, triangle, or higher-order rule evidence is added.
The script writes only conflict_evidence_* artifacts under outputs/phase10.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
for p in (ROOT, ROOT / "Album2Hypergraph_v2", EXP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import settings
from l0_pipeline import load_test_edges
import experiment_candidate_hypergraph_selective as selective

PENALTIES = (0.00, 0.02, 0.05, 0.10, 0.20)
BOOTSTRAP_REPEATS = 500
SEED = 42


def _top1_by_pair(data, albums):
    albums = {str(x) for x in albums}
    counts = defaultdict(Counter)
    photos = defaultdict(set)
    for node in data["nodes"]:
        if node.album in albums and node.rank == 0:
            counts[(node.album, node.pair)][int(node.label)] += 1
            photos[(node.album, node.pair)].add(node.photo)
    return counts, photos


def _attach_conflict(rows, data, albums):
    counts, photos = _top1_by_pair(data, albums)
    out = {}
    for key, row in rows.items():
        c = counts.get(key, Counter())
        n = sum(c.values())
        shares = {int(label): value / n for label, value in c.items()} if n else {}
        conflict = len(c) > 1
        out[key] = {
            **row,
            "conflict_active": conflict,
            "conflict_top1_counts": dict(c),
            "conflict_top1_shares": shares,
            "conflict_n_photos": len(photos.get(key, set())),
        }
    return out


def _apply(rows, penalty):
    out = {}
    for key, row in rows.items():
        scores = {int(k): float(v) for k, v in row.get("hyper_scores", {}).items()}
        adjusted = dict(scores)
        if row["conflict_active"] and penalty > 0:
            shares = row["conflict_top1_shares"]
            # A photo whose top-1 is not label l is negative evidence for l.
            # No ground truth, rule, consensus, or external signal enters here.
            for label in scores:
                contradiction = 1.0 - float(shares.get(label, 0.0))
                adjusted[label] = scores[label] - penalty * contradiction
        pred = selective._label_from_dist(adjusted)
        out[key] = {**row, "conflict_penalty": penalty,
                    "conflict_scores": adjusted, "conflict_pred": pred}
    return out


def _metrics(rows, pred_key="conflict_pred"):
    correct = total = fixed = broken = changed = 0
    for row in rows.values():
        changed += int(row.get(pred_key) != row.get("hyper_pred"))
        for gt in row.get("gt", []):
            before = row.get("hyper_pred") == gt
            after = row.get(pred_key) == gt
            correct += int(after)
            total += 1
            fixed += int(not before and after)
            broken += int(before and not after)
    attempts = fixed + broken
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "correct": correct, "total": total,
        "fix_edges": fixed, "break_edges": broken,
        "net_edges": fixed - broken, "changed_pairs": changed,
        "attempt_precision": fixed / attempts if attempts else 0.0,
    }


def _base_metrics(rows):
    return _metrics({k: {**v, "conflict_pred": v.get("hyper_pred")} for k, v in rows.items()})


def _select(rows):
    catalog = []
    for penalty in PENALTIES:
        result = _metrics(_apply(rows, penalty))
        catalog.append({"penalty": penalty, **result})
    # Accuracy is the sole selection objective; smaller penalty breaks ties.
    selected = max(catalog, key=lambda x: (x["accuracy"], -x["penalty"]))
    return selected, catalog


def _bootstrap_selection(rows, repeats=BOOTSTRAP_REPEATS, seed=SEED):
    by_album = defaultdict(dict)
    for key, row in rows.items():
        by_album[key[0]][key] = row
    albums = sorted(by_album)
    rng = random.Random(seed)
    chosen = Counter()
    deltas = []
    for _ in range(repeats):
        sampled = [albums[rng.randrange(len(albums))] for _ in albums]
        # Preserve multiplicity by evaluating each sampled album copy separately.
        scores = []
        for penalty in PENALTIES:
            correct = total = base_correct = 0
            for aid in sampled:
                changed = _apply(by_album[aid], penalty)
                m = _metrics(changed)
                b = _base_metrics(by_album[aid])
                correct += m["correct"]; total += m["total"]
                base_correct += b["correct"]
            acc = 100.0 * correct / total if total else 0.0
            scores.append((acc, -penalty, penalty, correct, base_correct, total))
        best = max(scores)
        chosen[best[2]] += 1
        deltas.append(100.0 * (best[3] - best[4]) / best[5] if best[5] else 0.0)
    deltas.sort()
    lo = deltas[int(0.025 * repeats)]
    hi = deltas[min(repeats - 1, int(0.975 * repeats))]
    return {
        "repeats": repeats, "unit": "validation album",
        "selection_frequency": {str(p): chosen[p] / repeats for p in PENALTIES},
        "selected_nonzero_rate": sum(n for p, n in chosen.items() if p > 0) / repeats,
        "best_delta_pt_percentile_95ci": [lo, hi],
    }


def _error_coverage(rows):
    wrong_edges = conflict_wrong = candidate_fixable = 0
    conflict_pairs = 0
    for row in rows.values():
        conflict_pairs += int(row["conflict_active"])
        candidates = set(int(x) for x in row.get("candidate_labels", []))
        for gt in row.get("gt", []):
            if row.get("hyper_pred") != gt:
                wrong_edges += 1
                if row["conflict_active"]:
                    conflict_wrong += 1
                    candidate_fixable += int(int(gt) in candidates)
    return {
        "pairs_with_conflict": conflict_pairs,
        "conflict_pair_rate": conflict_pairs / len(rows) if rows else 0.0,
        "base_wrong_edges": wrong_edges,
        "wrong_edges_with_conflict": conflict_wrong,
        "wrong_edge_conflict_coverage": conflict_wrong / wrong_edges if wrong_edges else 0.0,
        "conflict_wrong_edges_with_gt_candidate": candidate_fixable,
    }


def main():
    graphs = selective.ch.load_photo_graphs()
    data = selective.ch._build_nodes(graphs, mode="top3")
    data["_index"] = selective.ch._prepare_index(data)
    pair_records = selective.ch._records_by_pair(graphs)
    splits = selective.ch._load_splits()
    sets = {k: set(splits[k]) for k in ("train", "val", "test")}

    xtr, ytr, _ = selective.ch._feature_matrix(data, "hypergraph", sets["train"])
    xva, yva, _ = selective.ch._feature_matrix(data, "hypergraph", sets["val"])
    clf, _, _ = selective.ch._fit_reliability(xtr, ytr, xva, yva)

    traced = {}
    for split in ("val", "test"):
        rho = selective.ch._node_reliability_map(clf, data, "hypergraph", sets[split])
        raw = load_test_edges(sets[split])
        rows = selective._pair_trace(data, rho, pair_records, raw, mode="top3")
        traced[split] = _attach_conflict(rows, data, sets[split])

    selected, catalog = _select(traced["val"])
    frozen = float(selected["penalty"])
    val_eval = _metrics(_apply(traced["val"], frozen))
    test_rows = _apply(traced["test"], frozen)
    test_eval = _metrics(test_rows)
    val_base = _base_metrics(traced["val"])
    test_base = _base_metrics(traced["test"])
    summary = {
        "protocol": "GoH reliability fit on train; one penalty selected once on validation; test frozen",
        "signal": "conflict-only negative evidence from cross-photo top-1 disagreement",
        "excluded_sources": ["consensus", "text", "path rules", "triangle rules", "image rationale"],
        "pre_registered_penalties": list(PENALTIES),
        "selection_objective": "validation accuracy; smaller penalty tie-break",
        "selected_penalty": frozen,
        "validation_catalog": catalog,
        "validation": {"baseline": val_base, "frozen_penalty": val_eval,
                       "delta_pt": val_eval["accuracy"] - val_base["accuracy"]},
        "test": {"baseline": test_base, "frozen_penalty": test_eval,
                 "delta_pt": test_eval["accuracy"] - test_base["accuracy"]},
        "validation_bootstrap_stability": _bootstrap_selection(traced["val"]),
        "validation_error_coverage": _error_coverage(traced["val"]),
        "test_error_coverage": _error_coverage(traced["test"]),
    }

    out = settings.ensure_outputs("phase10")
    json_path = out / "conflict_evidence_results.json"
    md_path = out / "conflict_evidence_report.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    b = summary["validation_bootstrap_stability"]
    lines = [
        "# Conflict-only negative evidence probe", "",
        "Strict protocol: train fits the existing GoH reliability model; validation selects one pre-registered penalty; test is evaluated once after freezing.", "",
        "| Split | GoH baseline | Conflict-only | Delta | Fix / break | Precision |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("validation", "test"):
        item = summary[name]; ev = item["frozen_penalty"]
        lines.append(f"| {name} | {item['baseline']['accuracy']:.2f}% | {ev['accuracy']:.2f}% | {item['delta_pt']:+.2f}pt | {ev['fix_edges']} / {ev['break_edges']} | {100*ev['attempt_precision']:.1f}% |")
    lines += ["", f"Selected penalty: `{frozen:.2f}`.",
              f"Validation album-bootstrap selected a non-zero penalty in {100*b['selected_nonzero_rate']:.1f}% of {b['repeats']} replicates.",
              "", "No consensus, text, path-rule, triangle-rule, or image-rationale evidence was used."]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
