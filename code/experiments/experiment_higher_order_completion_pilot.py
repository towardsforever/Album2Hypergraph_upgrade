"""Pilot: masked-edge completion with higher-order GoH tree evidence.

The target edge is removed before support paths are extracted. Rules are mined
from training albums only; validation selects the completion threshold and
weight, and the test split is evaluated once with frozen settings.
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
for p in (ROOT, ROOT / "Album2Hypergraph_v2", EXP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import settings
from l0_pipeline import load_test_edges
import experiment_candidate_hypergraph_selective as selective
import experiment_higher_order_consistency as hoc


def _masked_paths(rows, key, max_len=3):
    """Extract support paths after masking the target pair itself."""
    album, target = key
    pairs = {
        pair: row for (aid, pair), row in rows.items()
        if aid == album and tuple(pair) != tuple(target)
    }
    if not pairs:
        return []
    hoc.graph_rows = pairs
    graph = list(pairs)
    return hoc._paths_for_target(graph, tuple(target), max_len=max_len)


def _attach_completion(rows, rules, max_len=3):
    out = {}
    for key, row in rows.items():
        scores = defaultdict(float)
        hits = []
        for body, mids in _masked_paths(rows, key, max_len=max_len):
            rule = rules.get(body)
            if rule is None:
                continue
            weight = float(rule["confidence"]) * (0.5 ** max(0, len(body) - 1))
            scores[int(rule["head"])] += weight
            hits.append({"body": rule["body"], "head": rule["head"],
                         "weight": round(weight, 6), "support": rule["support"]})
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        pred = ranked[0][0] if ranked else None
        strength = ranked[0][1] if ranked else 0.0
        margin = strength - (ranked[1][1] if len(ranked) > 1 else 0.0)
        out[key] = {**row, "completion_pred": pred, "completion_strength": strength,
                    "completion_margin": margin, "completion_hits": hits}
    return out


def _evaluate(rows, beta, min_strength, min_hits):
    total = correct = fixed = broken = changed = attempted = 0
    for row in rows.values():
        pred = row.get("hyper_pred")
        use = (row.get("completion_pred") is not None and
               row.get("completion_strength", 0.0) >= min_strength and
               len(row.get("completion_hits", [])) >= min_hits)
        if use:
            attempted += 1
            pred = row["completion_pred"] if beta >= 0.5 else row.get("hyper_pred")
        changed += int(pred != row.get("hyper_pred"))
        for gt in row.get("gt", []):
            total += 1; correct += int(pred == gt)
            before = row.get("hyper_pred") == gt; after = pred == gt
            fixed += int((not before) and after); broken += int(before and (not after))
    return {"accuracy": 100 * correct / total if total else 0.0,
            "total": total, "correct": correct, "fixed": fixed,
            "broken": broken, "net": fixed - broken, "changed": changed,
            "attempted": attempted, "attempt_rate": attempted / total if total else 0.0,
            "precision": fixed / (fixed + broken) if fixed + broken else 0.0}


def _trace():
    graphs = selective.ch.load_photo_graphs()
    data = selective.ch._build_nodes(graphs, mode="top3")
    data["_index"] = selective.ch._prepare_index(data)
    records = selective.ch._records_by_pair(graphs)
    splits = selective.ch._load_splits()
    sets = {k: set(splits[k]) for k in ("train", "val", "test")}
    xtr, ytr, _ = selective.ch._feature_matrix(data, "hypergraph", sets["train"])
    xva, yva, _ = selective.ch._feature_matrix(data, "hypergraph", sets["val"])
    clf, _, _ = selective.ch._fit_reliability(xtr, ytr, xva, yva)
    out = {}
    for name in ("train", "val", "test"):
        rho = selective.ch._node_reliability_map(clf, data, "hypergraph", sets[name])
        out[name] = selective._pair_trace(data, rho, records,
                                           load_test_edges(sets[name]), mode="top3")
    return out


def main():
    traced = _trace()
    raw_rules, _ = hoc._mine_rules(traced["train"], max_len=3)
    stable_keys, stability = hoc._bootstrap_filter(traced["train"], repeats=20, min_frequency=0.8)
    rules = {k: v for k, v in raw_rules.items() if k in stable_keys}
    val = _attach_completion(traced["val"], rules)
    test = _attach_completion(traced["test"], rules)
    catalog = []
    # Include an explicit no-op candidate; completion must earn its way past
    # the unchanged GoH baseline on validation.
    for beta in (0.0, 0.5, 1.0):
        for min_strength in (0.05, 0.10, 0.20, 0.40, 0.60):
            for min_hits in (1, 2, 3):
                ev = _evaluate(val, beta, min_strength, min_hits)
                catalog.append({"beta": beta, "min_strength": min_strength,
                                "min_hits": min_hits, **ev})
    # Prefer accuracy, then correction precision, then fewer attempted edits.
    selected = max(catalog, key=lambda x: (x["accuracy"], x["precision"], -x["attempt_rate"]))
    test_eval = _evaluate(test, selected["beta"], selected["min_strength"], selected["min_hits"])
    base = _evaluate(test, 0.0, 1e9, 99)
    summary = {
        "protocol": "masked target edge; train rules, validation selection, frozen test",
        "max_path_length": 3, "max_branches": 3,
        "rules": {"raw": len(raw_rules), "stable": len(rules),
                  "bootstrap_repeats": 20, "min_frequency": 0.8,
                  "stability": {str(k): stability.get(str(k), 0.0) for k in stable_keys}},
        "selected": selected, "test_base": base, "test_completion": test_eval,
        "delta_pt": test_eval["accuracy"] - base["accuracy"],
    }
    out = settings.ensure_outputs("phase10")
    (out / "higher_order_completion_pilot.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "higher_order_completion_pilot.md").write_text(
        f"# Higher-order completion pilot\n\n"
        f"Masked-edge GoH baseline: {base['accuracy']:.2f}%\n\n"
        f"Completion: {test_eval['accuracy']:.2f}% ({summary['delta_pt']:+.2f}pt)\n\n"
        f"Fixed/broken: {test_eval['fixed']}/{test_eval['broken']}; "
        f"precision: {100*test_eval['precision']:.1f}%; "
        f"attempt rate: {100*test_eval['attempt_rate']:.1f}%.\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
