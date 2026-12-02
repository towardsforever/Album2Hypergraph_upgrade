"""GoHC evaluated on the paper's 83.10% candidate-coupled GoH interface."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]
from config import settings
import experiment_candidate_hypergraph_selective as chs
import experiment_candidate_hypergraph_reliability as ch
from experiments.experiment_gpcc import _load_cache
from graph.source_calibrated import build_source_profile, rerank
from l0_pipeline import load_test_edges


def attach(rows, cache, weight=0.06, margin=0.15, stability=0.50, groups=1, context_only=False):
    out = {}
    for key, row in rows.items():
        pkg = cache.get(key)
        if not pkg:
            out[key] = row
            continue
        profile = build_source_profile(row.get("candidate_labels") or [],
            (pkg.get("hypergraph_view") or {}).get("selected_hyperedges") or [],
            pair_key=key[1], context_evidence=(pkg.get("evidence_context") or {}).get("context_evidence"),
            photo_overlap_gate=0.5, person_overlap_gate=0.6)
        _, corrected, trace = rerank(row.get("hyper_scores") or {}, row.get("candidate_labels") or [], profile,
            weight=weight, base_margin_gate=margin, stability_gate=stability,
            min_groups=groups, min_context_support=1, context_only=context_only)
        gohc_pred = max(corrected, key=corrected.get) if corrected else row.get("hyper_pred")
        out[key] = {**row, "gohc_pred": gohc_pred, "gohc_trace": trace}
    return out


def main():
    graphs = ch.load_photo_graphs(); data = ch._build_nodes(graphs, mode="top3"); data["_index"] = ch._prepare_index(data)
    records = ch._records_by_pair(graphs); splits = ch._load_splits()
    val_pairs = load_test_edges(set(splits["val"])); test_pairs = load_test_edges(set(splits["test"]))
    Xtr, ytr, _ = ch._feature_matrix(data, "hypergraph", set(splits["train"]))
    Xva, yva, _ = ch._feature_matrix(data, "hypergraph", set(splits["val"]))
    clf, _, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    val = chs._pair_trace(data, ch._node_reliability_map(clf, data, "hypergraph", set(splits["val"])), records, val_pairs)
    test = chs._pair_trace(data, ch._node_reliability_map(clf, data, "hypergraph", set(splits["test"])), records, test_pairs)
    val_rule, _ = chs._select_validation_rule(val)
    base_val = chs._evaluate_rule(val, chs._rule_by_name(val_rule["name"]))
    base_test = chs._evaluate_rule(test, chs._rule_by_name(val_rule["name"]))
    _, val_cache = _load_cache(splits["val"]); _, test_cache = _load_cache(splits["test"])
    v = attach(val, val_cache, context_only=False); t = attach(test, test_cache, context_only=False)
    # The paper's 83.10% reference is the raw candidate-hypergraph branch.
    raw_v = chs._accuracy(v, "hyper_pred"); raw_t = chs._accuracy(t, "hyper_pred")
    val_g = chs._accuracy({k: {**r, "pred": r["gohc_pred"]} for k, r in v.items()}, "pred")
    test_g = chs._accuracy({k: {**r, "pred": r["gohc_pred"]} for k, r in t.items()}, "pred")
    def compact(x):
        return {k: x.get(k) for k in ("accuracy", "correct", "total", "changed_pairs", "fix_edges", "break_edges", "precision") if k in x}
    result = {"protocol": "candidate-coupled 83.10% GoH interface; validation selected gate; test frozen",
              "raw_hypergraph_validation": compact(raw_v), "raw_hypergraph_test": compact(raw_t),
              "gated_validation": compact(base_val), "gated_test": compact(base_test),
              "gohc_validation": compact(val_g), "gohc_test": compact(test_g),
              "delta_vs_83_10_pt": test_g["accuracy"] - raw_t["accuracy"],
              "applied_validation": sum(bool(r.get("gohc_trace", {}).get("applied")) and r.get("use_hyper") for r in v.values()),
              "applied_test": sum(bool(r.get("gohc_trace", {}).get("applied")) and r.get("use_hyper") for r in t.values()),
              "candidate_closed": True}
    out = settings.ensure_outputs("phase10"); (out / "gohc_candidate_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
