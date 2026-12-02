"""
Conservative local pilot for high-order hypergraph correction.

This experiment keeps the main candidate-coupled hypergraph pipeline fixed
and only enables hyperedge mixing on a small, high-risk subset of pairs.
The goal is to test whether a localized correction head can produce a
meaningful accuracy lift before wider rollout.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from l0_pipeline import build_pipeline, edge_acc, load_test_edges, predict_pairs, tune_weights


def _load_weights():
    path = settings.CONFIG_DIR / "hypergraph_weights.json"
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "hypergraph" in data:
            return data
    return None


def _pilot_gate(pkg, selected_min, evidence_min, cross_conf_max, consistency_max):
    ev = pkg.get("evidence") or {}
    hv = pkg.get("hypergraph_view") or {}
    ctx = pkg.get("evidence_context") or {}
    hyperedges = pkg.get("hyperedges") or []
    evidence_hyperedges = [
        he for he in hyperedges
        if he.get("type") == "evidence" and int(he.get("order", 0)) >= 3
    ]
    conflict_hyperedges = [
        he for he in hyperedges
        if he.get("type") == "conflict" or he.get("target_conflict")
    ]
    conflict_docs = len(ctx.get("pair_conflicts") or []) + len(ctx.get("pair_negative_violations") or [])
    selected_count = int(hv.get("selected_count", 0))
    cross_conf = float(ev.get("cross_conf", 1.0))
    consistency = float(ev.get("consistency", 0.0))

    return (
        len(evidence_hyperedges) >= evidence_min
        and selected_count >= selected_min
        and (
            conflict_docs > 0
            or len(conflict_hyperedges) > 0
            or cross_conf <= cross_conf_max
            or consistency <= consistency_max
        )
    )


def _predict_with_gate(retriever, agents, consensus, pair_keys, transform):
    preds = {}
    gate = {}
    for album, (p1, p2) in pair_keys:
        pkg = retriever.fetch(album, p1, p2)
        if pkg["evidence"] is None:
            preds[(album, (p1, p2))] = {
                "pred": None,
                "uncertain": True,
                "prediction_set": [],
                "agents": [],
            }
            gate[(album, (p1, p2))] = False
            continue
        pkg = transform(dict(pkg))
        gate[(album, (p1, p2))] = bool(pkg.get("_pilot_gate", False))
        outs = [a.evaluate(pkg) for a in agents]
        fused = consensus.fuse(outs)
        fused["agents"] = outs
        preds[(album, (p1, p2))] = fused
    return preds, gate


def main(mix=0.15, selected_min=2, evidence_min=2, cross_conf_max=0.80,
         consistency_max=0.70, tune=False):
    t0 = time.time()
    out = settings.ensure_outputs("phase10")
    with open(settings.CONFIG_DIR / "splits.json", encoding="utf-8") as f:
        splits = json.load(f)

    weights = _load_weights()
    if weights is None and tune:
        retriever0, agents0, consensus0 = build_pipeline()
        val_pairs = load_test_edges(set(splits["val"]))
        weights, best_acc = tune_weights(retriever0, agents0, consensus0, val_pairs)
        print(f"weight tuning on val: {best_acc:.2f}% -> {weights}")
    retriever, agents, consensus = build_pipeline(consensus_weights=weights)

    test_pairs = load_test_edges(set(splits["test"]))
    preds_base = predict_pairs(retriever, agents, consensus, test_pairs.keys())
    base_res = edge_acc(preds_base, test_pairs)

    target_pairs = set()

    def transform(pkg):
        hit = _pilot_gate(
            pkg,
            selected_min=selected_min,
            evidence_min=evidence_min,
            cross_conf_max=cross_conf_max,
            consistency_max=consistency_max,
        )
        pkg["_pilot_gate"] = hit
        if hit:
            pkg["hyperedge_mix"] = mix
        else:
            pkg["hyperedge_mix"] = 0.0
        return pkg

    preds_pilot, gate = _predict_with_gate(
        retriever, agents, consensus, test_pairs.keys(), transform
    )
    pilot_res = edge_acc(preds_pilot, test_pairs)

    for pk, hit in gate.items():
        if hit:
            target_pairs.add(pk)
    target_by_pair = {pk: test_pairs[pk] for pk in target_pairs}
    base_target_res = edge_acc(preds_base, target_by_pair) if target_by_pair else {"n_edges": 0, "l0": 0.0, "mllm_top1": 0.0}
    pilot_target_res = edge_acc(preds_pilot, target_by_pair) if target_by_pair else {"n_edges": 0, "l0": 0.0, "mllm_top1": 0.0}

    target_edge_count = pilot_target_res["n_edges"]
    gate_stats = {
        "target_pairs": len(target_pairs),
        "target_pair_rate": len(target_pairs) / len(test_pairs) if test_pairs else 0.0,
        "target_edge_count": target_edge_count,
        "mix": mix,
        "selected_min": selected_min,
        "evidence_min": evidence_min,
        "cross_conf_max": cross_conf_max,
        "consistency_max": consistency_max,
    }

    summary = {
        "baseline": base_res,
        "pilot": pilot_res,
        "delta": {
            "l0": round(pilot_res["l0"] - base_res["l0"], 4),
            "mllm_top1": round(pilot_res["mllm_top1"] - base_res["mllm_top1"], 4),
        },
        "target_subset": {
            "baseline": base_target_res,
            "pilot": pilot_target_res,
            "delta": {
                "l0": round(pilot_target_res["l0"] - base_target_res["l0"], 4),
                "mllm_top1": round(pilot_target_res["mllm_top1"] - base_target_res["mllm_top1"], 4),
            },
        },
        "gate_stats": gate_stats,
        "runtime_sec": round(time.time() - t0, 1),
    }

    out_path = out / "hypergraph_pilot_local.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"baseline l0={base_res['l0']:.2f}%  pilot l0={pilot_res['l0']:.2f}%  delta={summary['delta']['l0']:+.2f}pt")
    print(f"target subset pairs={gate_stats['target_pairs']} edges={target_edge_count} "
          f"baseline={base_target_res['l0']:.2f}% pilot={pilot_target_res['l0']:.2f}% "
          f"delta={summary['target_subset']['delta']['l0']:+.2f}pt")
    print(f"output -> {out_path}")
    return summary


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix", type=float, default=0.15)
    parser.add_argument("--selected-min", type=int, default=2)
    parser.add_argument("--evidence-min", type=int, default=2)
    parser.add_argument("--cross-conf-max", type=float, default=0.80)
    parser.add_argument("--consistency-max", type=float, default=0.70)
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    main(
        mix=args.mix,
        selected_min=args.selected_min,
        evidence_min=args.evidence_min,
        cross_conf_max=args.cross_conf_max,
        consistency_max=args.consistency_max,
        tune=args.tune,
    )
