"""Hypergraph correction probe.

This probe compares the baseline album-memory path with a hypergraph-guided
memory path, then isolates the subsets where higher-order structures help or
hurt. The goal is not to maximize a single score, but to understand where
hypergraph evidence is actually correcting the base prediction.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from l0_pipeline import build_pipeline, edge_acc, load_test_edges, predict_pairs

DEFAULT_MEMORY = settings.OUTPUTS_DIR / "phase3" / "memory"
DEFAULT_HG_MEMORY = settings.OUTPUTS_DIR / "phase3_goh_top3" / "memory"


def _predict(memory_root, splits):
    retriever, agents, consensus = build_pipeline(memory_root)
    test_pairs = load_test_edges(set(splits["test"]))
    preds = predict_pairs(retriever, agents, consensus, test_pairs.keys())
    return retriever, preds, test_pairs


def _bucket_stats(base_preds, hg_preds, test_pairs, retriever):
    buckets = {
        "all": [],
        "changed": [],
        "fixed": [],
        "broken": [],
        "high_order_support": [],
        "conflict_heavy": [],
        "uncertain": [],
    }
    for pk, rec in test_pairs.items():
        base_pred = base_preds.get(pk, {}).get("pred")
        hg_pred = hg_preds.get(pk, {}).get("pred")
        pkg = retriever.fetch(pk[0], *pk[1])
        ev = pkg.get("evidence") or {}
        hypergraph_view = pkg.get("hypergraph_view") or {}
        hyperedges = pkg.get("hyperedges") or []
        is_high_order = any(int(he.get("order", 0)) >= 3 for he in hyperedges if he.get("type") == "evidence")
        conflict_heavy = bool(pkg.get("neg_hits") or pkg.get("evidence_context", {}).get("pair_conflicts"))
        uncertain = bool(ev.get("flags") and "conflict" in ev.get("flags")) or float(ev.get("cross_conf", 0.0)) <= 0.7
        row = {
            "pk": [pk[0], list(pk[1])],
            "base": base_pred,
            "hypergraph": hg_pred,
            "gt": [gt for gt in rec["edges"] if isinstance(gt, int)],
            "selected_count": int(hypergraph_view.get("selected_count", 0)),
            "n_higher_order": int(ev.get("n_topology_structures", 0)),
            "cross_conf": float(ev.get("cross_conf", 0.0)),
            "consistency": float(ev.get("consistency", 0.0)),
            "flags": list(ev.get("flags") or []),
        }
        buckets["all"].append(row)
        if base_pred != hg_pred:
            buckets["changed"].append(row)
        if any(hg_pred == gt for gt in row["gt"]):
            if not any(base_pred == gt for gt in row["gt"]):
                buckets["fixed"].append(row)
        elif any(base_pred == gt for gt in row["gt"]):
            buckets["broken"].append(row)
        if is_high_order:
            buckets["high_order_support"].append(row)
        if conflict_heavy:
            buckets["conflict_heavy"].append(row)
        if uncertain:
            buckets["uncertain"].append(row)
    return buckets


def _acc_from_rows(rows, pred_key):
    correct = total = 0
    for row in rows:
        for gt in row["gt"]:
            total += 1
            correct += int(row[pred_key] == gt)
    return 100.0 * correct / total if total else 0.0, correct, total


def _pair_shift_stats(rows):
    fix = break_ = 0
    changed = 0
    for row in rows:
        if row["base"] != row["hypergraph"]:
            changed += 1
        for gt in row["gt"]:
            base_ok = row["base"] == gt
            hg_ok = row["hypergraph"] == gt
            fix += int((not base_ok) and hg_ok)
            break_ += int(base_ok and (not hg_ok))
    return {"fix_edges": fix, "break_edges": break_, "net_edges": fix - break_, "changed_pairs": changed}


def main(base_memory=None, hg_memory=None):
    t0 = time.time()
    out = settings.ensure_outputs("phase10")
    with (settings.CONFIG_DIR / "splits.json").open(encoding="utf-8") as f:
        splits = json.load(f)

    base_retriever, base_preds, test_pairs = _predict(Path(base_memory) if base_memory else DEFAULT_MEMORY, splits)
    hg_retriever, hg_preds, _ = _predict(Path(hg_memory) if hg_memory else DEFAULT_HG_MEMORY, splits)

    base_res = edge_acc(base_preds, test_pairs)
    hg_res = edge_acc(hg_preds, test_pairs)
    buckets = _bucket_stats(base_preds, hg_preds, test_pairs, hg_retriever)

    summary = {
        "baseline": base_res,
        "hypergraph": hg_res,
        "delta": {
            "l0": round(hg_res["l0"] - base_res["l0"], 4),
            "mllm_top1": round(hg_res["mllm_top1"] - base_res["mllm_top1"], 4),
        },
        "buckets": {},
        "runtime_sec": round(time.time() - t0, 1),
    }
    for name, rows in buckets.items():
        base_acc, base_correct, base_total = _acc_from_rows(rows, "base")
        hg_acc, hg_correct, hg_total = _acc_from_rows(rows, "hypergraph")
        summary["buckets"][name] = {
            "n_pairs": len(rows),
            "n_edges": hg_total,
            "base": {"accuracy": base_acc, "correct": base_correct, "total": base_total},
            "hypergraph": {"accuracy": hg_acc, "correct": hg_correct, "total": hg_total},
            "delta_pt": round(hg_acc - base_acc, 4),
            "shift": _pair_shift_stats(rows),
        }

    path = out / "hypergraph_correction_probe.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {path}")
    return summary


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-memory", default=None)
    parser.add_argument("--hg-memory", default=None)
    args = parser.parse_args()
    main(base_memory=args.base_memory, hg_memory=args.hg_memory)
