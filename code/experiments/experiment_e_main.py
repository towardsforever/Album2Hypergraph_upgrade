"""Phase 4a main experiment.

L0 deterministic hypergraph inference: evaluate on test, compare a minimal
counterfactual, and export compact stats. The reusable workflow lives in
`l0_pipeline.py`.
"""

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

from agents.v4.consensus import AGENT_ORDER
from config import settings
from l0_pipeline import build_pipeline, edge_acc, load_test_edges, predict_pairs
MEMORY = settings.OUTPUTS_DIR / "phase3" / "memory"

__all__ = ["build_pipeline", "load_test_edges", "predict_pairs", "edge_acc", "main"]


def main(tune=True, memory_root=None, output_phase="phase4"):
    t0 = time.time()
    out = settings.ensure_outputs(output_phase)
    with open(settings.CONFIG_DIR / "splits.json", encoding="utf-8") as f:
        splits = json.load(f)

    retriever, agents, consensus = build_pipeline(memory_root or MEMORY)
    weights = consensus.weights

    # ---- 测试集评估 ----
    test_pairs = load_test_edges(set(splits["test"]))
    preds = predict_pairs(retriever, agents, consensus, test_pairs.keys())
    main_res = edge_acc(preds, test_pairs)

    n = main_res["n_edges"]

    # ---- Hard subset ----
    hard_l0_c = hard_t = 0
    for pk, rec in test_pairs.items():
        ev = retriever.store.get_pair_evidence(pk[0], *pk[1])
        if not ev or ev.get("cross_conf", 1.0) >= 0.5:
            continue
        pred = preds.get(pk, {}).get("pred")
        for gt in rec["edges"]:
            if isinstance(gt, int):
                hard_t += 1
                hard_l0_c += (pred == gt)
    main_res["hard_subset"] = {
        "n_edges": hard_t,
        "l0": hard_l0_c / hard_t * 100 if hard_t else 0.0,
    }

    # ---- Minimal counterfactual ----
    abl = {}
    for name, w in {
        "no_hypergraph": {"hypergraph": 0.0},
    }.items():
        preds_ab = predict_pairs(retriever, agents, consensus, test_pairs.keys(), weights=w)
        abl[name] = edge_acc(preds_ab, test_pairs)["l0"]

    # ---- Agent stats + trajectories ----
    agree = Counter()
    uncertain = 0
    with open(out / "predictions_test.jsonl", "w", encoding="utf-8") as f:
        for pk, res in preds.items():
            if res.get("uncertain"):
                uncertain += 1
            for a_out in res.get("agents", []):
                if a_out["scores"]:
                    top = max(a_out["scores"].items(), key=lambda kv: kv[1])[0]
                    agree[a_out["agent"]] += (top == res.get("pred"))
            f.write(json.dumps({
                "album": pk[0],
                "pair": list(pk[1]),
                "pred": res.get("pred"),
                "uncertain": res.get("uncertain"),
                "agents": {a["agent"]: {
                    "scores": {str(k): round(v, 4) for k, v in a["scores"].items()},
                    "flags": a["flags"],
                } for a in res.get("agents", [])},
            }, ensure_ascii=False) + "\n")
    n_pairs = len(preds)
    stats = {
        "agreement_with_final": {k: agree[k] / n_pairs if n_pairs else 0.0 for k in AGENT_ORDER},
        "uncertain_rate": uncertain / n_pairs if n_pairs else 0.0,
        "n_pairs": n_pairs,
    }
    with open(out / "agent_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    results = {
        "test_albums": len(splits["test"]),
        "weights": weights,
        "edge_acc": main_res,
        "ablations": abl,
        "agent_stats": stats,
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(out / "e_main_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n=== L0 测试集（边级保守口径, {n} 边）===")
    print(f"L0 完整: {main_res['l0']:.2f}%  | MLLM top-1: {main_res['mllm_top1']:.2f}%")
    print(f"消融: " + "  ".join(f"{k}={v:.2f}%" for k, v in abl.items()))
    hs = main_res["hard_subset"]
    print(f"疑难子集(相册证据低置信, {hs['n_edges']}边): L0={hs['l0']:.2f}%")
    print(f"不确定边占比: {stats['uncertain_rate']*100:.1f}%")
    print(f"输出 -> {out}")
    return results


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-tune", action="store_true", help="compatibility no-op")
    parser.add_argument("--memory-root", default=None, help="optional retriever memory root")
    parser.add_argument("--output-phase", default="phase4", help="output directory under outputs/")
    args = parser.parse_args()
    main(
        tune=not args.no_tune,
        memory_root=Path(args.memory_root) if args.memory_root else None,
        output_phase=args.output_phase,
    )
