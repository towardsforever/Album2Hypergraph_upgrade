"""L2 试点脚本：抽 N 条疑难边跑 Debate。

  python Album2Hypergraph_v2/mllm/pilot_judge.py --n 50          # Mock 离线
  python Album2Hypergraph_v2/mllm/pilot_judge.py --n 50 --real   # 真实 API（需 key）
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    os.environ["MLLM_MOCK"] = "0" if args.real else "1"

    from config import settings
    from experiments.experiment_e_main import (
        build_pipeline, load_test_edges, predict_pairs, MEMORY,
    )
    from agents.v4.debate_agent import DebateAgent
    from mllm.client import validate_verdict

    with open(settings.CONFIG_DIR / "splits.json", encoding="utf-8") as f:
        splits = json.load(f)
    retriever, agents, consensus = build_pipeline()
    test_pairs = load_test_edges(set(splits["test"]))
    preds = predict_pairs(retriever, agents, consensus, test_pairs.keys())
    uncertain = [pk for pk, res in preds.items() if res.get("uncertain")][:args.n]
    print(f"疑难边抽样: {len(uncertain)}/{args.n}（测试集不确定边共 "
          f"{sum(1 for r in preds.values() if r.get('uncertain'))} 条）")

    debate = DebateAgent()
    n_valid = n_agree = n_fallback = 0
    t0 = time.time()
    for pk in uncertain:
        pkg = retriever.fetch(pk[0], *pk[1])
        outs = [a.evaluate(pkg) for a in agents]
        fused = consensus.fuse(outs)
        final_pred, verdict, fallback = debate.judge_edge(pkg, fused, outs)
        if fallback:
            n_fallback += 1
        elif verdict and validate_verdict(verdict)[0]:
            n_valid += 1
            n_agree += (final_pred == fused.get("pred"))
    dt = time.time() - t0
    mode = "真实API" if args.real else "Mock"
    print(f"[{mode}] 有效 JSON: {n_valid}/{len(uncertain)}  "
          f"与 Mode A 一致: {n_agree}/{len(uncertain)}  回退: {n_fallback}  "
          f"总耗时 {dt:.1f}s（均 {dt / max(1, len(uncertain)):.2f}s/条）")
    return {"n": len(uncertain), "valid": n_valid, "agree": n_agree,
            "fallback": n_fallback, "seconds": dt}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
