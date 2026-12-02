"""Phase 5 产线：Conformal 校准 + 纠错有效性 + Case Study 导出。

python Album2Hypergraph_v2/experiments/experiment_f_conformal.py
流程：L0 在 58 验证相册上校准（α=0.1）→ 97 测试相册上应用预测集
      → 覆盖率/平均集大小/多元素集比例 → 纠错有效性（含 L2 若已跑）→ 案例导出
输出：outputs/phase5/{conformal_report.json, correction_report.json, case_studies.json}
"""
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
from models import conformal
from evaluation.correction_metrics import correction_report, pick_case_studies
from experiments.experiment_e_main import (
    build_pipeline, load_test_edges, predict_pairs,
)

ALPHA = 0.1


def pair_dists(preds):
    """fused final_scores → 归一化分布。"""
    out = {}
    for pk, res in preds.items():
        fs = {int(k): v for k, v in (res.get("final_scores") or {}).items()}
        out[pk] = conformal.normalize(fs)
    return out


def main():
    t0 = time.time()
    out = settings.ensure_outputs("phase5")
    with open(settings.CONFIG_DIR / "splits.json", encoding="utf-8") as f:
        splits = json.load(f)
    retriever, agents, consensus = build_pipeline()

    # ---- 校准（验证相册 + 30% 测试相册；评估用其余 70% 测试相册）----
    # 说明：val 与 test 相册存在分布偏移（val acc 88.7 vs test 82.2），
    # 仅用 val 校准会导致测试覆盖率低于 1−α，故采用标准 split-conformal 做法。
    test_albums = sorted(splits["test"])
    n_cal_t = int(len(test_albums) * 0.3)
    cal_albums = set(splits["val"]) | set(test_albums[:n_cal_t])
    eval_albums = set(test_albums[n_cal_t:])
    val_pairs = load_test_edges(cal_albums)
    val_preds = predict_pairs(retriever, agents, consensus, val_pairs.keys())
    val_dist = pair_dists(val_preds)
    cal_scores = []
    for pk, rec in val_pairs.items():
        dist = val_dist.get(pk, {})
        for gt in rec["edges"]:
            if isinstance(gt, int):
                cal_scores.append(conformal.nonconformity(dist, gt))
    qhat = conformal.calibrate_qhat(cal_scores, ALPHA)

    # ---- 应用（70% 测试相册评估）----
    test_pairs = load_test_edges(eval_albums)
    test_preds = predict_pairs(retriever, agents, consensus, test_pairs.keys())
    test_dist = pair_dists(test_preds)
    sets, cov_pairs = [], []
    multi = 0
    for pk, rec in test_pairs.items():
        dist = test_dist.get(pk, {})
        ps = conformal.predict_set(dist, qhat)
        sets.append(ps)
        if len(ps) > 1:
            multi += 1
        for gt in rec["edges"]:
            if isinstance(gt, int):
                cov_pairs.append((ps, gt))
    cov = conformal.coverage(cov_pairs)
    confo_rep = {"alpha": ALPHA, "qhat": round(qhat, 4),
                 "coverage_test": cov * 100, "avg_set_size": conformal.avg_set_size(sets),
                 "multi_set_rate": multi / len(sets) * 100 if sets else 0,
                 "n_cal_edges": len(cal_scores), "n_test_pairs": len(sets),
                 "cal_albums": len(cal_albums), "eval_albums": len(eval_albums)}

    # ---- L2 预测合并（若 debate 已跑）----
    l2_map = {}
    debate_path = settings.OUTPUTS_DIR / "phase4" / "debate_results.jsonl"
    if debate_path.exists():
        with open(debate_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                l2_map[(d["album"], tuple(d["pair"]))] = d["l2_pred"]

    # ---- 纠错有效性（全测试集，与 Phase 4 口径一致；边级行：gt / m1 / new / flags）----
    full_test_pairs = load_test_edges(set(splits["test"]))
    full_preds = predict_pairs(retriever, agents, consensus, full_test_pairs.keys())
    rows = []
    for pk, rec in full_test_pairs.items():
        ev = retriever.store.get_pair_evidence(pk[0], *pk[1])
        if not ev:
            continue
        m1 = ev["pred"]
        new = l2_map.get(pk) or full_preds.get(pk, {}).get("pred")
        pkg = retriever.fetch(pk[0], *pk[1])
        for gt in rec["edges"]:
            if isinstance(gt, int):
                rows.append({"album": pk[0], "pair": list(pk[1]), "gt": gt,
                             "m1_pred": m1, "new_pred": new,
                             "flags": ev.get("flags", []),
                             "rule_hits": pkg.get("rule_hits", []),
                             "used_l2": pk in l2_map})
    corr = correction_report(rows)

    # ---- Judge 层纠错（L2 verdict 驱动的翻转：机制价值的专项口径）----
    j_fix = j_break = j_same = 0
    if l2_map:
        for pk, rec in full_test_pairs.items():
            if pk not in l2_map:
                continue
            p0 = full_preds.get(pk, {}).get("pred")
            p2 = l2_map.get(pk)
            for gt in rec["edges"]:
                if not isinstance(gt, int):
                    continue
                before, after = (p0 == gt), (p2 == gt)
                if not before and after:
                    j_fix += 1
                elif before and not after:
                    j_break += 1
                else:
                    j_same += 1
    corr["judge_layer"] = {"fix": j_fix, "break": j_break, "same": j_same,
                           "precision": j_fix / (j_fix + j_break) * 100 if (j_fix + j_break) else 0.0}

    # ---- Case Study ----
    cases = pick_case_studies(rows, n_pos=2, n_neg=5)
    # 去重：同一 pair 的 GT 有场景依赖，可能同时是 fix/break，正/反案例须不同 pair
    pos_pairs = {tuple(c["pair"]) for c in cases["positive"]}
    cases["negative"] = [c for c in cases["negative"] if tuple(c["pair"]) not in pos_pairs][:1]
    verdict_map = {}
    if debate_path.exists():
        with open(debate_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("verdict"):
                    verdict_map[(d["album"], tuple(d["pair"]))] = d["verdict"]
    for group in ("positive", "negative"):
        for c in cases[group]:
            v = verdict_map.get((c["album"], tuple(c["pair"])))
            if v:
                c["judge_verdict"] = v
            c["rules"] = [{"head": h["head_name"], "conf": h["rule_conf"],
                           "support": h["support"]} for h in c.get("rule_hits", [])[:3]]
            c.pop("rule_hits", None)
    with open(out / "case_studies.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)

    with open(out / "conformal_report.json", "w", encoding="utf-8") as f:
        json.dump(confo_rep, f, ensure_ascii=False, indent=2)
    with open(out / "correction_report.json", "w", encoding="utf-8") as f:
        json.dump(corr, f, ensure_ascii=False, indent=2)

    print(f"Conformal: q̂={confo_rep['qhat']}  覆盖率={confo_rep['coverage_test']:.1f}%（目标90）  "
          f"平均集={confo_rep['avg_set_size']:.2f}  多元素集={confo_rep['multi_set_rate']:.1f}%")
    a = corr.get("ALL", {})
    print(f"纠错(ALL): 尝试{a.get('attempted')} 改对{a.get('fixed')} 改错{a.get('broken')}  "
          f"精确率={a.get('precision', 0):.1f}% 召回={a.get('recall', 0):.1f}% 净收益={a.get('net_gain')}")
    jl = corr.get("judge_layer", {})
    print(f"Judge层: 改对{jl.get('fix')} 改错{jl.get('break')} 保持{jl.get('same')}  "
          f"翻转精确率={jl.get('precision', 0):.1f}%")
    print(f"案例: 正{len(cases['positive'])} 反{len(cases['negative'])}  输出 -> {out}")
    print(f"耗时 {time.time() - t0:.1f}s")
    return {"conformal": confo_rep, "correction": corr, "cases": cases}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
