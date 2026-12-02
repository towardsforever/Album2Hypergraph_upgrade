"""Phase 5：纠错有效性评估（T5 素材）。

定义（对每条边，以 pair 为单位）：
  纠正尝试：L0/L2 预测 ≠ M1 预测
  纠正精确率：改对（M1 错→对 或 M1 对→仍对中改错为对的）……
  标准口径：
    精确率 = 纠正尝试中 (M1错→新对) / 全部纠正尝试…(含改错情况)
    净收益  = (M1错→对) − (M1对→错)
    召回率 = (M1错→对) / M1 全部错误边
按幻觉标记（H1/H2/conflict/island）分组报告；导出 Case Study 候选。
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def correction_report(rows):
    """rows: [{gt, m1_pred, new_pred, flags}] → 总体 + 分组纠错指标。"""
    def stats(subset):
        attempted = [r for r in subset if r["new_pred"] != r["m1_pred"]]
        m1_wrong = [r for r in subset if r["m1_pred"] != r["gt"]]
        fixed = [r for r in attempted if r["m1_pred"] != r["gt"] and r["new_pred"] == r["gt"]]
        broken = [r for r in attempted if r["m1_pred"] == r["gt"] and r["new_pred"] != r["gt"]]
        kept_right = [r for r in attempted if r["new_pred"] == r["gt"]]
        return {
            "n_edges": len(subset),
            "m1_wrong": len(m1_wrong),
            "attempted": len(attempted),
            "fixed": len(fixed),
            "broken": len(broken),
            "precision": len(kept_right) / len(attempted) * 100 if attempted else 0.0,
            "recall": len(fixed) / len(m1_wrong) * 100 if m1_wrong else 0.0,
            "net_gain": len(fixed) - len(broken),
        }
    groups = {"ALL": rows}
    for flag in ("H1", "H2", "conflict", "island"):
        groups[flag] = [r for r in rows if flag in (r.get("flags") or [])]
    return {k: stats(v) for k, v in groups.items() if v}


def pick_case_studies(rows, n_pos=2, n_neg=1):
    """选案例：fixed（改对）+ broken（改错）各若干，优先证据丰富的。"""
    fixed = [r for r in rows if r["new_pred"] != r["m1_pred"]
             and r["m1_pred"] != r["gt"] and r["new_pred"] == r["gt"]]
    broken = [r for r in rows if r["new_pred"] != r["m1_pred"]
              and r["m1_pred"] == r["gt"] and r["new_pred"] != r["gt"]]
    fixed.sort(key=lambda r: -(len(r.get("rule_hits") or [])))
    broken.sort(key=lambda r: -(len(r.get("rule_hits") or [])))
    return {"positive": fixed[:n_pos], "negative": broken[:n_neg]}
