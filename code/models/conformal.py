"""Phase 5：Conformal 保形预测校准。

对 L0 融合分数（非概率）做分布无关校准：
  非一致性分数 A(e) = 1 − s_true（真实标签的归一化融合分）
  校准集 1−α 分位数 q̂ → 预测集 C(u,v) = { r : s_r ≥ 1 − q̂ }
  边际覆盖率 ≥ 1−α 有分布无关保证（Vovk et al. 2005）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def normalize(scores):
    total = sum(scores.values())
    return {int(k): v / total for k, v in scores.items()} if total else {}


def nonconformity(dist, gt):
    return 1.0 - dist.get(gt, 0.0)


def calibrate_qhat(samples, alpha=0.1):
    """samples: [A(e)] 校准集非一致性分数。返回分位数阈值 q̂。"""
    s = sorted(samples)
    if not s:
        return 1.0
    n = len(s)
    k = min(n - 1, max(0, int((1 - alpha) * (n + 1)) - 1))
    return s[k]


def predict_set(dist, qhat):
    """C(u,v) = { r : s_r >= 1 − q̂ }。"""
    threshold = 1.0 - qhat
    return {r for r, s in dist.items() if s >= threshold}


def coverage(samples_sets):
    """samples_sets: [(pred_set, gt)] → 边际覆盖率。"""
    if not samples_sets:
        return 0.0
    return sum(1 for ps, gt in samples_sets if gt in ps) / len(samples_sets)


def avg_set_size(sets):
    return sum(len(s) for s in sets) / len(sets) if sets else 0.0
