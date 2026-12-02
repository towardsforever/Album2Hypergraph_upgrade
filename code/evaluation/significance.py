"""Phase 6：统计显著性检验（McNemar 精确检验 + Bootstrap 置信区间）。

对比对（配对边级正确性向量）：
  PIPA: L0 vs M1 / L0 vs L0+L2（97 测试相册）
  PISC: 完整 vs 基线（302 测试照片）
输出：outputs/phase6/significance.json
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings

N_BOOT = 1000
SEED = 42


def mcnemar_p(b, c):
    """精确二项检验：b = A对B错 数，c = A错B对 数。"""
    from scipy.stats import binomtest
    n = b + c
    if n == 0:
        return 1.0
    return binomtest(min(b, c), n, 0.5).pvalue


def bootstrap_diff(correct_a, correct_b, n_boot=N_BOOT, seed=SEED):
    """配对 Bootstrap：accuracy(A) − accuracy(B) 的均值/标准差/95%CI。"""
    rng = random.Random(seed)
    n = len(correct_a)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        da = sum(correct_a[i] for i in idx) / n
        db = sum(correct_b[i] for i in idx) / n
        diffs.append(da - db)
    diffs.sort()
    mean = sum(diffs) / len(diffs)
    var = sum((d - mean) ** 2 for d in diffs) / len(diffs)
    return {"mean_diff": mean * 100, "std": var ** 0.5 * 100,
            "ci95": [diffs[int(0.025 * n_boot)] * 100, diffs[int(0.975 * n_boot)] * 100]}


def compare(name, correct_a, correct_b):
    both = list(zip(correct_a, correct_b))
    b = sum(1 for a, bb in both if a and not bb)
    c = sum(1 for a, bb in both if not a and bb)
    acc_a = sum(correct_a) / len(correct_a) * 100
    acc_b = sum(correct_b) / len(correct_b) * 100
    return {"pair": name, "acc_a": acc_a, "acc_b": acc_b,
            "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": mcnemar_p(b, c),
            "bootstrap": bootstrap_diff(correct_a, correct_b)}


def main():
    out = settings.ensure_outputs("phase6")
    results = []

    # ---- PIPA: L0 vs M1，L0 vs L0+L2 ----
    from experiments.experiment_e_main import load_test_edges
    with open(settings.CONFIG_DIR / "splits.json", encoding="utf-8") as f:
        splits = json.load(f)
    test_pairs = load_test_edges(set(splits["test"]))

    l0_pred, m1_pred = {}, {}
    with open(settings.OUTPUTS_DIR / "phase4" / "predictions_test.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            l0_pred[(d["album"], tuple(d["pair"]))] = d["pred"]
    from graph.memory_store import MemoryStore
    store = MemoryStore(settings.OUTPUTS_DIR / "phase3" / "memory")
    l2_pred = {}
    debate = settings.OUTPUTS_DIR / "phase4" / "debate_results.jsonl"
    if debate.exists():
        with open(debate, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                l2_pred[(d["album"], tuple(d["pair"]))] = d["l2_pred"]

    vec = {"l0": [], "m1": [], "l2": []}
    for pk, rec in test_pairs.items():
        ev = store.get_pair_evidence(pk[0], *pk[1])
        p_m1 = ev["pred"] if ev else None
        p_l0 = l0_pred.get(pk)
        p_l2 = l2_pred.get(pk, p_l0)
        for gt in rec["edges"]:
            if isinstance(gt, int):
                vec["l0"].append(int(p_l0 == gt))
                vec["m1"].append(int(p_m1 == gt))
                vec["l2"].append(int(p_l2 == gt))
    results.append(compare("PIPA L0 vs M1", vec["l0"], vec["m1"]))
    results.append(compare("PIPA L0 vs L0+L2", vec["l2"], vec["l0"]))

    # ---- PIPA 不确定子集：L2 vs L0（L2 的主张锚点）----
    if l2_pred:
        sub_a, sub_b = [], []
        unc = set(l2_pred.keys())
        i = 0
        for pk, rec in test_pairs.items():
            for gt in rec["edges"]:
                if isinstance(gt, int):
                    if pk in unc:
                        sub_a.append(vec["l2"][i])
                        sub_b.append(vec["l0"][i])
                    i += 1
        results.append(compare("PIPA 不确定子集 L2 vs L0", sub_a, sub_b))

    # ---- PISC: 完整 vs 基线 ----
    pisc_path = out / "pisc_predictions.jsonl"
    if pisc_path.exists():
        pa, pb = [], []
        with open(pisc_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                pa.append(int(d["pred"] == d["gt"]))
                pb.append(int(d["base"] == d["gt"]))
        results.append(compare("PISC full vs baseline", pa, pb))

    with open(out / "significance.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    for r in results:
        print(f"{r['pair']}: {r['acc_a']:.2f}% vs {r['acc_b']:.2f}%  "
              f"McNemar p={r['mcnemar_p']:.4g}  "
              f"Δ={r['bootstrap']['mean_diff']:+.2f}±{r['bootstrap']['std']:.2f}%  "
              f"CI95={['%.2f' % x for x in r['bootstrap']['ci95']]}")
    return results


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
