"""Phase 1 实验：单图孤岛问题系统性验证 V1–V5。

V1 分层准确率：按 pair 出现照片数（1/2/3+）分层报告 MLLM 单图准确率
V2 Oracle 上限：多图 pair 若能总选中正确预测的上限
V3 反事实遮蔽：多图 pair 只留 1 张 vs 全部照片的聚合准确率（5 种子）
V4 合成孤岛：多图 pair 抽成"虚拟单图"子集，与自然孤岛子集对照
V5 GT 场景依赖：GT 自身跨图不一致率 + 10 个案例导出

输出：outputs/phase1/ 下 CSV/JSON + summary.json
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA
from pipa_common import (
    conf_weight,
    edge_correct,
    group_pairs,
    load_edges,
    n_photos,
    pair_gt,
    weighted_vote,
)

# Phase 0 发现的数据质量问题：空置信度按 0 分，'Moderate' 视同 'Moderately High'


# ---------------- V1 分层准确率 ----------------
def v1(pairs):
    buckets = {1: [0, 0], 2: [0, 0], 3: [0, 0]}   # bucket -> [correct, total]
    photo_dist = Counter()
    overall = [0, 0]
    n_all_edges = 0                                # 含不可映射边（保守口径分母）
    for es in pairs.values():
        k = n_photos(es)
        photo_dist[k] += 1
        b = 1 if k == 1 else (2 if k == 2 else 3)
        for e in es:
            n_all_edges += 1
            if not e["mappable"]:
                continue
            buckets[b][1] += 1
            overall[1] += 1
            if edge_correct(e):
                buckets[b][0] += 1
                overall[0] += 1
    total_pairs = sum(photo_dist.values())
    acc = {b: (c / t * 100 if t else 0.0) for b, (c, t) in buckets.items()}
    return {
        "single_photo_pair_ratio": photo_dist[1] / total_pairs * 100,
        "total_pairs": total_pairs,
        "photo_dist": dict(sorted(photo_dist.items())),
        "bucket_acc": {str(b): round(a, 2) for b, a in acc.items()},
        "bucket_edges": {str(b): t for b, (c, t) in buckets.items()},
        "overall_acc": overall[0] / overall[1] * 100,
        "overall_acc_conservative": overall[0] / n_all_edges * 100,
        "evaluated_edges": overall[1],
        "all_edges": n_all_edges,
    }


# ---------------- V2 Oracle 上限 ----------------
def v2(pairs):
    oracle_hit = base_c = base_t = n_pairs = 0
    for es in pairs.values():
        if n_photos(es) < 2:
            continue
        mp = [e for e in es if e["mappable"]]
        if not mp:
            continue
        n_pairs += 1
        if any(edge_correct(e) for e in mp):
            oracle_hit += 1
        for e in mp:
            base_t += 1
            base_c += edge_correct(e)
    return {
        "oracle_acc": oracle_hit / n_pairs * 100,
        "single_image_acc": base_c / base_t * 100,
        "multi_photo_pairs": n_pairs,
    }


# ---------------- V3 反事实遮蔽 ----------------
def v3(pairs, seeds=range(42, 47)):
    multi = []
    for es in pairs.values():
        if n_photos(es) < 2:
            continue
        gt = pair_gt(es)
        if gt is None:
            continue
        by_photo = defaultdict(list)
        for e in es:
            by_photo[e["photo"]].append(e)
        multi.append((gt, by_photo))

    def acc_all():
        c = sum(1 for gt, bp in multi if weighted_vote([e for es in bp.values() for e in es]) == gt)
        return c / len(multi) * 100

    rows = []
    a_all = acc_all()
    for seed in seeds:
        rng = random.Random(seed)
        c = 0
        for gt, bp in multi:
            keep = rng.choice(sorted(bp.keys()))
            if weighted_vote(bp[keep]) == gt:
                c += 1
        rows.append({"seed": seed, "keep": 1, "acc": c / len(multi) * 100})
        rows.append({"seed": seed, "keep": "all", "acc": a_all})
    keep1 = [r["acc"] for r in rows if r["keep"] == 1]
    return {
        "rows": rows,
        "keep1_mean": sum(keep1) / len(keep1),
        "keep1_std": (sum((x - sum(keep1) / len(keep1)) ** 2 for x in keep1) / len(keep1)) ** 0.5,
        "all_acc": a_all,
        "n_pairs": len(multi),
    }


# ---------------- V4 合成孤岛 ----------------
def v4(pairs, seed=42):
    rng = random.Random(seed)
    synth, real_island = [], []
    for es in pairs.values():
        by_photo = defaultdict(list)
        for e in es:
            by_photo[e["photo"]].append(e)
        if len(by_photo) >= 2:
            keep = rng.choice(sorted(by_photo.keys()))
            synth.extend(e for e in by_photo[keep] if e["mappable"])
        else:
            real_island.extend(e for e in es if e["mappable"])
    acc = lambda lst: (sum(edge_correct(e) for e in lst) / len(lst) * 100) if lst else 0.0
    return {
        "synthetic_island_edges": len(synth), "synthetic_island_acc": acc(synth),
        "real_island_edges": len(real_island), "real_island_acc": acc(real_island),
    }


# ---------------- V5 GT 场景依赖 ----------------
def v5(pairs, n_cases=10):
    inc = tot = 0
    cases = []
    for (album, p1, p2), es in pairs.items():
        if n_photos(es) < 2:
            continue
        gts = [e["gt"] for e in es if isinstance(e["gt"], int)]
        if not gts:
            continue
        tot += 1
        if len(set(gts)) > 1:
            inc += 1
            if len(cases) < n_cases:
                cases.append({
                    "album": album, "person1": p1, "person2": p2,
                    "photos": [{
                        "photo": e["photo"],
                        "gt": LABEL_TO_STR_PIPA.get(e["gt"], "?"),
                        "pred": e["rel"], "conf": e["conf"],
                    } for e in es],
                })
    return {"gt_inconsistency_ratio": inc / tot * 100, "multi_pairs": tot,
            "inconsistent_pairs": inc, "cases": cases}


def main():
    out = settings.ensure_outputs("phase1")
    edges = load_edges()
    pairs = group_pairs(edges)
    unmappable = sum(1 for e in edges if not e["mappable"])

    r1, r2, r3, r4, r5 = v1(pairs), v2(pairs), v3(pairs), v4(pairs), v5(pairs)

    with open(out / "v1_stratified.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bucket_photos", "n_edges", "acc"])
        for b in ("1", "2", "3"):
            w.writerow([b, r1["bucket_edges"][b], r1["bucket_acc"][b]])
        w.writerow(["overall", r1["evaluated_edges"], round(r1["overall_acc"], 2)])
    with open(out / "v2_oracle.json", "w", encoding="utf-8") as f:
        json.dump(r2, f, ensure_ascii=False, indent=2)
    with open(out / "v3_masking.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "keep", "acc"])
        for r in r3["rows"]:
            w.writerow([r["seed"], r["keep"], round(r["acc"], 2)])
    with open(out / "v4_synthetic_island.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subset", "n_edges", "acc"])
        w.writerow(["synthetic_island", r4["synthetic_island_edges"], round(r4["synthetic_island_acc"], 2)])
        w.writerow(["real_island", r4["real_island_edges"], round(r4["real_island_acc"], 2)])
    with open(out / "v5_gt_cases.json", "w", encoding="utf-8") as f:
        json.dump(r5, f, ensure_ascii=False, indent=2)

    summary = {
        "unmappable_edges": unmappable,
        "v1": {k: v for k, v in r1.items()},
        "v2": r2,
        "v3": {"keep1_mean": r3["keep1_mean"], "keep1_std": r3["keep1_std"],
               "all_acc": r3["all_acc"], "n_pairs": r3["n_pairs"]},
        "v4": r4,
        "v5": {k: v for k, v in r5.items() if k != "cases"},
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"V1 单照片pair占比={r1['single_photo_pair_ratio']:.1f}%  "
          f"分层acc 1/2/3+={r1['bucket_acc']}  总体={r1['overall_acc']:.2f}%  (不可映射边 {unmappable})")
    print(f"V2 Oracle={r2['oracle_acc']:.2f}%  单图={r2['single_image_acc']:.2f}%")
    print(f"V3 留1张={r3['keep1_mean']:.2f}±{r3['keep1_std']:.2f}%  全部={r3['all_acc']:.2f}%")
    print(f"V4 合成孤岛={r4['synthetic_island_acc']:.2f}%({r4['synthetic_island_edges']})  "
          f"真实孤岛={r4['real_island_acc']:.2f}%({r4['real_island_edges']})")
    print(f"V5 GT跨图不一致={r5['gt_inconsistency_ratio']:.1f}%  案例={len(r5['cases'])}")
    print(f"输出 -> {out}")
    return summary


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
