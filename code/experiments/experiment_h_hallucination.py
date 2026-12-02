"""Phase 2 实验：大模型幻觉三分型统计 + M1 跨图自洽过滤。

H1 提取失败型：不可映射 relation 计数（parse_failed 等）
H2 场景误导型：分关系类型跨图不一致率（复现并修正 fig2b 口径）
H3 关系混淆型：不一致 pair 的关系对组合频数
M1 跨图自洽过滤：top-3 并集 × 置信度 × 名次软打分，对比普通 top-1 投票

输出：outputs/phase2/h_stats.json / h2_per_relation_inconsistency.csv /
      h3_confusion_pairs.csv / m1_filter_results.json
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from config.label_maps import STR_TO_LABEL_PIPA, LABEL_TO_STR_PIPA
from experiments.experiment_v_island import (
    load_edges, group_pairs, conf_weight, pair_gt, weighted_vote, n_photos,
)

RANK_W = (0.6, 0.3, 0.1)   # top-1/2/3 软分布权重


def load_edges_full():
    """比 experiment_v_island.load_edges 多保留 top-3 全量候选。"""
    edges = []
    with open(settings.PIPA_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pl = d.get("pseudo_labels") or []
            edges.append({
                "album": d["album_id"], "photo": str(d["photo_id"]),
                "p1": str(d["person1_id"]), "p2": str(d["person2_id"]),
                "cands": [(x.get("relation"), x.get("confidence", "")) for x in pl[:3]],
                "gt": d.get("ground_truth"),
            })
    return edges


def h1_unmappable(edges):
    cnt = Counter()
    for e in edges:
        top1 = e["cands"][0][0] if e["cands"] else None
        if top1 not in STR_TO_LABEL_PIPA:
            cnt[top1] += 1
    return dict(cnt.most_common())


def h2_inconsistency(pairs):
    """分关系类型跨图不一致率（口径：参与该关系的 pair 数 / 其中不一致 pair 数）。"""
    total, inc = Counter(), Counter()
    for es in pairs.values():
        if n_photos(es) < 2:
            continue
        rels = set()
        for e in es:
            top1 = e["cands"][0][0] if e["cands"] else None
            if top1 in STR_TO_LABEL_PIPA:
                rels.add(top1)
        if not rels:
            continue
        for r in rels:
            total[r] += 1
        if len(rels) > 1:
            for r in rels:
                inc[r] += 1
    rows = [{"relation": r, "total": total[r], "inconsistent": inc[r],
             "rate": round(inc[r] / total[r] * 100, 1)}
            for r in sorted(total, key=lambda r: -total[r])]
    return rows


def h3_confusion(pairs, top_k=15):
    combos = Counter()
    for es in pairs.values():
        if n_photos(es) < 2:
            continue
        rels = set()
        for e in es:
            top1 = e["cands"][0][0] if e["cands"] else None
            if top1 in STR_TO_LABEL_PIPA:
                rels.add(top1)
        if len(rels) > 1:
            for combo in combinations(sorted(rels), 2):
                combos[combo] += 1
    return [{"pair": list(k), "count": v} for k, v in combos.most_common(top_k)]


def m1_soft_vote(edges_by_pair):
    """M1：top-3 并集软打分。返回 (pred_label_int | None)。"""
    score = Counter()
    for e in edges_by_pair:
        for rank, (rel, conf) in enumerate(e["cands"]):
            if rel in STR_TO_LABEL_PIPA:
                score[STR_TO_LABEL_PIPA[rel]] += conf_weight(conf) * RANK_W[rank]
    if not score:
        return None
    return max(score.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def m1_evaluation(pairs):
    m1_c = m1_t = vote_c = vote_t = 0
    m1_multi_c = m1_multi_t = 0
    for es in pairs.values():
        gt = pair_gt([{**e, "mappable": True} for e in es]) if es else None
        if gt is None:
            continue
        # M1 软投票
        pred_m1 = m1_soft_vote(es)
        # 对照：top-1 加权投票（与 Phase 1 相同机制）
        es_conv = [{"album": e["album"], "photo": e["photo"], "p1": e["p1"], "p2": e["p2"],
                    "rel": e["cands"][0][0] if e["cands"] else None,
                    "conf": e["cands"][0][1] if e["cands"] else "",
                    "gt": e["gt"],
                    "mappable": (e["cands"] and e["cands"][0][0] in STR_TO_LABEL_PIPA)} for e in es]
        pred_vote = weighted_vote(es_conv)
        if pred_m1 is not None:
            m1_t += 1
            m1_c += pred_m1 == gt
        if pred_vote is not None:
            vote_t += 1
            vote_c += pred_vote == gt
        if n_photos(es) >= 2 and pred_m1 is not None:
            m1_multi_t += 1
            m1_multi_c += pred_m1 == gt
    return {
        "m1_acc_all": m1_c / m1_t * 100 if m1_t else 0.0,
        "vote_acc_all": vote_c / vote_t * 100 if vote_t else 0.0,
        "m1_acc_multi": m1_multi_c / m1_multi_t * 100 if m1_multi_t else 0.0,
        "n_pairs_all": m1_t, "n_pairs_multi": m1_multi_t,
    }


def main():
    out = settings.ensure_outputs("phase2")
    edges = load_edges_full()
    pairs = group_pairs(edges)

    h1 = h1_unmappable(edges)
    h2 = h2_inconsistency(pairs)
    h3 = h3_confusion(pairs)
    m1 = m1_evaluation(pairs)

    with open(out / "h2_per_relation_inconsistency.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relation", "total", "inconsistent", "rate"])
        for r in h2:
            w.writerow([r["relation"], r["total"], r["inconsistent"], r["rate"]])
    with open(out / "h3_confusion_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relation_a", "relation_b", "count"])
        for c in h3:
            w.writerow([c["pair"][0], c["pair"][1], c["count"]])
    with open(out / "h_stats.json", "w", encoding="utf-8") as f:
        json.dump({"h1_unmappable": h1, "h2_rows": h2, "h3_top": h3}, f, ensure_ascii=False, indent=2)
    with open(out / "m1_filter_results.json", "w", encoding="utf-8") as f:
        json.dump(m1, f, ensure_ascii=False, indent=2)

    print(f"H1 不可映射: {h1}")
    print(f"H2 不一致率 top3: {[(r['relation'], r['rate']) for r in h2[:3]]}")
    print(f"H3 混淆对 top5: {[(tuple(c['pair']), c['count']) for c in h3[:5]]}")
    print(f"M1 软投票: 全pair={m1['m1_acc_all']:.2f}%  多图pair={m1['m1_acc_multi']:.2f}%  "
          f"(对照 top-1 投票 {m1['vote_acc_all']:.2f}%)")
    print(f"输出 -> {out}")
    return {"h1": h1, "h2": h2, "h3": h3, "m1": m1}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
