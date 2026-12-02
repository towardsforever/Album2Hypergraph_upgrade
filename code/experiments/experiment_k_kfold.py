"""K 折相册级交叉验证：L0 vs M1 提升量的稳健估计（防泄漏协议）。

协议（与审稿人可能质询的点一一对应）：
  - 5 折（seed=42 洗牌 387 相册），每折 1/5 评估、4/5 训练
  - 规则库每折在训练相册上重新挖掘（唯一跨相册统计，泄漏源已隔离）
  - Agent 权重用先验默认（不折内调权，避免调参泄漏；调权版结果由指定测试集代表）
  - 评分器不参与 L0 决策路径（仅影响质量指标），无需折内重训
  - 边级保守口径：与 Phase 4 完全一致
输出：outputs/phase6/kfold_results.json（逐折 + 汇总 + t检验/Wilcoxon）
"""
import json
import random
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from config.label_maps import STR_TO_LABEL_PIPA, LABEL_TO_STR_PIPA
from graph.evidence_filter import load_photo_graphs, aggregate_pair, pair_gt
from models.rule_miner import (mine_triangles, build_rule_tables,
                               select_rules, select_negative)
from agents.v4.hypergraph_agent import HypergraphAgent
from agents.v4.consensus import Consensus, DEFAULT_WEIGHTS

K = int(sys.argv[1]) if len(sys.argv) > 1 else 5   # python experiment_k_kfold.py [K]
SEED = 42


def build_album_rels(graphs, album_ids):
    rels = {}
    for aid in album_ids:
        pair_recs = defaultdict(list)
        for pid, pdata in graphs[aid].items():
            for pk, rec in pdata["pairs"].items():
                pair_recs[pk].append(rec)
        rel = {}
        for pk, recs in pair_recs.items():
            agg = aggregate_pair(recs)
            if agg:
                rel[pk] = agg["pred"]
        rels[aid] = rel
    return rels


def mine_rules_pack(graphs, train_ids):
    album_rels = build_album_rels(graphs, train_ids)
    pattern, _ = mine_triangles(album_rels)
    tbl, body_total = build_rule_tables(pattern)
    sel = select_rules(tbl, body_total)
    neg = select_negative(tbl, body_total)
    rule_index = {}
    for r in sel:
        key = tuple(sorted((STR_TO_LABEL_PIPA[r["body"][0]], STR_TO_LABEL_PIPA[r["body"][1]])))
        rule_index[key] = r
    neg_patterns = [([STR_TO_LABEL_PIPA[x] for x in n["pattern"]], n["support"]) for n in neg]
    return rule_index, neg_patterns


class InMemoryRetriever:
    """与 agents/v4/retrieval.py 同构的内存版（K 折专用）。"""

    def __init__(self, graphs, album_ids, rule_index, neg_patterns):
        self.rule_index = rule_index
        self.neg_patterns = neg_patterns
        self.evidence = {}
        self.triangles = {}
        for aid in album_ids:
            pair_recs = defaultdict(list)
            for pid, pdata in graphs[aid].items():
                for pk, rec in pdata["pairs"].items():
                    pair_recs[pk].append(dict(rec, photo=pid))
            pair_pred = {}
            for pk, recs in pair_recs.items():
                agg = aggregate_pair(recs)
                if agg is None:
                    continue
                ev = {"album": aid, "pair": list(pk), "gt": pair_gt(recs),
                      "photos": [r["photo"] for r in recs], **agg}
                self.evidence[(aid, pk)] = ev
                pair_pred[pk] = (agg["pred"], agg["cross_conf"])
            adj = defaultdict(set)
            for pk in pair_pred:
                adj[pk[0]].add(pk[1])
                adj[pk[1]].add(pk[0])
            tris = []
            for a, b, c in combinations(sorted(adj), 3):
                if b in adj[a] and c in adj[a] and c in adj[b]:
                    r = lambda x, y: pair_pred[tuple(sorted((x, y)))]
                    tris.append({"persons": [a, b, c],
                                 "relations": {"ab": r(a, b)[0], "bc": r(b, c)[0], "ac": r(a, c)[0]},
                                 "confs": {"ab": r(a, b)[1], "bc": r(b, c)[1], "ac": r(a, c)[1]}})
            self.triangles[aid] = tris

    def fetch(self, album, p1, p2):
        pair_key = tuple(sorted((p1, p2)))
        evidence = self.evidence.get((album, pair_key))
        triangles, rule_hits, neg_hits = [], [], []
        for t in self.triangles.get(album, []):
            persons = t["persons"]
            if p1 not in persons or p2 not in persons:
                continue
            triangles.append(t)
            third = [x for x in persons if x not in (p1, p2)][0]
            r, confs = t["relations"], t["confs"]
            edges = {tuple(sorted((persons[i], persons[j]))): v
                     for (i, j), v in zip(((0, 1), (1, 2), (0, 2)), (r["ab"], r["bc"], r["ac"]))}
            cedges = {tuple(sorted((persons[i], persons[j]))): v
                      for (i, j), v in zip(((0, 1), (1, 2), (0, 2)),
                                           (confs["ab"], confs["bc"], confs["ac"]))}
            e1 = edges.get(tuple(sorted((third, p1))))
            e2 = edges.get(tuple(sorted((third, p2))))
            if e1 is None or e2 is None:
                continue
            rule = self.rule_index.get(tuple(sorted((e1, e2))))
            if rule:
                w = rule["confidence"] * cedges.get(tuple(sorted((third, p1))), 0.5) \
                    * cedges.get(tuple(sorted((third, p2))), 0.5)
                rule_hits.append({"head": STR_TO_LABEL_PIPA[rule["head"]],
                                  "head_name": rule["head"], "weight": round(w, 4),
                                  "rule_conf": rule["confidence"], "support": rule["support"],
                                  "third": third})
            trio = [r["ab"], r["bc"], r["ac"]]
            for pat, sup in self.neg_patterns:
                for rot in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                    if [trio[rot[0]], trio[rot[1]], trio[rot[2]]] == pat:
                        neg_hits.append({"pattern": [LABEL_TO_STR_PIPA[x] for x in pat],
                                         "support": sup, "third": third})
        return {"album": album, "pair": pair_key, "evidence": evidence,
                "triangles": triangles, "rule_hits": rule_hits, "neg_hits": neg_hits}


def eval_fold(graphs, train_ids, eval_ids, agents, consensus, weights):
    rule_index, neg_patterns = mine_rules_pack(graphs, train_ids)
    retriever = InMemoryRetriever(graphs, eval_ids, rule_index, neg_patterns)
    n = c_l0 = c_m1 = c_mllm = c_nologic = 0
    for aid in eval_ids:
        for pid, pdata in graphs[aid].items():
            for pk, rec in pdata["pairs"].items():
                gt = rec["gt"]
                if not isinstance(gt, int):
                    continue
                n += 1
                c_mllm += (STR_TO_LABEL_PIPA.get(rec["rel"]) == gt) if rec.get("mappable") else 0
                pkg = retriever.fetch(aid, pk[0], pk[1])
                ev = pkg["evidence"]
                c_m1 += int(ev is not None and ev["pred"] == gt)
                if ev is None:
                    continue
                outs = [a.evaluate(pkg) for a in agents]
                fused = consensus.fuse(outs, weights=weights)
                c_l0 += (fused["pred"] == gt)
                fused_nl = consensus.fuse(outs, weights={**weights, "logic": 0.0})
                c_nologic += (fused_nl["pred"] == gt)
    return {"n_edges": n, "mllm": c_mllm / n * 100, "m1": c_m1 / n * 100,
            "l0": c_l0 / n * 100, "no_logic": c_nologic / n * 100}


def main():
    t0 = time.time()
    out = settings.ensure_outputs("phase6")
    graphs = load_photo_graphs()
    albums = sorted(graphs.keys())
    rng = random.Random(SEED)
    rng.shuffle(albums)
    folds = [albums[i::K] for i in range(K)]

    agents = [HypergraphAgent()]
    consensus = Consensus(DEFAULT_WEIGHTS)

    fold_rows = []
    for k in range(K):
        eval_ids = set(folds[k])
        train_ids = set().union(*(folds[j] for j in range(K) if j != k)) - eval_ids
        row = eval_fold(graphs, train_ids, eval_ids, agents, consensus, DEFAULT_WEIGHTS)
        row["fold"] = k
        row["n_eval_albums"] = len(eval_ids)
        fold_rows.append(row)
        print(f"fold {k}: albums={len(eval_ids)} edges={row['n_edges']}  "
          f"mllm={row['mllm']:.2f}  m1={row['m1']:.2f}  l0={row['l0']:.2f}  no_logic={row['no_logic']:.2f}")

    # 汇总：总体（边加权）+ 折间统计
    tot = sum(r["n_edges"] for r in fold_rows)
    pooled = {m: sum(r[m] * r["n_edges"] for r in fold_rows) / tot
              for m in ("mllm", "m1", "l0", "no_logic")}
    l0_d = [r["l0"] - r["m1"] for r in fold_rows]
    nl_d = [r["no_logic"] - r["m1"] for r in fold_rows]
    mean_d = sum(l0_d) / K
    std_d = (sum((x - mean_d) ** 2 for x in l0_d) / (K - 1)) ** 0.5
    from scipy import stats as sstats
    t_l0 = sstats.ttest_rel([r["l0"] for r in fold_rows], [r["m1"] for r in fold_rows])
    w_l0 = sstats.wilcoxon(l0_d) if any(x != 0 for x in l0_d) else None
    summary = {
        "k": K, "seed": SEED, "weights": DEFAULT_WEIGHTS,
        "pooled": pooled,
        "fold_deltas_l0_vs_m1": [round(x, 3) for x in l0_d],
        "delta_mean": round(mean_d, 3), "delta_std": round(std_d, 3),
        "ttest_rel": {"t": float(t_l0.statistic), "p": float(t_l0.pvalue)},
        "wilcoxon_p": (float(w_l0.pvalue) if w_l0 else None),
        "logic_delta_mean": round(mean_d - sum(nl_d) / K, 3),
        "runtime_sec": round(time.time() - t0, 1),
    }
    result = {"folds": fold_rows, "summary": summary}
    with open(out / "kfold_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n=== K={K} 汇总（边级保守口径）===")
    print(f"pooled: mllm={pooled['mllm']:.2f}%  m1={pooled['m1']:.2f}%  "
          f"l0={pooled['l0']:.2f}%  no_logic={pooled['no_logic']:.2f}%")
    print(f"L0−M1 折间: mean={summary['delta_mean']:+.3f}pt  std={summary['delta_std']:.3f}  "
          f"deltas={summary['fold_deltas_l0_vs_m1']}")
    print(f"配对 t 检验: t={summary['ttest_rel']['t']:.2f}  p={summary['ttest_rel']['p']:.4g}  "
          f"Wilcoxon p={summary['wilcoxon_p']}")
    print(f"输出 -> {out}")
    return result


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
