"""Phase 2：社交逻辑规则挖掘（AMIE 风格）。

- 三角传递规则：(r_ab, r_bc) → r_ac，带 support / confidence / lift
- 势约束：lovers/spouses 度数上限、sport team 等团队关系最小团规模
- 负约束：统计异常组合（support≥10 但 top-1 置信度 <0.5 且 lift<1），仅用于标记

防泄漏：推理用规则库（config/logic_rules.yaml）只在 60% 训练相册上挖掘；
论文用 16×16 统计矩阵用全量数据（描述性统计，不参与推理）。
切分固定于 config/splits.json（seed=42，后续所有阶段复用）。

输出：
  config/logic_rules.yaml        推理用规则库（训练相册挖掘）
  config/splits.json             相册 60/15/25 切分
  outputs/phase2/m2_triangle_matrix_16x16.csv   M2 矩阵（全量数据）
  outputs/phase2/full_triangle_stats.json       全量三角统计
  outputs/phase2/mining_manifest.json           挖掘清单（防泄漏证明）
"""
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA
from pipa_common import load_edges, group_pairs, weighted_vote

MIN_SUPPORT = 20          # 规则库最低支持度
MIN_CONFIDENCE = 0.5      # 规则库最低置信度
NEG_MIN_SUPPORT = 10      # 负约束最低支持度
SPLIT_SEED = 42
SPLIT_RATIOS = (0.60, 0.15, 0.25)


def make_splits(album_ids):
    ids = sorted(album_ids)
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * SPLIT_RATIOS[0])
    n_val = int(n * SPLIT_RATIOS[1])
    return {"seed": SPLIT_SEED, "ratios": SPLIT_RATIOS,
            "train": sorted(ids[:n_train]), "val": sorted(ids[n_train:n_train + n_val]),
            "test": sorted(ids[n_train + n_val:])}


def album_pair_relations(edges):
    """album -> {pair: voted_relation_label(int)}，仅用可映射边。"""
    by_album = defaultdict(list)
    for e in edges:
        by_album[e["album"]].append(e)
    result = {}
    for aid, es in by_album.items():
        pairs = group_pairs([dict(e, album=aid) for e in es])
        rel = {}
        for (a, p1, p2), pes in pairs.items():
            v = weighted_vote(pes)
            if v is not None:
                rel[(p1, p2)] = v
        result[aid] = rel
    return result


def mine_triangles(album_rels, allowed_labels=None):
    """Count triangle patterns, optionally restricting relation labels.

    The historical behavior is preserved when ``allowed_labels`` is None.
    """
    pattern = Counter()
    n_tri = 0
    for aid, rel in album_rels.items():
        adj = defaultdict(set)
        for (p1, p2) in rel:
            adj[p1].add(p2)
            adj[p2].add(p1)
        persons = sorted(adj.keys())
        for a, b, c in combinations(persons, 3):
            if b in adj[a] and c in adj[a] and c in adj[b]:
                r_ab, r_bc, r_ac = rel[tuple(sorted((a, b)))], rel[tuple(sorted((b, c)))], rel[tuple(sorted((a, c)))]
                if allowed_labels is not None and not {r_ab, r_bc, r_ac}.issubset(set(allowed_labels)):
                    continue
                n_tri += 1
                for (r1, r2, r3) in ((r_ab, r_bc, r_ac), (r_bc, r_ac, r_ab), (r_ac, r_ab, r_bc)):
                    pattern[(r1, r2, r3)] += 1
    return pattern, n_tri


def build_rule_tables(pattern):
    """由模式计数生成规则表：body(r1,r2) -> [(head, support, conf, lift)]。"""
    body_total = Counter()
    head_total = Counter()
    for (r1, r2, r3), n in pattern.items():
        body_total[(r1, r2)] += n
        head_total[r3] += n
    grand = sum(head_total.values()) or 1
    rules = defaultdict(list)
    for (r1, r2, r3), n in pattern.items():
        conf = n / body_total[(r1, r2)]
        lift = conf / (head_total[r3] / grand)
        rules[(r1, r2)].append({"head": LABEL_TO_STR_PIPA[r3], "head_id": r3,
                                "support": n, "confidence": round(conf, 4), "lift": round(lift, 3)})
    for k in rules:
        rules[k].sort(key=lambda x: -x["support"])
    return rules, body_total


def cardinality_stats(album_rels):
    """势约束统计：lovers/spouses 度数、团队关系连通块规模。"""
    spouse_deg, team_comp_sizes = Counter(), []
    spouse_label = 7   # lovers/spouses
    team_labels = {12, 13, 14}  # band/dance/sport team members
    for aid, rel in album_rels.items():
        deg = Counter()
        team_adj = defaultdict(set)
        for (p1, p2), r in rel.items():
            if r == spouse_label:
                deg[p1] += 1
                deg[p2] += 1
            if r in team_labels:
                team_adj[p1].add(p2)
                team_adj[p2].add(p1)
        for p, d in deg.items():
            spouse_deg[d] += 1
        seen = set()
        for p in team_adj:
            if p in seen:
                continue
            stack, comp = [p], 0
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                comp += 1
                stack.extend(team_adj[x])
            team_comp_sizes.append(comp)
    persons_with_spouse = sum(spouse_deg.values())
    spouse_violation = sum(n for d, n in spouse_deg.items() if d >= 2)
    team_ge3 = sum(1 for s in team_comp_sizes if s >= 3)
    return {
        "spouse_degree_dist": dict(sorted(spouse_deg.items())),
        "spouse_degree_violation_rate": spouse_violation / persons_with_spouse if persons_with_spouse else 0.0,
        "team_components": len(team_comp_sizes),
        "team_component_ge3_rate": team_ge3 / len(team_comp_sizes) if team_comp_sizes else 0.0,
    }


def select_rules(rules, body_total):
    """筛选推理用规则：support≥MIN_SUPPORT 且 top-1 conf≥MIN_CONFIDENCE。"""
    selected = []
    for (r1, r2), cands in rules.items():
        top = cands[0]
        if top["support"] >= MIN_SUPPORT and top["confidence"] >= MIN_CONFIDENCE:
            selected.append({
                "body": [LABEL_TO_STR_PIPA[r1], LABEL_TO_STR_PIPA[r2]],
                "head": top["head"], "support": top["support"],
                "confidence": top["confidence"], "lift": top["lift"],
            })
    return sorted(selected, key=lambda x: -x["support"])


def select_negative(rules, body_total):
    """负约束：support≥NEG_MIN_SUPPORT 且 top-1 conf<0.5 且 lift<1 的异常组合。"""
    neg = []
    for (r1, r2), cands in rules.items():
        total = body_total[(r1, r2)]
        for c in cands:
            if c["support"] >= NEG_MIN_SUPPORT and c["confidence"] < 0.5 and c["lift"] < 1.0:
                neg.append({"pattern": [LABEL_TO_STR_PIPA[r1], LABEL_TO_STR_PIPA[r2], c["head"]],
                            "support": c["support"], "body_total": total,
                            "confidence": c["confidence"], "lift": c["lift"],
                            "usage": "flag_only"})
    return sorted(neg, key=lambda x: -x["support"])


def write_matrix(rules, path):
    labels = [LABEL_TO_STR_PIPA[i] for i in range(16)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("r_ab\\r_bc," + ",".join(labels) + "\n")
        for r1, l1 in enumerate(labels):
            row = []
            for r2 in range(16):
                cands = rules.get((r1, r2))
                if cands:
                    t = cands[0]
                    row.append(f"{t['head']}|{t['confidence']:.2f}|{t['support']}")
                else:
                    row.append("")
            f.write(l1 + "," + ",".join(row) + "\n")


def main():
    out = settings.ensure_outputs("phase2")
    edges = load_edges()
    album_rels = album_pair_relations(edges)

    # 切分（固定并落盘，后续阶段复用）
    splits = make_splits(album_rels.keys())
    with open(settings.CONFIG_DIR / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)
    train_set = set(splits["train"])

    # 全量统计（论文描述性矩阵 M2）
    full_pattern, full_tri = mine_triangles(album_rels)
    full_rules, full_body = build_rule_tables(full_pattern)
    write_matrix(full_rules, out / "m2_triangle_matrix_16x16.csv")
    with open(out / "full_triangle_stats.json", "w", encoding="utf-8") as f:
        json.dump({
            "n_triangles": full_tri,
            "top_patterns": [{"pattern": [LABEL_TO_STR_PIPA[r] for r in k], "support": n}
                             for k, n in full_pattern.most_common(30)],
            "cardinality_full": cardinality_stats(album_rels),
        }, f, ensure_ascii=False, indent=2)

    # 训练相册挖掘（推理用规则库，防泄漏）
    train_rels = {aid: rel for aid, rel in album_rels.items() if aid in train_set}
    train_pattern, train_tri = mine_triangles(train_rels)
    train_rules, train_body = build_rule_tables(train_pattern)
    selected = select_rules(train_rules, train_body)
    negative = select_negative(train_rules, train_body)
    card = cardinality_stats(train_rels)

    doc = {
        "meta": {
            "source": "train albums only (config/splits.json)",
            "n_train_albums": len(train_rels), "n_triangles_train": train_tri,
            "min_support": MIN_SUPPORT, "min_confidence": MIN_CONFIDENCE,
        },
        "transitivity_rules": selected,
        "cardinality_rules": [
            {"relation": "lovers/spouses", "constraint": "max_degree=1",
             "violation_rate": round(card["spouse_degree_violation_rate"], 4),
             "degree_dist": card["spouse_degree_dist"]},
            {"relation": "team relations (band/dance/sport)", "constraint": "component_size>=3",
             "satisfaction_rate": round(card["team_component_ge3_rate"], 4),
             "n_components": card["team_components"]},
        ],
        "negative_rules": negative,
    }
    with open(settings.CONFIG_DIR / "logic_rules.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False)

    with open(out / "mining_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"train_albums": sorted(train_set), "n_train": len(train_rels),
                   "n_triangles_train": train_tri, "n_triangles_full": full_tri,
                   "n_rules": len(selected), "n_negative": len(negative)},
                  f, ensure_ascii=False, indent=2)

    print(f"切分: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    print(f"全量三角={full_tri}  训练三角={train_tri}")
    print(f"规则库: 传递规则={len(selected)} 负约束={len(negative)}  -> config/logic_rules.yaml")
    for r in selected[:6]:
        print(f"  {r['body']} -> {r['head']}  n={r['support']} conf={r['confidence']}")
    print(f"输出 -> {out}")
    return doc


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
