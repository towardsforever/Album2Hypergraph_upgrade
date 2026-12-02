"""Phase 6 实验：PISC 泛化——规则挖掘 + 三角链逻辑校正（零新增 MLLM 推理）。

设计：PISC 每张照片是单图相册；≥3 人照片内存在闭包三角（实测 2,331 个）。
在 60% 训练照片上挖掘 6 类关系三角规则，在 25% 测试照片上做门控融合：
  final = M1软分布 × 1.0 + 逻辑票 × w_logic × (1 − M1_top1)
输出：outputs/phase6/pisc_results.json + pisc_rules.yaml + pisc_predictions.jsonl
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
from experiments.experiment_v_island import conf_weight

RANK_W = (0.6, 0.3, 0.1)
SEED = 42
MIN_SUPPORT = 10
MIN_CONF = 0.55
W_LOGIC = 0.8


def load_pisc():
    by_photo = defaultdict(lambda: {"pairs": defaultdict(list)})
    with open(settings.PISC_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pid = str(d["photo_id"])
            pk = tuple(sorted((str(d["person1_id"]), str(d["person2_id"]))))
            pl = d.get("pseudo_labels") or []
            by_photo[pid]["pairs"][pk].append({
                "cands": [(x.get("relation"), x.get("confidence", "")) for x in pl[:3]],
                "gt": d.get("ground_truth"),
                "top1": d.get("predicted_relation"),
            })
    return by_photo


def split_photos(photo_ids):
    ids = sorted(photo_ids)
    rng = random.Random(SEED)
    rng.shuffle(ids)
    n = len(ids)
    return (set(ids[:int(n * 0.6)]), set(ids[int(n * 0.6):int(n * 0.75)]),
            set(ids[int(n * 0.75):]))


def pair_m1(recs):
    score = Counter()
    for r in recs:
        for rank, (rel, conf) in enumerate(r["cands"]):
            if rel:
                score[rel] += conf_weight(conf) * RANK_W[rank]
    return score


def photo_voted_rel(pairs):
    return {pk: (sc.most_common(1)[0][0] if sc else None)
            for pk, sc in ((pk, pair_m1(recs)) for pk, recs in pairs.items())}


def find_triangles(pairs):
    adj = defaultdict(set)
    for a, b in pairs:
        adj[a].add(b)
        adj[b].add(a)
    for a, b, c in combinations(sorted(adj), 3):
        if b in adj[a] and c in adj[a] and c in adj[b]:
            yield (a, b, c)


def mine_rules(photos, train_ids):
    pattern, body_total, head_total = Counter(), Counter(), Counter()
    for pid in train_ids:
        pairs = photos[pid]["pairs"]
        rel = photo_voted_rel(pairs)
        rel = {k: v for k, v in rel.items() if v}
        for a, b, c in find_triangles(rel):
            r_ab, r_bc, r_ac = rel[tuple(sorted((a, b)))], rel[tuple(sorted((b, c)))], rel[tuple(sorted((a, c)))]
            for r1, r2, r3 in ((r_ab, r_bc, r_ac), (r_bc, r_ac, r_ab), (r_ac, r_ab, r_bc)):
                pattern[(r1, r2, r3)] += 1
                body_total[(r1, r2)] += 1
                head_total[r3] += 1
    grand = sum(head_total.values()) or 1
    rules = {}
    for (r1, r2, r3), n in pattern.items():
        conf = n / body_total[(r1, r2)]
        if n >= MIN_SUPPORT and conf >= MIN_CONF and conf >= body_top_conf(body_total, pattern, r1, r2):
            rules[tuple(sorted((r1, r2)))] = {
                "head": r3, "support": n, "confidence": round(conf, 4),
                "lift": round(conf / (head_total[r3] / grand), 3)}
    return rules


def body_top_conf(body_total, pattern, r1, r2):
    best = 0.0
    for (a, b, r3), n in pattern.items():
        if (a, b) == (r1, r2):
            best = max(best, n / body_total[(r1, r2)])
    return best


def evaluate(photos, test_ids, rules):
    base_c = m1_c = full_c = t = 0
    fire = 0
    per_pair = []
    for pid in test_ids:
        pairs = photos[pid]["pairs"]
        rel = photo_voted_rel(pairs)
        tri_map = defaultdict(list)   # pair -> rule votes
        for a, b, c in find_triangles(pairs):
            for (x, y, z) in ((a, c, b), (b, c, a)):
                e1 = rel.get(tuple(sorted((z, x))))
                e2 = rel.get(tuple(sorted((z, y))))
                if not e1 or not e2:
                    continue
                rule = rules.get(tuple(sorted((e1, e2))))
                if rule:
                    tri_map[tuple(sorted((x, y)))].append(
                        (rule["head"], rule["confidence"]))
        for pk, recs in pairs.items():
            gt = recs[0]["gt"]
            if not gt:
                continue
            t += 1
            top1 = recs[0]["top1"]
            base_c += (top1 == gt)
            m1 = pair_m1(recs)
            m1_pred = m1.most_common(1)[0][0] if m1 else None
            m1_c += (m1_pred == gt)
            total = sum(m1.values()) or 1
            m1_top1 = (m1.most_common(1)[0][1] / total) if m1 else 0
            final = dict(m1)
            votes = tri_map.get(pk, [])
            if votes:
                fire += 1
                gate = max(1.0 - m1_top1, 0.15)
                for head, conf in votes:
                    final[head] = final.get(head, 0.0) + W_LOGIC * conf * gate
            pred = max(final.items(), key=lambda kv: (kv[1], kv[0]))[0] if final else None
            full_c += (pred == gt)
            per_pair.append({"photo": pid, "pair": list(pk), "gt": gt,
                             "base": top1, "m1": m1_pred, "pred": pred,
                             "n_rule_votes": len(votes)})
    return {"n_edges": t, "baseline": base_c / t * 100, "m1": m1_c / t * 100,
            "full": full_c / t * 100, "rule_fire_pairs": fire,
            "per_pair": per_pair}


def main():
    out = settings.ensure_outputs("phase6")
    photos = load_pisc()
    train_ids, val_ids, test_ids = split_photos(photos.keys())
    rules = mine_rules(photos, train_ids)
    res = evaluate(photos, test_ids, rules)

    # 伪相册子集（≥3 人照片）单独报告——三角链的作用域
    ge3 = set()
    for pid in test_ids:
        persons = set()
        for pk in photos[pid]["pairs"]:
            persons.update(pk)
        if len(persons) >= 3:
            ge3.add(pid)
    sub = [r for r in res["per_pair"] if r["photo"] in ge3]
    if sub:
        res["pseudo_album_subset"] = {
            "n_edges": len(sub),
            "baseline": sum(r["base"] == r["gt"] for r in sub) / len(sub) * 100,
            "full": sum(r["pred"] == r["gt"] for r in sub) / len(sub) * 100,
        }
    # 逐边预测落盘（显著性检验用）
    with open(out / "pisc_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in res["per_pair"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res.pop("per_pair")
    res.update({"n_rules": len(rules), "split": [len(train_ids), len(val_ids), len(test_ids)],
                "paper_v1_reference": 69.39})

    with open(out / "pisc_rules.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"meta": {"source": "PISC train photos", "min_support": MIN_SUPPORT,
                                 "min_conf": MIN_CONF},
                        "rules": [{"body": list(k), **v} for k, v in
                                  sorted(rules.items(), key=lambda kv: -kv[1]["support"])]},
                       f, allow_unicode=True, sort_keys=False)
    with open(out / "pisc_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"PISC: 切分 {res['split']}  规则 {len(rules)} 条  触发 {res['rule_fire_pairs']} pair")
    print(f"基线={res['baseline']:.2f}%  M1={res['m1']:.2f}%  完整={res['full']:.2f}%  "
          f"(论文v1参考 69.39%)")
    if "pseudo_album_subset" in res:
        s = res["pseudo_album_subset"]
        print(f"伪相册子集({s['n_edges']}边): 基线={s['baseline']:.2f}%  完整={s['full']:.2f}%")
    return res


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
