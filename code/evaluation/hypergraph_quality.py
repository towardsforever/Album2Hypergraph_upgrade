"""Phase 1：超图质量五指标 + 固定 τ=0.16 基线（对应论文 §3.3 建边规则）。

五指标（v4 设计方案 §3.2）：
  纯度 Purity / 覆盖率 Coverage / 冲突信号率 / 孤岛桥接率 / 连通性
输出：outputs/phase1/t7_baseline.csv + quality_summary.json
"""
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from config.label_maps import STR_TO_LABEL_PIPA

TAU = 0.16
ALPHA = BETA = 0.5


def load_albums():
    """album -> photo -> {"persons": set, "pairs": {(pa,pb): {"rel","gt"}}}"""
    albums = defaultdict(lambda: defaultdict(lambda: {"persons": set(), "pairs": {}}))
    with open(settings.PIPA_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            photo = albums[d["album_id"]][str(d["photo_id"])]
            p1, p2 = str(d["person1_id"]), str(d["person2_id"])
            photo["persons"].update((p1, p2))
            pl = d.get("pseudo_labels") or []
            top = pl[0] if pl else {}
            photo["pairs"][tuple(sorted((p1, p2)))] = {
                "rel": top.get("relation"), "gt": d.get("ground_truth"),
            }
    return albums


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def evaluate(albums, decider=None):
    """五指标评估。decider(Gi, Gj, s_node, s_edge) -> bool：自定义建边判定
    （None = 固定 τ=0.16 基线，Phase 1 行为不变）。"""
    n_hyper = 0                       # 超边总数
    n_verifiable = 0                  # 有共享 pair 可判纯度的超边
    n_pure = 0
    n_conflict_signal = 0
    covered_pairs = set()             # 被超边覆盖的多图 pair
    multi_pairs = set()               # 全部多图 pair
    single_pairs = set()              # 单图 pair（孤岛）
    album_person_pair_photos = defaultdict(lambda: defaultdict(set))  # pair -> photos
    comp_counts, largest_fracs = [], []

    for aid, photos in albums.items():
        # pair -> photos 索引（本相册内）
        for pid, pdata in photos.items():
            for pk in pdata["pairs"]:
                album_person_pair_photos[aid][pk].add(pid)
        uf = UnionFind(photos.keys())
        for pi, pj in combinations(sorted(photos.keys()), 2):
            Gi, Gj = photos[pi], photos[pj]
            shared_persons = Gi["persons"] & Gj["persons"]
            denom_v = len(Gi["persons"]) + len(Gj["persons"])
            s_node = len(shared_persons) / denom_v if denom_v else 0.0
            shared_pairs = set(Gi["pairs"]) & set(Gj["pairs"])
            conflict = [pk for pk in shared_pairs
                        if Gi["pairs"][pk]["rel"] != Gj["pairs"][pk]["rel"]]
            denom_e = len(Gi["pairs"]) + len(Gj["pairs"])
            s_edge = len(conflict) / denom_e if denom_e else 0.0
            if decider is None:
                keep = ALPHA * s_node + BETA * s_edge >= TAU
            else:
                keep = decider(Gi, Gj, s_node, s_edge)
            if not keep:
                continue
            n_hyper += 1
            uf.union(pi, pj)
            if conflict:
                n_conflict_signal += 1
            if shared_pairs:
                n_verifiable += 1
                same_gt = sum(1 for pk in shared_pairs
                              if Gi["pairs"][pk]["gt"] is not None
                              and Gi["pairs"][pk]["gt"] == Gj["pairs"][pk]["gt"])
                if same_gt / len(shared_pairs) > 0.5:
                    n_pure += 1
                for pk in shared_pairs:
                    covered_pairs.add((aid, pk))
        comps = defaultdict(int)
        for pid in photos:
            comps[uf.find(pid)] += 1
        comp_counts.append(len(comps))
        largest_fracs.append(max(comps.values()) / len(photos))

    for aid, pair_map in album_person_pair_photos.items():
        for pk, pset in pair_map.items():
            (multi_pairs if len(pset) >= 2 else single_pairs).add((aid, pk))

    # 孤岛桥接率：单图 pair (a,b) 是否存在 c 使 (a,c) 与 (b,c) 在本相册中出现
    bridgeable = 0
    for aid, pk in single_pairs:
        pairs_in_album = set(album_person_pair_photos[aid].keys())
        a, b = pk
        persons = {x for pr in pairs_in_album for x in pr}
        for c in persons - {a, b}:
            if tuple(sorted((a, c))) in pairs_in_album and tuple(sorted((b, c))) in pairs_in_album:
                bridgeable += 1
                break

    return {
        "tau": TAU, "alpha": ALPHA, "beta": BETA,
        "hyperedges": n_hyper,
        "purity": n_pure / n_verifiable if n_verifiable else 0.0,
        "verifiable_hyperedges": n_verifiable,
        "coverage": len(covered_pairs & multi_pairs) / len(multi_pairs) if multi_pairs else 0.0,
        "conflict_signal_rate": n_conflict_signal / n_hyper if n_hyper else 0.0,
        "island_bridge_rate": bridgeable / len(single_pairs) if single_pairs else 0.0,
        "multi_photo_pairs": len(multi_pairs),
        "single_photo_pairs": len(single_pairs),
        "mean_components": sum(comp_counts) / len(comp_counts),
        "mean_largest_component_frac": sum(largest_fracs) / len(largest_fracs),
    }


def main():
    out = settings.ensure_outputs("phase1")
    metrics = evaluate(load_albums())
    with open(out / "t7_baseline.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "tau", "hyperedges", "purity", "coverage",
                    "conflict_signal_rate", "island_bridge_rate",
                    "mean_components", "mean_largest_component_frac"])
        w.writerow(["fixed_tau", metrics["tau"], metrics["hyperedges"],
                    round(metrics["purity"], 4), round(metrics["coverage"], 4),
                    round(metrics["conflict_signal_rate"], 4),
                    round(metrics["island_bridge_rate"], 4),
                    round(metrics["mean_components"], 2),
                    round(metrics["mean_largest_component_frac"], 4)])
    with open(out / "quality_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"固定τ={TAU} 超边={metrics['hyperedges']}  "
          f"纯度={metrics['purity']:.3f} 覆盖={metrics['coverage']:.3f}  "
          f"冲突率={metrics['conflict_signal_rate']:.3f} 桥接={metrics['island_bridge_rate']:.3f}  "
          f"连通分量={metrics['mean_components']:.1f}")
    print(f"输出 -> {out}")
    return metrics


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
