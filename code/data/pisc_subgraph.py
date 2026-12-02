"""Phase 6：PISC 子图拆分（滑动窗口伪相册）。

对 ≥3 人的 PISC 大图：人物按 bbox 中心 x 排序 → 滑动窗口取子集
+ 2 张随机组合子图 + 原始完整图，构成"伪相册"。
输出：outputs/phase6/pisc_pseudo_albums.json + 统计
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings

SEED = 42
MIN_PERSONS = 3
WINDOW_MAX = 5
N_RANDOM = 2


def load_pisc_photos():
    photos = defaultdict(lambda: {"edges": [], "bbox": {}})
    with open(settings.PISC_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            ph = photos[str(d["photo_id"])]
            p1, p2 = str(d["person1_id"]), str(d["person2_id"])
            ph["edges"].append({"pair": [p1, p2], "rel": d.get("predicted_relation"),
                                "gt": d.get("ground_truth")})
            if d.get("face1_bbox") and p1 not in ph["bbox"]:
                ph["bbox"][p1] = d["face1_bbox"]
            if d.get("face2_bbox") and p2 not in ph["bbox"]:
                ph["bbox"][p2] = d["face2_bbox"]
    return photos


def person_sort_key(bbox):
    if bbox and len(bbox) == 4 and bbox[2] > 0:
        return bbox[0] + bbox[2] / 2
    return 0.0


def split_photo(photo_id, record, rng):
    persons = sorted(record["bbox"].keys() or
                     {p for e in record["edges"] for p in e["pair"]},
                     key=lambda p: person_sort_key(record["bbox"].get(p)))
    n = len(persons)
    if n < MIN_PERSONS:
        return None
    w = min(WINDOW_MAX, n)
    s = max(1, w // 2)
    windows = [persons[i:i + w] for i in range(0, n - w + 1, s)]
    subgraphs = [{"type": "window", "members": m} for m in windows]
    for _ in range(N_RANDOM):
        k = min(w, n)
        subgraphs.append({"type": "random",
                          "members": sorted(rng.sample(persons, k))})
    subgraphs.append({"type": "full", "members": persons})
    # 每个子图携带诱导边
    out = []
    for sg in subgraphs:
        mset = set(sg["members"])
        edges = [e["pair"] for e in record["edges"]
                 if e["pair"][0] in mset and e["pair"][1] in mset]
        out.append({"photo": photo_id, "kind": sg["type"],
                    "members": sg["members"], "edges": edges})
    return out


def main():
    out = settings.ensure_outputs("phase6")
    rng = random.Random(SEED)
    photos = load_pisc_photos()
    albums = {}
    n_sg = []
    for pid, rec in photos.items():
        sub = split_photo(pid, rec, rng)
        if sub:
            albums[pid] = sub
            n_sg.append(len(sub))
    stats = {"source_photos": len(albums),
             "subgraphs_per_photo": {
                 "min": min(n_sg), "max": max(n_sg),
                 "mean": sum(n_sg) / len(n_sg)},
             "total_subgraphs": sum(n_sg),
             "window_max": WINDOW_MAX, "n_random": N_RANDOM, "seed": SEED}
    with open(out / "pisc_pseudo_albums.json", "w", encoding="utf-8") as f:
        json.dump(albums, f, ensure_ascii=False)
    with open(out / "pisc_subgraph_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"伪相册: 源照片={stats['source_photos']}  子图/照片 "
          f"{stats['subgraphs_per_photo']['min']}-{stats['subgraphs_per_photo']['max']}"
          f"(均 {stats['subgraphs_per_photo']['mean']:.1f})  总子图={stats['total_subgraphs']}")
    return stats


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
