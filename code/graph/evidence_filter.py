"""Phase 3：相册级多候选证据汇总。

- load_photo_graphs()：丰富版加载（保留 top-3 候选、置信度、bbox、GT）
- soft_distribution()：单张照片的 top-3 软证据分布（16 维）
- aggregate_pair()：同一人物对的跨照片证据汇总 + 场景多样性加权
  + 证据质量标记
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from config.label_maps import STR_TO_LABEL_PIPA
from pipa_common import conf_weight

RANK_W = (0.6, 0.3, 0.1)
SCENE_SENSITIVE = {"presenter-audience", "leader-subordinate", "teacher-student"}


def load_photo_graphs():
    """album -> photo -> {"persons": set, "pairs": {(pa,pb): record}}。
    record: {rel, conf, cands, reasons, gt, bbox1, bbox2, mappable}"""
    albums = defaultdict(lambda: defaultdict(lambda: {"persons": set(), "pairs": {}}))
    with open(settings.PIPA_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            photo = albums[d["album_id"]][str(d["photo_id"])]
            p1, p2 = str(d["person1_id"]), str(d["person2_id"])
            photo["persons"].update((p1, p2))
            pl = d.get("pseudo_labels") or []
            top = pl[0] if pl else {}
            rel = top.get("relation")
            photo["pairs"][tuple(sorted((p1, p2)))] = {
                "rel": rel,
                "conf": top.get("confidence", ""),
                "cands": [(x.get("relation"), x.get("confidence", "")) for x in pl[:3]],
                "reasons": [x.get("reason", "") for x in pl[:3]],
                "gt": d.get("ground_truth"),
                "bbox1": d.get("face1_bbox"), "bbox2": d.get("face2_bbox"),
                "mappable": rel in STR_TO_LABEL_PIPA,
            }
    return albums


def soft_distribution(cands, mode="top3"):
    """候选关系 -> {label_id: 质量}（未归一化）。

    mode="top3"：保留原来的 top-3 软分布；
    mode="top1"：仅保留首选关系的保守投票，用来暂时停用 top-3 聚合。
    """
    dist = Counter()
    if not cands:
        return dist
    if mode == "top1":
        rel, conf = cands[0]
        if rel in STR_TO_LABEL_PIPA:
            dist[STR_TO_LABEL_PIPA[rel]] += conf_weight(conf)
        return dist
    for rank, (rel, conf) in enumerate(cands[:len(RANK_W)]):
        if rel in STR_TO_LABEL_PIPA:
            dist[STR_TO_LABEL_PIPA[rel]] += conf_weight(conf) * RANK_W[rank]
    return dist


def _bbox_sig(bbox1, bbox2):
    """几何签名：两人脸中心距与面积比（无量纲）。"""
    if not (bbox1 and bbox2 and len(bbox1) == 4 and len(bbox2) == 4):
        return None
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    if w1 <= 0 or w2 <= 0:
        return None
    cx1, cy1 = x1 + w1 / 2, y1 + h1 / 2
    cx2, cy2 = x2 + w2 / 2, y2 + h2 / 2
    scale = (w1 + w2) / 2
    return (abs(cx1 - cx2) / scale, abs(cy1 - cy2) / scale,
            (w1 * h1) / (w2 * h2 + 1e-6))


def scene_weights(records):
    """C2 场景多样性加权：与元素中位数签名距离越大权重越高（0.5–1.0）。"""
    sigs = [_bbox_sig(r.get("bbox1"), r.get("bbox2")) for r in records]
    valid = [s for s in sigs if s]
    if len(valid) < 2:
        return [1.0] * len(records), 0.0
    dims = len(valid[0])
    med = [sorted(s[d] for s in valid)[len(valid) // 2] for d in range(dims)]
    dists = [sum(abs(s[d] - med[d]) for d in range(dims)) if s else 0.0 for s in sigs]
    max_d = max(dists) or 1.0
    weights = [0.5 + 0.5 * (d / max_d) for d in dists]
    diversity = sum(dists) / len(dists)
    return weights, diversity


def aggregate_pair_weighted(records, mode="top3", candidate_gains=None,
                            source="album",
                            topology_beta=0.0, n_topology_structures=0):
    """对同一 pair 的多照片记录做可加权的相册级证据汇总。

    mode="top3"：保留原来的 top-3 软聚合 + 场景多样性加权；
    mode="top1"：只做保守 top-1 投票，暂时停用 top-3 聚合。
    candidate_gains 控制每张照片中每个候选关系的结构可靠性增益。
    返回 {pred, distribution, consistency, cross_conf, n_photos, scene_diversity, flags}"""
    if mode == "top1":
        weights = [1.0] * len(records)
        diversity = 0.0
    else:
        weights, diversity = scene_weights(records)
    if candidate_gains is None:
        candidate_gains = [{} for _ in records]
    score = Counter()
    top1_votes = []
    n_mappable = 0
    for idx, (rec, w) in enumerate(zip(records, weights)):
        dist = soft_distribution(rec["cands"], mode=mode)
        gains = candidate_gains[idx] if idx < len(candidate_gains) else {}
        for label, mass in dist.items():
            score[label] += mass * w * float(gains.get(label, 1.0))
        if rec["mappable"]:
            n_mappable += 1
            top1_votes.append(STR_TO_LABEL_PIPA[rec["rel"]])
    if not score:
        return None
    pred = max(score.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    total = sum(score.values())
    consistency = (sum(1 for v in top1_votes if v == pred) / len(top1_votes)) if top1_votes else 0.0
    flags = []
    if n_mappable < len(records):
        flags.append("H1")                       # 含提取失败
    if len(set(top1_votes)) > 1:
        flags.append("conflict")
        if any(r in SCENE_SENSITIVE for r in top1_votes):
            flags.append("H2")                   # 场景误导候选
    if len(records) == 1:
        flags.append("island")
    return {
        "pred": pred, "distribution": {str(k): round(v, 4) for k, v in score.most_common()},
        "consistency": round(consistency, 4),
        "cross_conf": round(score[pred] / total, 4) if total else 0.0,
        "n_photos": len(records), "n_mappable": n_mappable,
        "scene_diversity": round(diversity, 4), "flags": flags,
        "aggregation_mode": mode,
        "aggregation_source": source,
        "topology_beta": round(float(topology_beta), 4),
        "n_topology_structures": int(n_topology_structures),
    }


def aggregate_pair(records, mode="top3"):
    """对同一 pair 的多照片记录做相册级证据汇总。"""
    return aggregate_pair_weighted(records, mode=mode, source="album")


def pair_gt(records):
    c = Counter(r["gt"] for r in records if isinstance(r["gt"], int))
    if not c:
        return None
    return max(c.items(), key=lambda kv: (kv[1], -kv[0]))[0]
