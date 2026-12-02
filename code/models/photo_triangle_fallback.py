"""Pre-GoH photo-level triangle fallback over raw MLLM candidates."""
from __future__ import annotations

from collections import Counter, defaultdict


def collect_hits(rows, rule_index):
    """Collect same-photo triangle evidence without album merge or GoH state."""
    by_photo = defaultdict(dict)
    persons = defaultdict(set)
    for edge_id, row in rows.items():
        photo_key = (str(row["album"]), str(row["photo"]))
        pair = tuple(row["pair"])
        # Duplicate detections of one pair remain separate evaluation rows, but
        # only one representative may supply structural evidence.
        current = by_photo[photo_key].get(pair)
        if current is None or float(row.get("local_top", 0.0)) > float(current.get("local_top", 0.0)):
            by_photo[photo_key][pair] = row
        persons[photo_key].update(pair)

    out = {}
    for edge_id, row in rows.items():
        photo_key = (str(row["album"]), str(row["photo"]))
        p1, p2 = tuple(row["pair"])
        candidates = set(row.get("candidate_labels") or [])
        hits = []
        for third in sorted(persons[photo_key] - {p1, p2}):
            left = by_photo[photo_key].get(tuple(sorted((p1, third))))
            right = by_photo[photo_key].get(tuple(sorted((p2, third))))
            if left is None or right is None:
                continue
            if left.get("local_pred") is None or right.get("local_pred") is None:
                continue
            body = tuple(sorted((int(left["local_pred"]), int(right["local_pred"]))))
            rule = rule_index.get(body)
            if rule is None or int(rule["head"]) not in candidates:
                continue
            weight = float(rule["confidence"]) * min(
                float(left.get("local_top", 0.0)), float(right.get("local_top", 0.0)))
            hits.append({
                "third": str(third), "body": list(body),
                "head": int(rule["head"]), "head_name": rule.get("head_name"),
                "weight": weight, "rule_confidence": float(rule["confidence"]),
            })
        out[edge_id] = hits
    return out


def apply(rows, hits, *, beta, margin_limit, min_hits, min_strength):
    """Rerank only the raw edge's own MLLM candidates."""
    out = {}
    for edge_id, row in rows.items():
        candidates = set(row.get("candidate_labels") or [])
        scores = {int(k): float(v) for k, v in (row.get("local_scores") or {}).items()
                  if not candidates or int(k) in candidates}
        edge_hits = list(hits.get(edge_id) or [])
        strength = sum(float(hit.get("weight", 0.0)) for hit in edge_hits)
        accepted = (len(edge_hits) >= int(min_hits)
                    and strength >= float(min_strength)
                    and float(row.get("local_margin", 0.0)) <= float(margin_limit))
        additions = Counter()
        if accepted:
            for hit in edge_hits:
                head = int(hit["head"])
                if not candidates or head in candidates:
                    additions[head] += float(hit.get("weight", 0.0))
            total = sum(additions.values()) or 1.0
            for label, value in additions.items():
                scores[label] = scores.get(label, 0.0) + float(beta) * value / total
        pred = max(scores, key=lambda x: (scores[x], -x)) if scores else None
        out[edge_id] = {
            **row, "corrected_pred": pred, "corrected_scores": scores,
            "triangle_applied": bool(accepted and additions),
            "triangle_trace": {
                "candidate_closed": True,
                "pre_goh": True,
                "same_photo_only": True,
                "n_hits": len(edge_hits),
                "strength": strength,
                "third_persons": sorted({str(hit["third"]) for hit in edge_hits}),
            },
        }
    return out
