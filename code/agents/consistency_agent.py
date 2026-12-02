from collections import defaultdict

class ConsistencyAgent:
    def check(self, goh, edges_list):
        conflicts = []
        for he in goh.hyperedges:
            for pair, votes in he.aggregated_predictions.items():
                if len(list(votes.keys())) > 1:
                    conflicts.append({
                        "hyperedge_id": he.id, "pair": pair,
                        "relations": list(votes.keys()), "type": "hyperedge_internal"
                    })
        pair_photos = defaultdict(list)
        for e in edges_list:
            if e.pseudo_labels:
                pair = (e.album_id, e.person1_id, e.person2_id)
                pair_photos[pair].append({
                    "photo": e.photo_id, "relation": e.top_relation,
                    "confidence": e.top_confidence
                })
        for pair, preds in pair_photos.items():
            if len(preds) >= 2:
                rels = set(p["relation"] for p in preds)
                if len(rels) > 1:
                    conflicts.append({
                        "hyperedge_id": -1, "pair": (pair[1], pair[2]),
                        "relations": list(rels), "type": "cross_photo"
                    })
        return conflicts
