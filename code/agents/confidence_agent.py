from collections import Counter
from config.label_maps import STR_TO_LABEL_PIPA, CONFIDENCE_WEIGHTS

class ConfidenceAgent:
    def __init__(self):
        self.weights = {"self_consistency": 0.35, "photo_freq": 0.20,
                       "agreement": 0.25, "max_conf": 0.10, "top_gap": 0.10}

    def compute(self, edge, cross_photo_preds=None):
        features = self._extract_features(edge, cross_photo_preds)
        return self._score(features)

    def _extract_features(self, edge, cross_photo_preds):
        features = {}
        features["max_conf"] = CONFIDENCE_WEIGHTS.get(edge.top_confidence, 0) / 3.0
        if cross_photo_preds and len(cross_photo_preds) > 0:
            all_rels = [p["relation"] for p in cross_photo_preds if p["relation"] in STR_TO_LABEL_PIPA]
            if all_rels:
                counter = Counter(all_rels)
                most_common = counter.most_common(1)[0]
                features["self_consistency"] = most_common[1] / len(all_rels)
                features["photo_freq"] = min(len(all_rels) / 5.0, 1.0)
                features["agreement"] = most_common[1] / len(all_rels)
            else:
                features["self_consistency"] = 0.5
                features["photo_freq"] = 0.0
                features["agreement"] = 0.5
        else:
            features["self_consistency"] = 0.5
            features["photo_freq"] = 0.0
            features["agreement"] = 0.5
        features["top_gap"] = self._compute_top_gap(edge)
        return features

    def _compute_top_gap(self, edge):
        labels = edge.pseudo_labels[:3]
        if len(labels) >= 2:
            w1 = CONFIDENCE_WEIGHTS.get(labels[0]["confidence"], 0)
            w2 = CONFIDENCE_WEIGHTS.get(labels[1]["confidence"], 0)
            return min((w1 - w2) / 3.0 + 0.5, 1.0)
        return 0.5

    def _score(self, features):
        score = 0.0
        for key, weight in self.weights.items():
            score += weight * features.get(key, 0.5)
        return min(max(score, 0.0), 1.0)
