from collections import Counter

def jaccard_similarity(set1, set2):
    if not set1 or not set2:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0

def edge_similarity(edge_set1, edge_set2):
    """Compute Jaccard similarity between two sets of person-pair edges"""
    if not edge_set1 or not edge_set2:
        return 0.0
    intersection = len(edge_set1 & edge_set2)
    union = len(edge_set1 | edge_set2)
    return intersection / union if union > 0 else 0.0

def combined_similarity(persons1, persons2, edge_set1, edge_set2, alpha=0.5, beta=0.5):
    """Combined node + edge similarity (Eq. 3 in paper)"""
    node_sim = jaccard_similarity(persons1, persons2)
    e_sim = edge_similarity(edge_set1, edge_set2)
    return alpha * node_sim + beta * e_sim

class AdaptiveThreshold:
    def __init__(self, percentile=0.4, min_threshold=0.05):
        self.percentile = percentile
        self.min_threshold = min_threshold
        self.threshold = None
        self.all_similarities = []
    
    def fit(self, similarities):
        self.all_similarities = sorted(similarities)
        if not self.all_similarities:
            self.threshold = self.min_threshold
        else:
            idx = int(len(self.all_similarities) * self.percentile)
            idx = max(0, min(idx, len(self.all_similarities) - 1))
            self.threshold = max(self.all_similarities[idx], self.min_threshold)
        return self.threshold
    
    def predict(self, sim):
        if self.threshold is None:
            return True
        return sim >= self.threshold
