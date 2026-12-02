"""
CLIP Feature Integration into GoH Builder
Add this to Album2Hypergraph_v2/graph/similarity.py
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class CLIPEnhancedSimilarity:
    """Enhanced GoH similarity with CLIP visual features"""

    def __init__(self, clip_features_path="data/PIPA/clip_features.npz",
                 person_weight=0.2, edge_weight=0.2, visual_weight=0.6):
        self.person_weight = person_weight
        self.edge_weight = edge_weight
        self.visual_weight = visual_weight
        self.clip_features = self._load_features(clip_features_path)

    def _load_features(self, path):
        """Load pre-extracted CLIP features"""
        data = np.load(path, allow_pickle=True)
        features = {}
        album_ids = data["album_ids"]
        photo_ids = data["photo_ids"]
        feats = data["features"]
        for i in range(len(album_ids)):
            features[(str(album_ids[i]), str(photo_ids[i]))] = feats[i]
        print(f"Loaded {len(features)} CLIP features from {path}")
        return features

    def compute(self, graph_i, graph_j):
        """Combined similarity: Jaccard(person) + Jaccard(edge) + CLIP(visual)"""
        from .similarity import jaccard_similarity as jaccard

        # Person overlap
        person_sim = jaccard(graph_i.persons, graph_j.persons)

        # Edge consistency
        e_set_i = set(graph_i.edges.keys())
        e_set_j = set(graph_j.edges.keys())
        edge_sim = jaccard(e_set_i, e_set_j)

        # Visual similarity
        key_i = (graph_i.album_id, graph_i.photo_id)
        key_j = (graph_j.album_id, graph_j.photo_id)
        feat_i = self.clip_features.get(key_i)
        feat_j = self.clip_features.get(key_j)

        if feat_i is not None and feat_j is not None:
            visual_sim = float(cosine_similarity(
                feat_i.reshape(1, -1), feat_j.reshape(1, -1)
            )[0][0])
        else:
            visual_sim = 0.0

        return (self.person_weight * person_sim +
                self.edge_weight * edge_sim +
                self.visual_weight * visual_sim)