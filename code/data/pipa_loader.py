import json
from collections import defaultdict
from config.label_maps import STR_TO_LABEL_PIPA
from pipa_common import conf_weight

class PIPAEdge:
    """Single person-pair edge from PIPA JSONL"""
    def __init__(self, data: dict):
        self.edge_id = data["edge_id"]
        self.album_id = data["album_id"]
        self.photo_id = data["photo_id"]
        self.person1_id = data["person1_id"]
        self.person2_id = data["person2_id"]
        self.person_pair = (str(data["person1_id"]), str(data["person2_id"]))
        self.face1_bbox = data.get("face1_bbox", [])
        self.face2_bbox = data.get("face2_bbox", [])
        self.pseudo_labels = data.get("pseudo_labels", [])
    
    @property
    def top_relation(self) -> str:
        return self.pseudo_labels[0]["relation"] if self.pseudo_labels else "unknown"
    
    @property
    def top_confidence(self) -> str:
        return self.pseudo_labels[0]["confidence"] if self.pseudo_labels else "Low"
    
    def confidence_weight(self) -> int:
        return conf_weight(self.top_confidence)
    
    def __repr__(self):
        return f"PIPAEdge({self.album_id}/{self.photo_id}: {self.person_pair} -> {self.top_relation})"

class PIPALoader:
    """Load PIPA dataset from JSONL + GT label file"""
    
    def __init__(self, jsonl_path, label_path):
        self.jsonl_path = jsonl_path
        self.label_path = label_path
        self.edges = []
        self.gt_labels = {}
        self._loaded = False
    
    def load(self):
        self.edges = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.edges.append(PIPAEdge(json.loads(line)))
        with open(self.label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 12:
                    img_key = parts[0]
                    self.gt_labels[(img_key, parts[9], parts[10])] = int(parts[11])
        self._loaded = True
        print(f"PIPA Loader: {len(self.edges)} edges, {len(self.gt_labels)} GT labels")
        return self
    
    def build_key(self, album_id, photo_id):
        return album_id + "_" + photo_id
    
    def get_gt(self, edge):
        img_key = self.build_key(edge.album_id, edge.photo_id)
        k1 = (img_key, edge.person1_id, edge.person2_id)
        k2 = (img_key, edge.person2_id, edge.person1_id)
        return self.gt_labels.get(k1, self.gt_labels.get(k2, -1))
    
    def group_by_album(self):
        albums = defaultdict(list)
        for e in self.edges:
            albums[e.album_id].append(e)
        return dict(albums)
    
    def group_by_photo(self):
        photos = defaultdict(list)
        for e in self.edges:
            photos[e.photo_id].append(e)
        return dict(photos)
    
    def group_by_pair(self):
        pairs = defaultdict(list)
        for e in self.edges:
            pairs[(e.album_id, e.person1_id, e.person2_id)].append(e)
        return dict(pairs)
    
    def validate_prediction(self, edge):
        rel = edge.top_relation
        return rel in STR_TO_LABEL_PIPA
