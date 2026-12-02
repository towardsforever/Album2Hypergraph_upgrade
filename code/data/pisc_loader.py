import json
from collections import defaultdict
from config.label_maps import STR_TO_LABEL_PISC, LABEL_TO_STR_PISC, CONFIDENCE_WEIGHTS

class PISCEdge:
    def __init__(self, data: dict):
        self.edge_id = data["edge_id"]
        self.photo_id = data["photo_id"]
        self.album_id = data.get("album_id", data["photo_id"])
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
    
    def __repr__(self):
        return f"PISCEdge({self.photo_id}: {self.person_pair} -> {self.top_relation})"

class PISCLoader:
    def __init__(self, jsonl_path):
        self.jsonl_path = jsonl_path
        self.edges = []
        self._loaded = False
    
    def load(self):
        self.edges = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.edges.append(PISCEdge(json.loads(line)))
        self._loaded = True
        print(f"PISC Loader: {len(self.edges)} edges")
        return self
    
    def group_by_photo(self):
        photos = defaultdict(list)
        for e in self.edges:
            photos[e.photo_id].append(e)
        return dict(photos)
