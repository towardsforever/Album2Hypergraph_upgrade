from collections import defaultdict

class PhotoGraph:
    """Represents a single-image relation graph Gi = (Vi, Ei)"""
    def __init__(self, photo_id, album_id):
        self.photo_id = photo_id
        self.album_id = album_id
        self.persons = set()
        self.edges = {}  # (p1, p2) -> (relation, confidence)
        self.raw_predictions = {}
    
    def add_edge(self, p1, p2, relation, confidence, raw_data):
        self.persons.add(str(p1))
        self.persons.add(str(p2))
        key = (str(p1), str(p2))
        self.edges[key] = (relation, confidence)
        self.raw_predictions[key] = raw_data
    
    def get_edge_set(self):
        """Return set of person-pair keys for similarity computation"""
        return set(self.edges.keys())

class GraphBuilder:
    """Build single-image relation graphs from MLLM predictions"""
    
    def build_album_graphs(self, album_edges):
        photos = defaultdict(list)
        for e in album_edges:
            photos[e.photo_id].append(e)
        
        graphs = {}
        for photo_id, edges in photos.items():
            g = PhotoGraph(photo_id, edges[0].album_id)
            for e in edges:
                rel = e.top_relation
                conf = e.top_confidence
                g.add_edge(e.person1_id, e.person2_id, rel, conf, e.pseudo_labels)
            graphs[photo_id] = g
        return graphs
