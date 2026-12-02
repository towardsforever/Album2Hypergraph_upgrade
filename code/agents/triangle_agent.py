class TriangleAgent:
    def __init__(self):
        self.patterns = {
            ("colleagues", "colleagues"): [("colleagues", 0.90, "transitive")],
            ("friends", "friends"): [("friends", 0.85, "transitive")],
            ("siblings", "siblings"): [("siblings", 0.80, "transitive")],
            ("classmates", "classmates"): [("classmates", 0.85, "transitive")],
            ("band members", "band members"): [("band members", 0.85, "transitive")],
            ("sport team members", "sport team members"): [("sport team members", 0.80, "transitive")],
            ("father-child", "father-child"): [("grandpa-grandchild", 0.40, "compositional")],
            ("mother-child", "mother-child"): [("grandma-grandchild", 0.40, "compositional")],
            ("siblings", "mother-child"): [("mother-child", 0.40, "compositional")],
            ("siblings", "father-child"): [("father-child", 0.40, "compositional")],
        }
    
    def infer(self, r1, r2):
        key = (r1, r2)
        key_inv = (r2, r1)
        if key in self.patterns: return self.patterns[key]
        if key_inv in self.patterns: return self.patterns[key_inv]
        return []
    
    def check_triangle(self, goh, he_id):
        triangles = goh.find_triangles(he_id)
        results = []
        for t in triangles:
            a, b, c = t["persons"]
            rels = t["relations"]
            ab = rels.get((a, b)) or rels.get((b, a))
            bc = rels.get((b, c)) or rels.get((c, b))
            ac = rels.get((a, c)) or rels.get((c, a))
            if ab and bc and ac:
                candidates = self.infer(ab[0], bc[0])
                for inferred_r, inferred_c, _ in candidates:
                    if inferred_r != ac[0]:
                        results.append({
                            "triangle": (a, b, c), "inconsistent": True,
                            "original": ac, "inferred": (inferred_r, inferred_c),
                            "confidence": min(ab[1], bc[1], inferred_c)
                        })
        return results
