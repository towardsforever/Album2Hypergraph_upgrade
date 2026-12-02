from collections import Counter

class ArbitrationAgent:
    def arbitrate(self, pair, rel, conf, conflicts, triangle_ins):
        decisions = []
        if conf > 0.8 and not conflicts:
            decisions.append(("KEPT", rel, conf))
        if conf > 0.8 and conflicts:
            if triangle_ins:
                best = max(triangle_ins, key=lambda x: x[3])
                if best[3] > conf:
                    decisions.append(("CORRECTED", best[0], best[3]))
                else:
                    decisions.append(("KEPT_CONFLICT", rel, conf))
            else:
                decisions.append(("KEPT_CONFLICT", rel, conf))
        if conf < 0.4 and triangle_ins:
            best = max(triangle_ins, key=lambda x: x[3])
            decisions.append(("CORRECTED_LOW", best[0], best[3]))
        if 0.4 <= conf <= 0.8 and triangle_ins:
            best = max(triangle_ins, key=lambda x: x[3])
            if best[3] > conf + 0.1:
                decisions.append(("CORRECTED_MED", best[0], best[3]))
            else:
                decisions.append(("KEPT_MED", rel, conf))
        if not decisions:
            decisions.append(("KEPT", rel, conf))
        decisions.sort(key=lambda x: -x[2])
        return decisions[0]

    def batch_arbitrate(self, pairs, conflicts, triangle_results):
        results = {}
        for pair, rel, conf in pairs:
            spair = tuple(sorted((str(pair[0]), str(pair[1]))))
            pc = []
            for c in conflicts:
                cpair = c.get("pair")
                if cpair and len(cpair) >= 2:
                    cp = tuple(sorted((str(cpair[0]), str(cpair[1]))))
                    if cp == spair:
                        pc.append(c)
            pt = []
            for t in triangle_results:
                tr = t["triangle"]
                tri_pairs = [
                    tuple(sorted((str(tr[0]), str(tr[1])))),
                    tuple(sorted((str(tr[1]), str(tr[2])))),
                    tuple(sorted((str(tr[0]), str(tr[2])))),
                ]
                if spair in tri_pairs:
                    pt.append(t)
            st, nr, nc = self.arbitrate(pair, rel, conf, pc, pt)
            results[pair] = {
                "original_relation": rel, "original_confidence": conf,
                "final_relation": nr, "final_confidence": nc,
                "status": st, "had_conflict": len(pc) > 0, "had_triangle": len(pt) > 0
            }
        return results