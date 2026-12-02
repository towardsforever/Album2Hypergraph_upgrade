from agents.confidence_agent import ConfidenceAgent
from agents.consistency_agent import ConsistencyAgent
from agents.triangle_agent import TriangleAgent
from agents.arbitration_agent import ArbitrationAgent

class Orchestrator:
    def __init__(self):
        self.agent1 = ConfidenceAgent()
        self.agent2 = ConsistencyAgent()
        self.agent3 = TriangleAgent()
        self.agent4 = ArbitrationAgent()
        self.stats = {}
    
    def run(self, goh, edges_list, pair_grouped):
        from graph.hypergraph_builder import aggregate_hyperedge_predictions
        from config.label_maps import CONFIDENCE_WEIGHTS
        all_predictions = []
        for pair, es in pair_grouped.items():
            e = es[0]
            conf = self.agent1.compute(e, [])
            all_predictions.append((pair, e.top_relation, conf))
        self.stats["agent1"] = len(all_predictions)
        goh = aggregate_hyperedge_predictions(goh, edges_list, CONFIDENCE_WEIGHTS.get)
        conflicts = self.agent2.check(goh, edges_list)
        self.stats["agent2"] = len(conflicts)
        triangle_results = []
        for he in goh.hyperedges:
            triangle_results.extend(self.agent3.check_triangle(goh, he.id))
        self.stats["agent3"] = len(triangle_results)
        final = self.agent4.batch_arbitrate(all_predictions, conflicts, triangle_results)
        self.stats["agent4"] = len(final)
        return final, {"conflicts": conflicts, "triangles": triangle_results, "decisions": final}
