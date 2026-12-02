import sys
from collections import defaultdict
from data.pipa_loader import PIPALoader
from graph.graph_builder import GraphBuilder
from graph.hypergraph_builder import GoHBuilder
from agents.orchestrator import Orchestrator

def run():
    loader = PIPALoader(
        "data/PIPA/ml_edges_results_pipa.jsonl",
        "data/PIPA/new_pairwise_face_train_labels.txt"
    ).load()
    albums = loader.group_by_album()
    print(f"Albums: {len(albums)}")
    gb = GraphBuilder()
    goh_builder = GoHBuilder(adaptive=True)
    s = {"a":0,"e":0,"p":0,"c":0,"t":0,"corr":0,"k":0}
    for aid, es in albums.items():
        if len(es) < 3:
            continue
        try:
            graphs = gb.build_album_graphs(es)
            goh = goh_builder.build(aid, graphs, es)
            pg = defaultdict(list)
            for e in es:
                pg[(e.person1_id, e.person2_id)].append(e)
            fd, dt = Orchestrator().run(goh, es, dict(pg))
            s["a"] += 1; s["e"] += len(es); s["p"] += len(pg)
            s["c"] += len(dt["conflicts"]); s["t"] += len(dt["triangles"])
            for d in fd.values():
                if "CORRECTED" in d["status"]:
                    s["corr"] += 1
                else:
                    s["k"] += 1
        except Exception as ex:
            print(f"  Skip {aid}: {ex}")
    print()
    print("=== Experiment C Results ===")
    for k, v in s.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    run()
