import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config.label_maps import STR_TO_LABEL_PIPA
from pipa_common import conf_weight, group_pairs, load_edges, load_gt_labels


def run(jsonl_path, label_path):
    edges = load_edges(jsonl_path)
    gt_labels = load_gt_labels(label_path)
    pair_data = group_pairs(edges)
    strategies = {
        "best_single": lambda es: max(es, key=lambda x: conf_weight(x["conf"]))["rel"],
        "majority": lambda es: Counter(e["rel"] for e in es).most_common(1)[0][0],
        "weighted": lambda es: max(
            ((sum(conf_weight(e["conf"]) for e in es if e["rel"] == rel), rel)
             for rel in {e["rel"] for e in es}),
            key=lambda kv: (kv[0], kv[1]),
        )[1],
    }
    results = {}
    print("\n=== Voting Strategy Comparison ===")
    for name, strategy in strategies.items():
        correct = 0
        total = 0
        for _, es in pair_data.items():
            if len(es) < 2:
                continue
            gt = None
            for e in es:
                img_key = e["album"] + "_" + e["photo"]
                k1 = (img_key, e["p1"], e["p2"])
                k2 = (img_key, e["p2"], e["p1"])
                gt = gt_labels.get(k1, gt_labels.get(k2, -1))
                if gt != -1:
                    break
            if gt == -1:
                continue
            pred = strategy(es)
            if pred in STR_TO_LABEL_PIPA and STR_TO_LABEL_PIPA[pred] == gt:
                correct += 1
            total += 1
        results[name] = {"correct": correct, "total": total,
                         "acc": correct / total * 100 if total > 0 else 0}
        print("  {:15s}: {:5d}/{:5d} = {:5.2f}%".format(name, correct, total, results[name]["acc"]))
    return results


if __name__ == "__main__":
    run("data/PIPA/ml_edges_results_pipa.jsonl",
        "data/PIPA/new_pairwise_face_train_labels.txt")
