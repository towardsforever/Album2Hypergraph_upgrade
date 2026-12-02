"""Compare GoH feature/index inputs under snapshot and workspace code."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def digest_array(x):
    x = np.asarray(x)
    return {"shape": list(x.shape), "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
            "min": float(x.min()) if x.size else None,
            "max": float(x.max()) if x.size else None,
            "mean": float(x.mean()) if x.size else None,
            "nonzero": int(np.count_nonzero(x))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-root", required=True,
                    help="directory containing Album2Hypergraph_v2")
    args = ap.parse_args()
    root = Path(args.package_root).resolve()
    sys.path[:0] = [str(root), str(root / "Album2Hypergraph_v2")]
    from config import settings
    import experiments.experiment_candidate_hypergraph_reliability as exp
    from graph.evidence_filter import load_photo_graphs

    splits = exp._load_splits()
    graphs = load_photo_graphs()
    data = exp._build_nodes(graphs, mode="top3")
    data["_index"] = exp._prepare_index(data)
    sets = {k: set(splits[k]) for k in ("train", "val", "test")}
    x = {}
    for feature_set in ("base", "graph", "hypergraph"):
        for split in ("train", "val", "test"):
            xx, yy, ids = exp._feature_matrix(data, feature_set, sets[split])
            x[f"{feature_set}_{split}"] = {
                "X": digest_array(xx), "y": digest_array(yy),
                "ids_sha256": hashlib.sha256(
                    json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                "positive": int(yy.sum()),
            }
    index = data["_index"]
    index_summary = {"pair_keys": len(data["by_album_pair"]),
                     "photo_pair_keys": len(data["by_photo_pair"]),
                     "record_keys": len(data["by_record"]),
                     "triad_edges": sum(len(v) for v in index["triad_edges"].values()),
                     "hyperedges": len(index["hyperedges"]),
                     "same_pair_label": len(index["same_pair_label"]),
                     "same_photo_person": len(index["same_photo_person"])}
    index_digest = hashlib.sha256(json.dumps(
        index["hyperedges"], sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    out = {"package_root": str(root), "data_dir": str(settings.DATA_DIR),
           "pipa_jsonl": str(settings.PIPA_JSONL),
           "candidate_nodes": len(data["nodes"]),
           "index_summary": index_summary, "index_sha256": index_digest,
           "features": x}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
