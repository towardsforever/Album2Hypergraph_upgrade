"""Phase 4 L0 pipeline helpers.

This module now exposes the memory-backed hypergraph retriever, the single
hypergraph predictor, pair-level prediction, edge-level accounting, and a
lightweight compatibility hook for older pilot scripts.
"""

import json
from collections import defaultdict
from pathlib import Path

from config import settings
from config.label_maps import STR_TO_LABEL_PIPA

__all__ = [
    "load_test_edges", "build_pipeline", "predict_pairs",
    "edge_acc", "tune_weights",
]


def load_test_edges(album_set, jsonl_path=None):
    """Collect test edges for a set of album ids.

    Returns a dict keyed by (album, sorted(person1, person2)) with the
    underlying edge list, MLLM top-1 labels, and confidence strings.
    """
    path = Path(jsonl_path or settings.PIPA_JSONL)
    by_pair = defaultdict(lambda: {"edges": [], "mllm_top1": [], "confs": []})
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            album = str(d["album_id"])
            if album not in album_set:
                continue
            p1, p2 = str(d["person1_id"]), str(d["person2_id"])
            pk = (album, tuple(sorted((p1, p2))))
            gt = d.get("ground_truth")
            pl = d.get("pseudo_labels") or []
            top = pl[0] if pl else {}
            rel = top.get("relation")
            by_pair[pk]["edges"].append(gt)
            by_pair[pk]["mllm_top1"].append(STR_TO_LABEL_PIPA[rel] if rel in STR_TO_LABEL_PIPA else None)
            by_pair[pk]["confs"].append(top.get("confidence", ""))
    return by_pair


def build_pipeline(memory_root=None, consensus_weights=None):
    """Build the memory retriever plus the single hypergraph agent."""
    from agents.v4.retrieval import Retriever
    from agents.v4.hypergraph_agent import HypergraphAgent
    from agents.v4.consensus import Consensus

    memory_root = Path(memory_root or (settings.OUTPUTS_DIR / "phase3" / "memory"))
    retriever = Retriever(memory_root)
    agents = [HypergraphAgent()]
    consensus = Consensus(consensus_weights)
    return retriever, agents, consensus


def predict_pairs(retriever, agents, consensus, pair_keys, weights=None, pkg_transform=None):
    """Run the L0 pipeline for the provided pair keys.

    pkg_transform(pkg) may rewrite the retrieved evidence package before the
    agents see it, enabling ablations on the shared memory structure.
    """
    preds = {}
    for album, (p1, p2) in pair_keys:
        pkg = retriever.fetch(album, p1, p2)
        if pkg_transform is not None:
            pkg = pkg_transform(dict(pkg))
        if pkg["evidence"] is None:
            preds[(album, (p1, p2))] = {
                "pred": None,
                "uncertain": True,
                "prediction_set": [],
                "agents": [],
            }
            continue
        outs = [a.evaluate(pkg) for a in agents]
        fused = consensus.fuse(outs, weights=weights)
        fused["agents"] = outs
        preds[(album, (p1, p2))] = fused
    return preds


def edge_acc(preds, by_pair):
    """Edge-level conservative accuracy: one pair prediction applies to all edges."""
    c = t = 0
    base_c = 0
    for pk, rec in by_pair.items():
        pred = preds.get(pk, {}).get("pred")
        for gt, top1 in zip(rec["edges"], rec["mllm_top1"]):
            if not isinstance(gt, int):
                continue
            t += 1
            c += (pred == gt)
            base_c += (top1 == gt)
    return {
        "n_edges": t,
        "l0": c / t * 100 if t else 0.0,
        "mllm_top1": base_c / t * 100 if t else 0.0,
    }


def tune_weights(retriever, agents, consensus, val_pairs, hypergraph=1.0):
    """Compatibility shim for older pilot scripts."""
    weights = {"hypergraph": hypergraph}
    preds = predict_pairs(retriever, agents, consensus, val_pairs.keys(), weights=weights)
    return weights, edge_acc(preds, val_pairs)["l0"]
