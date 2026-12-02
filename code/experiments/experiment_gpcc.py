"""Validation-selected GPCC experiment with structural negative controls."""
from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if path not in sys.path:
        sys.path.insert(0, path)

from config import settings
from agents.v4.retrieval import Retriever
from agents.v4.hypergraph_agent import HypergraphAgent
from agents.v4.consensus import Consensus
from l0_pipeline import load_test_edges


GRID = [
    {"weight": w, "min_channels": n, "min_mass": m, "ratio_gate": r,
     "base_margin_gate": b}
    for w in (0.05, 0.10, 0.15, 0.20, 0.25)
    for n in (1, 2)
    for m in (0.20, 0.30)
    for r in (0.60, 0.80)
    for b in (0.15, 0.30, 1.0)
]


def _load_cache(album_ids):
    refs = load_test_edges(set(album_ids))
    retriever = Retriever(settings.OUTPUTS_DIR / "phase3" / "memory")
    cache = {}
    for key in refs:
        cache[key] = retriever.fetch(key[0], *key[1])
    return refs, cache


def _predict(cache, config=None, control=None):
    agent, consensus = HypergraphAgent(), Consensus()
    preds, traces = {}, {}
    for key, raw in cache.items():
        pkg = dict(raw)
        if control == "duplicate":
            edges = list((pkg.get("hypergraph_view") or {}).get("selected_hyperedges") or [])
            if edges:
                pkg["hypergraph_view"] = {**pkg["hypergraph_view"], "selected_hyperedges": edges + edges}
        elif control == "shuffle_distributions":
            edges = list((pkg.get("hypergraph_view") or {}).get("selected_hyperedges") or [])
            distributions = [((e.get("target_evidence") or {}).get("distribution") or {}) for e in edges]
            if len(distributions) > 1:
                distributions = distributions[1:] + distributions[:1]
                shuffled = []
                for edge, dist in zip(edges, distributions):
                    target = dict(edge.get("target_evidence") or {})
                    target["distribution"] = dist
                    shuffled.append({**edge, "target_evidence": target})
                pkg["hypergraph_view"] = {**pkg["hypergraph_view"], "selected_hyperedges": shuffled}
        if config:
            pkg.update({"goh_correction_mode": config.get("mode", "gpcc"), "gpcc_weight": config["weight"],
                        "gpcc_min_channels": config["min_channels"],
                        "gpcc_min_mass": config["min_mass"],
                        "gpcc_ratio_gate": config["ratio_gate"],
                        "gpcc_base_margin_gate": config.get("base_margin_gate", 1.0),
                        "gpcc_margin_gate": 0.0})
        if not pkg.get("evidence"):
            preds[key] = {"pred": None}
            continue
        out = agent.evaluate(pkg)
        fused = consensus.fuse([out])
        preds[key] = fused
        traces[key] = out.get("trace", {}).get("correction")
        candidates = {int(x) for x in (raw.get("evidence", {}).get("distribution") or {})}
        if fused.get("pred") is not None and int(fused["pred"]) not in candidates:
            raise AssertionError(f"GPCC generated out-of-candidate label for {key}")
    return preds, traces


def score(preds, refs, base=None):
    total = correct = fix = broken = changed = 0
    for key, row in refs.items():
        pred = preds.get(key, {}).get("pred")
        before = base.get(key, {}).get("pred") if base is not None else None
        changed += int(base is not None and pred != before)
        for gt in row.get("edges", []):
            if not isinstance(gt, int):
                continue
            total += 1
            correct += int(pred == gt)
            if base is not None:
                fix += int(before != gt and pred == gt)
                broken += int(before == gt and pred != gt)
    return {"accuracy": 100 * correct / total if total else 0.0,
            "correct": correct, "total": total, "changed_pairs": changed,
            "fix_edges": fix, "break_edges": broken,
            "precision": fix / (fix + broken) if fix + broken else 0.0}


def main(validation_only=False):
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    val_refs, val_cache = _load_cache(splits["val"])
    val_base, _ = _predict(val_cache)
    catalog = []
    for config in GRID:
        pred, traces = _predict(val_cache, config)
        met = score(pred, val_refs, val_base)
        applied = sum(bool(t and t.get("applied")) for t in traces.values())
        catalog.append({**config, **met, "applied_pairs": applied})
    selected = max(catalog, key=lambda x: (x["accuracy"], x["precision"], -x["changed_pairs"], -x["weight"]))
    frozen = {k: selected[k] for k in ("weight", "min_channels", "min_mass", "ratio_gate", "base_margin_gate")}
    summary = {
        "protocol": "fixed PIPA album split; validation-only GPCC diagnostic",
        "method": "GoH Provenance-Conflict Constraint",
        "grid": GRID,
        "validation_catalog": catalog,
        "selected": frozen,
        "validation_selected_result": {k: selected[k] for k in ("accuracy", "correct", "total", "changed_pairs", "fix_edges", "break_edges", "precision", "applied_pairs")},
        "candidate_closed": True,
    }
    if validation_only:
        out = settings.ensure_outputs("phase10")
        (out / "gpcc_validation_diagnostic.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary["validation_selected_result"] | {"selected": frozen}, ensure_ascii=False, indent=2))
        return summary
    test_refs, test_cache = _load_cache(splits["test"])
    test_base, _ = _predict(test_cache)
    test_pred, test_trace = _predict(test_cache, frozen)
    test_result = score(test_pred, test_refs, test_base)
    duplicate_pred, _ = _predict(test_cache, frozen, "duplicate")
    shuffled_pred, _ = _predict(test_cache, frozen, "shuffle_distributions")
    duplicate = score(duplicate_pred, test_refs, test_base)
    shuffled = score(shuffled_pred, test_refs, test_base)
    summary = {
        **summary,
        "protocol": "fixed PIPA album split; validation-selected GPCC; one frozen test config",
        "test_base": score(test_base, test_refs),
        "test": test_result,
        "delta_pt": test_result["accuracy"] - score(test_base, test_refs)["accuracy"],
        "controls": {"duplicate_hyperedges": duplicate,
                     "shuffled_evidence_distributions": shuffled},
        "trace_summary": {"pairs_with_trace": len(test_trace),
                          "applied_pairs": sum(bool(t and t.get("applied")) for t in test_trace.values())},
        "candidate_closed": True,
    }
    out = settings.ensure_outputs("phase10")
    (out / "gpcc_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-only", action="store_true")
    main(validation_only=parser.parse_args().validation_only)
