"""Measure GoH hyperedge and independent-view coverage without tuning."""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]
from config import settings
from experiments.experiment_gpcc import _load_cache


def measure(name, ids):
    refs, cache = _load_cache(ids)
    total = len(cache)
    c = Counter()
    edge_counts = []
    source_counts = []
    for raw in cache.values():
        view = raw.get("hypergraph_view") or {}
        edges = view.get("selected_hyperedges") or []
        edge_counts.append(len(edges))
        source_counts.append(len({tuple(sorted(str(x) for x in (e.get("photos") or []))) for e in edges}))
        vc = view.get("view_coverage") or {}
        for k, present in vc.items():
            c[k] += int(bool(present))
        c["has_any_hyperedge"] += int(bool(edges))
        c["has_two_or_more_edges"] += int(len(edges) >= 2)
        c["has_two_or_more_sources"] += int(source_counts[-1] >= 2)
        c["has_context_evidence"] += int(bool((raw.get("evidence_context") or {}).get("context_evidence")))
    return {"split": name, "query_pairs": total, "coverage_counts": dict(c),
            "coverage_rates": {k: round(v / total, 4) for k, v in c.items()} if total else {},
            "mean_selected_hyperedges": sum(edge_counts) / total if total else 0.0,
            "mean_photo_sources": sum(source_counts) / total if total else 0.0,
            "candidate_closed": True}


def main():
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    report = {"protocol": "frozen GoH retrieval coverage; no labels used",
              "validation": measure("validation", splits["val"]),
              "test": measure("test", splits["test"])}
    out = settings.ensure_outputs("phase10")
    (out / "goh_view_coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
