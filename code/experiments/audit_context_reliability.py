"""Validation-only audit for supplemental context sources."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]
from config import settings
from experiments.experiment_gpcc import _load_cache

def audit(ids, refs):
    _, cache = _load_cache(ids); used = hit = conflict = 0
    for key, raw in cache.items():
        gt = [x for x in refs.get(key, {}).get("edges", []) if isinstance(x, int)]
        for item in ((raw.get("evidence_context") or {}).get("context_evidence") or []):
            if float(item.get("quality", 0.0)) < 0.5 or not gt: continue
            pred = int(next(iter(item.get("distribution", {}) or {-1})))
            used += 1; hit += int(pred in gt)
    return {"sources": used, "hit_rate": hit / used if used else 0.0,
            "candidate_closed": True}

def main():
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text())
    # Labels are used only for validation audit, never as prediction features.
    from experiments.experiment_gpcc import _load_cache
    val_refs, _ = _load_cache(splits["val"])
    report = {"protocol": "validation-only source reliability audit",
              "quality_gate": 0.5, "validation": audit(splits["val"], val_refs)}
    out = settings.ensure_outputs("phase10")
    (out / "context_reliability_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
