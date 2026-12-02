"""Error-driven GPCC diagnosis; does not tune or modify model outputs."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if path not in sys.path:
        sys.path.insert(0, path)

from config import settings
from experiments.experiment_gpcc import _load_cache, _predict


def diagnose(split_name, split_ids, config=None):
    refs, cache = _load_cache(split_ids)
    base, _ = _predict(cache)
    corrected, traces = _predict(cache, config or {
        "weight": 0.25, "min_channels": 1, "min_mass": 0.20,
        "ratio_gate": 0.60,
    })
    counts = Counter()
    disagreement = Counter()
    source_counts = []
    for key, trace in traces.items():
        if not trace:
            continue
        counts["traced_pairs"] += 1
        profile = trace.get("profile") or {}
        features = profile.get("features") or {}
        scores = profile.get("scores") or {}
        base_pred = base.get(key, {}).get("pred")
        final_pred = corrected.get(key, {}).get("pred")
        structural_pred = max(scores, key=scores.get) if scores else None
        source_counts.append(features.get("n_unique_sources", 0))
        counts["multi_source_pairs"] += int(features.get("n_unique_sources", 0) >= 2)
        counts["applied_pairs"] += int(bool(trace.get("applied")))
        counts["structural_disagreement"] += int(structural_pred != base_pred)
        if trace.get("applied") and structural_pred != base_pred:
            counts["applied_disagreement"] += 1
            gt = [x for x in refs.get(key, {}).get("edges", []) if isinstance(x, int)]
            structural_hit = bool(gt) and structural_pred in gt
            base_hit = bool(gt) and base_pred in gt
            disagreement["structural_hit"] += int(structural_hit)
            disagreement["base_hit"] += int(base_hit)
            disagreement["structural_majority_hit"] += int(bool(gt) and gt.count(structural_pred) > len(gt) / 2)
        counts["final_changes"] += int(final_pred != base_pred)
        if final_pred != base_pred:
            gt = [x for x in refs.get(key, {}).get("edges", []) if isinstance(x, int)]
            disagreement["final_fixes"] += int(bool(gt) and final_pred in gt and base_pred not in gt)
            disagreement["final_breaks"] += int(bool(gt) and base_pred in gt and final_pred not in gt)
    return {
        "split": split_name,
        "config": config,
        "counts": dict(counts),
        "applied_disagreement_outcomes": dict(disagreement),
        "mean_unique_sources": sum(source_counts) / len(source_counts) if source_counts else 0.0,
        "candidate_closed": True,
        "interpretation": (
            "GPCC is evidence-connected but not decision-effective when structural "
            "disagreements are rare or incorrect; do not promote without positive fixes."
        ),
    }


def main():
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    report = {
        "protocol": "fixed PIPA split; diagnostic only; no test-driven selection",
        "validation": diagnose("validation", splits["val"]),
        "test": diagnose("test", splits["test"]),
    }
    out = settings.ensure_outputs("phase10")
    (out / "gpcc_diagnosis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# GPCC decision diagnosis", "", "This report measures decision effect, not trigger count.", ""]
    for name in ("validation", "test"):
        row = report[name]
        lines.append(f"## {name}")
        lines.append("```json")
        lines.append(json.dumps({"counts": row["counts"], "outcomes": row["applied_disagreement_outcomes"], "mean_unique_sources": row["mean_unique_sources"]}, ensure_ascii=False, indent=2))
        lines.append("```")
    lines += ["", "Promotion rule: require positive fixes on validation and no structural-disagreement signal with systematically lower hit rate than the base."]
    (out / "gpcc_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
