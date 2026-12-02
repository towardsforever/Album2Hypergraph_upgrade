"""GoHC: validation-selected contextual correction on a frozen PIPA split."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]
from config import settings
from experiments.experiment_gpcc import _load_cache, _predict, score


GRID = [
    {"weight": w, "margin": m, "stability": s, "groups": g}
    for w, m, s, g in ((0.03, 0.10, 0.50, 1), (0.06, 0.15, 0.50, 1),
                       (0.10, 0.15, 0.70, 1), (0.10, 0.15, 0.70, 2),
                       (0.15, 0.25, 0.70, 1), (0.15, 0.25, 0.90, 2))
]


def run(split_ids, config=None):
    refs, cache = _load_cache(split_ids)
    base, _ = _predict(cache)
    cfg = config or {}
    if cfg:
        cfg = {"mode": "gohc", "weight": cfg["weight"],
               "base_margin_gate": cfg["margin"],
               "stability_gate": cfg["stability"],
               "min_groups": cfg["groups"], "min_channels": 1,
               "min_mass": 0.20, "ratio_gate": 0.60}
    pred, traces = _predict(cache, cfg or None)
    result = score(pred, refs, base)
    result["applied_pairs"] = sum(bool(t and t.get("applied")) for t in traces.values())
    return refs, base, pred, traces, result


def main():
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    val_refs, val_base, _, _, _ = run(splits["val"])
    catalog = []
    for cfg in GRID:
        _, _, _, _, result = run(splits["val"], cfg)
        catalog.append({**cfg, **result})
    selected = max(catalog, key=lambda x: (x["accuracy"], x["precision"], -x["changed_pairs"]))
    _, test_base, _, _, base_result = run(splits["test"])
    _, _, test_pred, test_traces, test_result = run(splits["test"], selected)
    summary = {"protocol": "GoHC contextual evidence; validation selected, test frozen",
               "selected": selected, "validation_catalog": catalog,
               "test_base": base_result, "test": test_result,
               "delta_pt": test_result["accuracy"] - base_result["accuracy"],
               "trace_summary": {"applied_pairs": sum(bool(t and t.get("applied")) for t in test_traces.values())},
               "candidate_closed": True}
    out = settings.ensure_outputs("phase10")
    (out / "gohc_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("selected", "test_base", "test", "delta_pt", "trace_summary")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
