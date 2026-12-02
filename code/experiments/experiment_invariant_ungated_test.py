"""Frozen test run of the validation-selected ungated source constraint."""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(Path(__file__).parent)]

from config import settings
from models import invariant_source_constraint as isc
import experiment_related_pair_consensus as rpc
from experiment_gpcc import _load_cache
from experiment_invariant_gate_weight_val import measure


PROFILE_CONFIG = {"overlap": 0.4, "aggregation": "arithmetic", "conflict_penalty": 0.0}
RERANK_CONFIG = {"alpha": 0.4, "min_sources": 1, "stability_gate": 0.0,
                 "agreement_gate": 0.0, "base_margin_limit": 1.0}


def album_bootstrap(rows, repeats=3000):
    albums = defaultdict(list)
    for (album, _), row in rows.items():
        albums[album].append(row)
    keys = list(albums)
    rng = random.Random(settings.SEED)
    deltas = []
    for _ in range(repeats):
        net = total = 0
        for _ in keys:
            for row in albums[rng.choice(keys)]:
                for gt in row.get("gt") or []:
                    total += 1
                    net += int(row["invariant_pred"] == gt) - int(row["hyper_pred"] == gt)
        deltas.append(100.0 * net / total)
    deltas.sort()
    return [deltas[int(0.025 * repeats)], deltas[int(0.975 * repeats)]]


def exact_mcnemar(fixed, broken):
    n = fixed + broken
    if not n:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / (2 ** n))


def main():
    validation_artifact = settings.OUTPUTS_DIR / "phase10" / "invariant_gate_weight_val.json"
    validation = json.loads(validation_artifact.read_text(encoding="utf-8"))
    selected = validation["best_by_regime"]["single_source_diagnostic"]
    assert float(selected["alpha"]) == RERANK_CONFIG["alpha"]
    assert int(selected["min_sources"]) == RERANK_CONFIG["min_sources"]

    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    _, cache = _load_cache(splits["test"])
    profiles = {
        key: isc.build_profile(
            row["candidate_labels"],
            ((cache.get(key) or {}).get("hypergraph_view") or {}).get("selected_hyperedges"),
            key[1],
            **PROFILE_CONFIG,
        )
        for key, row in data["test"].items()
    }
    corrected = isc.rerank(data["test"], profiles, **RERANK_CONFIG)
    base = measure(isc.rerank(data["test"], {}, alpha=0.0))
    test = measure(corrected)
    report = {
        "method": "ungated direct target-pair source reranking",
        "selection": "alpha and all settings frozen from validation before this run",
        "interpretation": "single-source direct evidence; not higher-order consensus",
        "profile_config": PROFILE_CONFIG,
        "rerank_config": RERANK_CONFIG,
        "baseline": base,
        "test": test,
        "delta_pt": test["accuracy"] - base["accuracy"],
        "attempt_precision": test["fix_edges"] / max(1, test["fix_edges"] + test["break_edges"]),
        "mcnemar_exact_p": exact_mcnemar(test["fix_edges"], test["break_edges"]),
        "album_bootstrap_delta_ci95": album_bootstrap(corrected),
        "coverage": {
            "query_pairs": len(profiles),
            "pairs_with_evidence": sum(p["n_sources"] >= 1 for p in profiles.values()),
            "pairs_with_two_sources": sum(p["n_sources"] >= 2 for p in profiles.values()),
        },
    }
    out = settings.ensure_outputs("phase10") / "invariant_ungated_test"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "predictions.jsonl").write_text("\n".join(
        json.dumps({"album": key[0], "pair": list(key[1]), "gt": row.get("gt"),
                    "hyper_pred": row.get("hyper_pred"), "invariant_pred": row.get("invariant_pred"),
                    "applied": row.get("invariant_applied"), "profile": profiles[key]}, ensure_ascii=False)
        for key, row in corrected.items()
    ), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
