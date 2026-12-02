"""Isolated validation-selected label-agnostic GoH source experiment."""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(Path(__file__).parent)]
from config import settings
from models import invariant_source_constraint as isc
import experiment_related_pair_consensus as rpc
from experiment_gpcc import _load_cache


def metrics(rows):
    total = correct = fixed = broken = changed = 0
    for row in rows.values():
        old, new = row["hyper_pred"], row["invariant_pred"]
        changed += old != new
        for gt in row.get("gt") or []:
            total += 1
            correct += new == gt
            fixed += old != gt and new == gt
            broken += old == gt and new != gt
    n = fixed + broken
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / 2 ** n) if n else 1.0
    return {"accuracy": 100 * correct / total, "correct": correct, "total": total,
            "fix_edges": fixed, "break_edges": broken, "net_edges": fixed-broken,
            "changed_pairs": changed, "mcnemar_p": p,
            "attempt_precision": fixed / n if n else 0.0}


def bootstrap(rows, repeats=3000):
    albums = defaultdict(list)
    for (album, _), row in rows.items():
        albums[album].append(row)
    keys = list(albums)
    rng = random.Random(42)
    deltas = []
    for _ in range(repeats):
        net = total = 0
        for _ in keys:
            for row in albums[rng.choice(keys)]:
                for gt in row["gt"]:
                    total += 1
                    net += int(row["invariant_pred"] == gt) - int(row["hyper_pred"] == gt)
        deltas.append(100 * net / total)
    deltas.sort()
    return {"unit": "album", "repeats": repeats,
            "delta_ci95": [deltas[int(.025*repeats)], deltas[int(.975*repeats)]]}


def main():
    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    _, val_cache = _load_cache(splits["val"])
    catalog = []
    for overlap, aggregation, conflict_penalty in product((0.4, 0.7), ("arithmetic", "geometric"), (0.0, 0.25)):
        profile_cfg = {"overlap": overlap, "aggregation": aggregation, "conflict_penalty": conflict_penalty}
        profiles = {key: isc.build_profile(row["candidate_labels"],
                    ((val_cache.get(key) or {}).get("hypergraph_view") or {}).get("selected_hyperedges"), key[1], **profile_cfg)
                    for key, row in data["val"].items()}
        for alpha, stability_gate, agreement_gate, margin in product((0.25, 0.5, 0.75), (0.5, 1.0), (0.5, 0.75), (0.2, 0.5, 1.0)):
            cfg = {"alpha": alpha, "min_sources": 2, "stability_gate": stability_gate,
                   "agreement_gate": agreement_gate, "base_margin_limit": margin}
            met = metrics(isc.rerank(data["val"], profiles, **cfg))
            catalog.append({"profile_config": profile_cfg, "rerank_config": cfg, **met})
    selected = max(catalog, key=lambda x: (x["accuracy"], -x["break_edges"], -x["rerank_config"]["alpha"]))
    # Test distributions and labels are loaded only after the configuration is frozen.
    _, test_cache = _load_cache(splits["test"])
    profiles = {key: isc.build_profile(row["candidate_labels"],
                ((test_cache.get(key) or {}).get("hypergraph_view") or {}).get("selected_hyperedges"), key[1], **selected["profile_config"])
                for key, row in data["test"].items()}
    corrected = isc.rerank(data["test"], profiles, **selected["rerank_config"])
    test = metrics(corrected)
    base = metrics({k: {**r, "invariant_pred": r["hyper_pred"]} for k, r in data["test"].items()})
    deleted = metrics(isc.rerank(data["test"], {}, **selected["rerank_config"]))
    hist = defaultdict(int)
    for p in profiles.values():
        hist[p["n_sources"]] += 1
    result = {"method": "label-agnostic independent GoH source consistency",
              "protocol": {"validation_only_selection": True, "test_status": "exploratory fixed split previously inspected",
                           "candidate_closed": True, "uses_relation_semantics": False,
                           "uses_target_pair_distributions": True, "transitive_relation_assumption": False},
              "selected": selected, "test_base": base, "test": test,
              "delta_pt": test["accuracy"]-base["accuracy"], "coverage": {"source_count_hist": dict(hist),
                           "pairs_with_two_sources": sum(p["n_sources"] >= 2 for p in profiles.values())},
              "deleted_evidence_control": deleted, "album_bootstrap": bootstrap(corrected),
              "validation_catalog": catalog}
    out = settings.ensure_outputs("phase10") / "pipa_invariant_branch"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "predictions.jsonl").write_text("\n".join(json.dumps({"album": k[0], "pair": k[1],
        "hyper_pred": r["hyper_pred"], "invariant_pred": r["invariant_pred"], "gt": r["gt"],
        "profile": profiles[k]}, ensure_ascii=False) for k, r in corrected.items()), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "validation_catalog"}, indent=2))


if __name__ == "__main__":
    main()
