"""One frozen test audit of the validation-selected cycle/related union."""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
from models import gohc
import experiment_related_pair_consensus as rpc
from experiment_cycle_related_arbitration_val import _choose, _metrics
from experiment_cycle_hyperedge_constraint import _bootstrap
from experiments.experiment_gpcc import _load_cache


def main():
    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    for split in ("train", "test"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            view = (cache.get(key) or {}).get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []

    train_paths = chc.enumerate_cycle_paths(data["train"], max_hops=3)
    test_paths = chc.enumerate_cycle_paths(data["test"], max_hops=3)
    rules, prior = chc.mine_composition_rules(data["train"], train_paths)
    frozen = json.loads((settings.OUTPUTS_DIR / "phase10" /
                         "cycle_hyperedge_constraint.json").read_text(encoding="utf-8"))
    profiles = gohc.generate(
        data["test"], test_paths, rules, prior,
        **frozen["selected"]["profile_config"])
    cycle_rows = chc.rerank(
        data["test"], profiles, **frozen["selected"]["rerank_config"])
    # Related evidence is now computed and stored by GoHC.  The legacy
    # consensus branch below remains only as an explicit comparison branch.
    related_input = {
        key: {**row, "related_consensus":
              (profiles.get(key, {}).get("related_evidence") or {}).get("scores", {}),
              "related_count":
              (profiles.get(key, {}).get("related_evidence") or {}).get("related_count", 0)}
        for key, row in data["test"].items()
    }
    related_rows, _ = rpc._apply(related_input, gamma=0.20, margin_limit=0.20)

    union = {}
    cycle_predictions = {}
    related_predictions = {}
    overlap = {"both_change": 0, "agree_change": 0, "conflict": 0,
               "cycle_only": 0, "related_only": 0}
    for key, row in data["test"].items():
        base = row.get("hyper_pred")
        cycle = cycle_rows[key].get("cycle_pred")
        related = related_rows[key].get("related_pred")
        cycle_predictions[key] = cycle
        related_predictions[key] = related
        c_change, r_change = cycle != base, related != base
        overlap["both_change"] += int(c_change and r_change)
        overlap["agree_change"] += int(c_change and r_change and cycle == related)
        overlap["conflict"] += int(c_change and r_change and cycle != related)
        overlap["cycle_only"] += int(c_change and not r_change)
        overlap["related_only"] += int(r_change and not c_change)
        union[key] = _choose(base, cycle, related, "exclusive_union")

    cycle_metrics = _metrics(data["test"], cycle_predictions)
    related_metrics = _metrics(data["test"], related_predictions)
    metrics = _metrics(data["test"], union)
    corrected = {
        key: {**row, "cycle_pred": union[key]}
        for key, row in data["test"].items()
    }
    metrics.update(_bootstrap(data["test"], corrected))
    # Persist aligned per-instance predictions so parity checks and paired
    # significance tests use the exact same test observations.
    instance_predictions = []
    for key, row in data["test"].items():
        album, pair = str(key[0]), [str(x) for x in key[1]]
        for instance_index, gt in enumerate(row.get("gt") or []):
            if not isinstance(gt, int):
                continue
            instance_predictions.append({
                "album": album,
                "pair": pair,
                "instance_index": instance_index,
                "gt": gt,
                "album_top3_pooling": row.get("base_pred"),
                "goh": row.get("hyper_pred"),
                "path_gohc": cycle_predictions[key],
                "related_pair": related_predictions[key],
                "full_gohc_union": union[key],
                "goh_margin": row.get("hyper_margin"),
            })
    report = {
        "method": "frozen no-conflict union of cycle/hyperedge and related-pair evidence",
        "protocol": "strategy fixed from validation; one exploratory test audit",
        "test_caveat": "PIPA test has been inspected by earlier experiments; not an unbiased final estimate",
        "candidate_closed": True,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "parameters": {
            "cycle": "stored frozen configuration",
            "related": {"retrieval_limit": 4, "gamma": 0.20,
                        "margin_limit": 0.20},
            "arbitration": "accept either branch unless both change to different labels",
        },
        "overlap": overlap,
        "branches": {"cycle_hyperedge": cycle_metrics,
                     "related_pair": related_metrics},
        "increment_over_cycle": {
            "accuracy_pt": metrics["accuracy"] - cycle_metrics["accuracy"],
            "net_edges": metrics["net"] - cycle_metrics["net"],
            "additional_changed_pairs": (
                metrics["changed_pairs"] - cycle_metrics["changed_pairs"]),
        },
        "test": metrics,
        "instance_predictions": instance_predictions,
    }
    try:
        import sklearn
        report["environment"]["scikit_learn"] = sklearn.__version__
    except Exception:
        report["environment"]["scikit_learn"] = "unavailable"
    out = settings.ensure_outputs("phase10")
    (out / "cycle_related_union_test.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
