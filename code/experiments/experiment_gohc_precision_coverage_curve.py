"""Precision--coverage curves for candidate-closed GoHC replacement decisions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_cycle_related_union_test as union_test
import experiment_cycle_related_arbitration_val as arbitration
import experiment_related_pair_consensus as related
from experiments.experiment_gscc_validation import _setup_train_validation
from experiments.experiment_gpcc import _load_cache


def _attach(rows, split):
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    _, cache = _load_cache(splits[split])
    for key, row in rows.items():
        view = (cache.get(key) or {}).get("hypergraph_view") or {}
        row["selected_hyperedges"] = view.get("selected_hyperedges") or []


def _prepare(split, data, train):
    paths_train = chc.enumerate_cycle_paths(train, max_hops=3)
    paths_eval = chc.enumerate_cycle_paths(data, max_hops=3)
    rules, prior = chc.mine_composition_rules(train, paths_train)
    frozen = json.loads((settings.OUTPUTS_DIR / "phase10" /
                         "cycle_hyperedge_constraint.json").read_text(encoding="utf-8"))
    profiles = chc.build_cycle_profile(data, paths_eval, rules, prior,
                                       **frozen["selected"]["profile_config"])
    cycle = chc.rerank(data, profiles, **frozen["selected"]["rerank_config"])
    rel_input = related._consensus(data, retrieval_limit=4)
    rel_rows, _ = related._apply(rel_input, gamma=.20, margin_limit=.20)
    records = []
    for key, row in data.items():
        base = row.get("hyper_pred")
        c = cycle[key].get("cycle_pred")
        r = rel_rows[key].get("related_pred")
        chosen = union_test._choose(base, c, r, "exclusive_union")
        trace = cycle[key].get("cycle_trace") or {}
        structural_margin = float(trace.get("structural_margin", 0.0))
        # Related consensus has no calibrated margin in the legacy adapter;
        # use its vote mass only as a conservative tie-break signal.
        related_mass = max((rel_input[key].get("related_consensus") or {}).values(), default=0.0)
        if chosen == base:
            score = 0.0
        elif c != base and r != base and c == r:
            score = 0.5 * structural_margin + 0.5 * related_mass
        elif c != base:
            score = structural_margin
        else:
            score = related_mass
        records.append({"key": key, "base": base, "proposal": chosen,
                        "score": float(score), "gt": list(row.get("gt") or [])})
    return records


def _curve(records, thresholds):
    total = sum(len(x["gt"]) for x in records)
    curve = []
    for threshold in thresholds:
        accepted = [x for x in records if x["proposal"] != x["base"] and x["score"] >= threshold]
        fixes = breaks = 0
        for x in accepted:
            for gt in x["gt"]:
                fixes += int(x["base"] != gt and x["proposal"] == gt)
                breaks += int(x["base"] == gt and x["proposal"] != gt)
        curve.append({"threshold": float(threshold), "accepted_pairs": len(accepted),
                      "coverage": len(accepted) / len(records) if records else 0.0,
                      "fix": fixes, "break": breaks,
                      "precision": fixes / (fixes + breaks) if fixes + breaks else 0.0,
                      "net_delta_pt": 100.0 * (fixes - breaks) / total if total else 0.0})
    return curve


def main():
    data = _setup_train_validation()
    _attach(data["train"], "train")
    _attach(data["val"], "val")
    val_records = _prepare("val", data["val"], data["train"])
    # The existing test split has been inspected by prior experiments; report it
    # as a diagnostic curve, never as a tuning source.
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    _, test_cache = _load_cache(splits["test"])
    data_test = related._setup()["test"]
    _attach(data_test, "test")
    test_records = _prepare("test", data_test, {**data["train"], **data["val"]})
    thresholds = np.linspace(0.0, 1.0, 21)
    val_curve, test_curve = _curve(val_records, thresholds), _curve(test_records, thresholds)
    selected = max(val_curve, key=lambda x: (x["net_delta_pt"], x["precision"], -x["threshold"]))
    selected_test = next(x for x in test_curve if x["threshold"] == selected["threshold"])
    out = settings.ensure_outputs("phase10")
    report = {"method": "GoHC replacement precision-coverage curve",
              "protocol": {"selection": "validation only", "test_status": "diagnostic",
                           "candidate_closed": True, "target_excluded": True},
              "selected_validation": selected, "selected_test_diagnostic": selected_test,
              "validation_curve": val_curve, "test_curve": test_curve}
    (out / "gohc_precision_coverage_curve.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for curve, label, color in ((val_curve, "PIPA validation", "#2563eb"),
                                (test_curve, "PIPA test diagnostic", "#dc2626")):
        ax.plot([x["coverage"]*100 for x in curve], [x["precision"]*100 for x in curve],
                marker="o", ms=3, label=label, color=color)
    ax.axhline(70, color="#6b7280", lw=1, ls="--", label="70% precision")
    ax.set(xlabel="Replacement coverage (% of pairs)", ylabel="Correction precision (%)",
           title="GoHC precision--coverage trade-off")
    ax.grid(alpha=.25); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(out / "gohc_precision_coverage_curve.png", dpi=180)
    plt.close(fig)
    (out / "gohc_precision_coverage_curve.md").write_text(
        "# GoHC precision--coverage curve\n\n"
        f"Validation-selected threshold: `{selected['threshold']:.2f}`; "
        f"coverage `{100*selected['coverage']:.2f}%`, precision "
        f"`{100*selected['precision']:.2f}%`, net delta `{selected['net_delta_pt']:+.2f}pt`.\n\n"
        f"Test diagnostic at the frozen threshold: coverage `{100*selected_test['coverage']:.2f}%`, "
        f"precision `{100*selected_test['precision']:.2f}%`, net delta "
        f"`{selected_test['net_delta_pt']:+.2f}pt`.\n",
        encoding="utf-8")
    print(json.dumps({"selected_validation": selected,
                      "selected_test_diagnostic": selected_test}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
