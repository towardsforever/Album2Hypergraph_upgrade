"""Phase 10: balance sweep for hypergraph contribution.

This experiment searches for a mix/gate configuration that transfers more
decision weight from the top-k album evidence to the hypergraph branch
without hurting the global edge accuracy.

It compares two memory roots:
  - album memory (current conservative baseline)
  - hypergraph memory (candidate-coupled memory stack)

For each memory root it evaluates:
  - fixed mix on gated pairs
  - adaptive mix on gated pairs

The output is a compact JSON report plus a markdown shortlist of the best
configurations on the validation split.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from l0_pipeline import build_pipeline, edge_acc, load_test_edges, predict_pairs

ALBUM_MEMORY = settings.OUTPUTS_DIR / "phase3" / "memory"
HYPER_MEMORY = settings.OUTPUTS_DIR / "phase3_goh_top3" / "memory"

GATE_PRESETS = {
    "balanced": {
        "selected_min": 2,
        "evidence_min": 2,
        "cross_conf_max": 0.80,
        "consistency_max": 0.70,
    },
    "strict": {
        "selected_min": 3,
        "evidence_min": 3,
        "cross_conf_max": 0.75,
        "consistency_max": 0.65,
    },
    "hard": {
        "selected_min": 3,
        "evidence_min": 3,
        "cross_conf_max": 0.70,
        "consistency_max": 0.60,
    },
}


def _canon_pair(pair):
    return tuple(sorted(str(x) for x in pair))


def _pair_shift_stats(base_preds, current_preds, split_pairs):
    fix = break_ = changed_pairs = 0
    for pk, rec in split_pairs.items():
        base_pred = base_preds.get(pk, {}).get("pred")
        cur_pred = current_preds.get(pk, {}).get("pred")
        if base_pred != cur_pred:
            changed_pairs += 1
        for gt in rec["edges"]:
            if not isinstance(gt, int):
                continue
            b_ok = base_pred == gt
            c_ok = cur_pred == gt
            fix += int((not b_ok) and c_ok)
            break_ += int(b_ok and (not c_ok))
    return {
        "fix_edges": fix,
        "break_edges": break_,
        "net_edges": fix - break_,
        "changed_pairs": changed_pairs,
    }


def _build_gate_transform(mode, mix, preset, state):
    def _transform(pkg):
        ev = pkg.get("evidence") or {}
        hv = pkg.get("hypergraph_view") or {}
        ctx = pkg.get("evidence_context") or {}
        hyperedges = pkg.get("hyperedges") or []
        evidence_hyperedges = [
            he for he in hyperedges
            if he.get("type") == "evidence" and int(he.get("order", 0)) >= 3
        ]
        conflict_hyperedges = [
            he for he in hyperedges
            if he.get("type") == "conflict" or he.get("target_conflict")
        ]
        conflict_docs = len(ctx.get("pair_conflicts") or []) + len(
            ctx.get("pair_negative_violations") or []
        )
        selected_count = int(hv.get("selected_count", 0))
        cross_conf = float(ev.get("cross_conf", 1.0))
        consistency = float(ev.get("consistency", 0.0))

        gate = (
            len(evidence_hyperedges) >= preset["evidence_min"]
            and selected_count >= preset["selected_min"]
            and (
                conflict_docs > 0
                or len(conflict_hyperedges) > 0
                or cross_conf <= preset["cross_conf_max"]
                or consistency <= preset["consistency_max"]
            )
        )

        applied_mix = 0.0
        strength = 0.0
        if gate:
            if mode == "fixed":
                applied_mix = float(mix)
                strength = 1.0
            elif mode == "adaptive":
                structure = min(1.0, len(evidence_hyperedges) / max(1.0, preset["evidence_min"] + 1))
                selected = min(1.0, selected_count / max(1.0, preset["selected_min"] + 1))
                uncertainty = max(0.0, 1.0 - cross_conf)
                inconsistency = max(0.0, 1.0 - consistency)
                conflict = 1.0 if (conflict_docs > 0 or conflict_hyperedges) else 0.0
                strength = max(
                    0.0,
                    min(
                        1.0,
                        0.30 * structure
                        + 0.25 * selected
                        + 0.20 * uncertainty
                        + 0.20 * inconsistency
                        + 0.05 * conflict,
                    ),
                )
                applied_mix = float(mix) * strength
            else:
                raise ValueError(f"unknown mode: {mode}")

        pkg["_sweep_gate"] = gate
        pkg["_sweep_strength"] = strength
        pkg["hyperedge_mix"] = applied_mix
        if gate:
            state["hits"].add((str(pkg.get("album")), _canon_pair(pkg.get("pair", ()))))
            state["strengths"].append(strength if mode == "adaptive" else 1.0)
            state["mixes"].append(applied_mix)
        return pkg

    return _transform


def _evaluate_config(retriever, agents, consensus, pairs, config, base_preds):
    state = {"hits": set(), "strengths": [], "mixes": []}
    transform = _build_gate_transform(
        config["mode"], config["mix"], config["gate"], state
    )
    preds = predict_pairs(
        retriever, agents, consensus, pairs.keys(), pkg_transform=transform
    )
    res = edge_acc(preds, pairs)
    target_pairs = {pk: pairs[pk] for pk in state["hits"] if pk in pairs}
    target_res = edge_acc(preds, target_pairs) if target_pairs else {
        "n_edges": 0,
        "l0": 0.0,
        "mllm_top1": 0.0,
    }
    shift = _pair_shift_stats(base_preds, preds, pairs)
    gate_rate = len(state["hits"]) / len(pairs) if pairs else 0.0
    avg_strength = mean(state["strengths"]) if state["strengths"] else 0.0
    avg_mix = mean(state["mixes"]) if state["mixes"] else 0.0
    return {
        "config": config,
        "result": res,
        "target_result": target_res,
        "shift": shift,
        "gate_rate": gate_rate,
        "avg_strength": avg_strength,
        "avg_mix": avg_mix,
        "n_target_pairs": len(state["hits"]),
    }


def _memory_roots(selection):
    roots = {
        "album": ALBUM_MEMORY,
        "hypergraph": HYPER_MEMORY,
    }
    if selection == "all":
        return roots
    if selection not in roots:
        raise ValueError(f"unknown memory selection: {selection}")
    return {selection: roots[selection]}


def _format_row(item):
    cfg = item["config"]
    gate = cfg["gate"]
    res = item["result"]
    targ = item["target_result"]
    return (
        f"| {cfg['memory']} | {cfg['mode']} | {cfg['mix']:.2f} | "
        f"{cfg['gate_name']} | {res['l0']:.2f} | {res['mllm_top1']:.2f} | "
        f"{targ['l0']:.2f} | {item['gate_rate']*100:.1f}% | "
        f"{item['avg_mix']:.3f} | {item['shift']['net_edges']} |"
    )


def main(memory="all", mixes="0.03,0.06,0.10,0.15", limit_test=True):
    t0 = time.time()
    out = settings.ensure_outputs("phase10")
    with (settings.CONFIG_DIR / "splits.json").open(encoding="utf-8") as f:
        splits = json.load(f)

    mix_grid = [float(x) for x in mixes.split(",") if x.strip()]
    roots = _memory_roots(memory)
    val_pairs = load_test_edges(set(splits["val"]))
    test_pairs = load_test_edges(set(splits["test"]))

    baseline = {}
    pipelines = {}
    for name, root in roots.items():
        retriever, agents, consensus = build_pipeline(root)
        pipelines[name] = (retriever, agents, consensus)
        base_val = predict_pairs(retriever, agents, consensus, val_pairs.keys())
        base_test = predict_pairs(retriever, agents, consensus, test_pairs.keys())
        baseline[name] = {
            "val": edge_acc(base_val, val_pairs),
            "test": edge_acc(base_test, test_pairs),
            "val_preds": base_val,
            "test_preds": base_test,
        }

    configs = []
    for memory_name in roots:
        for gate_name, gate in GATE_PRESETS.items():
            for mode in ("fixed", "adaptive"):
                for mix in mix_grid:
                    configs.append(
                        {
                            "memory": memory_name,
                            "gate_name": gate_name,
                            "gate": dict(gate),
                            "mode": mode,
                            "mix": mix,
                        }
                    )

    rows = []
    for cfg in configs:
        retriever, agents, consensus = pipelines[cfg["memory"]]
        val_item = _evaluate_config(
            retriever, agents, consensus, val_pairs, cfg, baseline[cfg["memory"]]["val_preds"]
        )
        val_item["baseline"] = baseline[cfg["memory"]]["val"]
        val_item["baseline_delta"] = {
            "l0": round(val_item["result"]["l0"] - baseline[cfg["memory"]]["val"]["l0"], 4),
            "mllm_top1": round(val_item["result"]["mllm_top1"] - baseline[cfg["memory"]]["val"]["mllm_top1"], 4),
        }
        rows.append(val_item)

    rows.sort(
        key=lambda row: (
            row["result"]["l0"],
            row["target_result"]["l0"],
            row["shift"]["net_edges"],
            -row["shift"]["break_edges"],
        ),
        reverse=True,
    )
    best = rows[0] if rows else None

    test_best = None
    if best is not None and limit_test:
        retriever, agents, consensus = pipelines[best["config"]["memory"]]
        test_item = _evaluate_config(
            retriever, agents, consensus, test_pairs, best["config"], baseline[best["config"]["memory"]]["test_preds"]
        )
        test_item["baseline"] = baseline[best["config"]["memory"]]["test"]
        test_item["baseline_delta"] = {
            "l0": round(test_item["result"]["l0"] - baseline[best["config"]["memory"]]["test"]["l0"], 4),
            "mllm_top1": round(test_item["result"]["mllm_top1"] - baseline[best["config"]["memory"]]["test"]["mllm_top1"], 4),
        }
        test_best = test_item

    summary = {
        "baseline": {
            name: {
                "val": baseline[name]["val"],
                "test": baseline[name]["test"],
            }
            for name in roots
        },
        "top_configs": rows[:10],
        "best_val": best,
        "best_test": test_best,
        "runtime_sec": round(time.time() - t0, 1),
        "mix_grid": mix_grid,
        "gate_presets": GATE_PRESETS,
    }

    json_path = out / "hypergraph_balance_sweep.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_path = out / "hypergraph_balance_sweep.md"
    lines = [
        "# Hypergraph balance sweep",
        "",
        f"Runtime: {summary['runtime_sec']}s",
        "",
        "## Baselines",
    ]
    for name in roots:
        lines.append(
            f"- {name}: val {baseline[name]['val']['l0']:.2f}% / test {baseline[name]['test']['l0']:.2f}%"
        )
    lines.extend([
        "",
        "## Top configs",
        "",
        "| memory | mode | mix | gate | val acc | val top1 | val target | gate rate | avg mix | net edges |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows[:10]:
        lines.append(_format_row(row))
    if best is not None:
        lines.extend([
            "",
            "## Best validation config",
            json.dumps(best, ensure_ascii=False, indent=2),
        ])
    if test_best is not None:
        lines.extend([
            "",
            "## Best test config",
            json.dumps(test_best, ensure_ascii=False, indent=2),
        ])
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    if best is not None:
        cfg = best["config"]
        print(
            f"best val: {cfg['memory']} {cfg['mode']} mix={cfg['mix']:.2f} "
            f"gate={cfg['gate_name']} acc={best['result']['l0']:.2f}% "
            f"target={best['target_result']['l0']:.2f}% "
            f"delta={best['baseline_delta']['l0']:+.2f}pt"
        )
    if test_best is not None:
        cfg = test_best["config"]
        print(
            f"best test: {cfg['memory']} {cfg['mode']} mix={cfg['mix']:.2f} "
            f"gate={cfg['gate_name']} acc={test_best['result']['l0']:.2f}% "
            f"target={test_best['target_result']['l0']:.2f}% "
            f"delta={test_best['baseline_delta']['l0']:+.2f}pt"
        )
    return summary


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--memory",
        default="all",
        choices=("all", "album", "hypergraph"),
        help="which memory roots to evaluate",
    )
    parser.add_argument(
        "--mixes",
        default="0.03,0.06,0.10,0.15",
        help="comma-separated mix values",
    )
    parser.add_argument(
        "--no-test",
        action="store_true",
        help="skip the final test evaluation of the best validation config",
    )
    args = parser.parse_args()
    main(memory=args.memory, mixes=args.mixes, limit_test=not args.no_test)
