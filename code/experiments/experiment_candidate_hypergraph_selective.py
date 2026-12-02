"""Phase 10: selective candidate-coupled hypergraph correction.

The direct candidate-coupled hypergraph path is useful, but applying it to
every pair can hide whether the correction signal is actually risk-aware.
This experiment keeps the inference rule fixed and learns only a transparent
pair-level gate on the validation albums:

    album top-k aggregation
    -> risk-aware gate
    -> candidate-coupled hypergraph inference on selected pairs

The gate never uses ground-truth labels at inference time.  Validation labels
are used only to choose one rule from a small, pre-declared family; the chosen
rule is then frozen before the test report is computed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "Album2Hypergraph_v2" / "experiments"
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import experiment_candidate_hypergraph_reliability as ch
from config import settings
from graph.evidence_filter import aggregate_pair
from l0_pipeline import load_test_edges

EPS = 1e-9


def _normalise(values):
    total = float(sum(values.values()))
    if total <= 0:
        return {}
    return {int(k): float(v) / total for k, v in values.items()}


def _margin(values):
    ranked = sorted(values.values(), reverse=True)
    if not ranked:
        return 0.0
    if len(ranked) == 1:
        return float(ranked[0])
    return float(ranked[0] - ranked[1])


def _entropy(values):
    total = float(sum(values.values()))
    if total <= 0:
        return 0.0
    result = 0.0
    for value in values.values():
        p = float(value) / total
        if p > 0:
            result -= p * math.log(p + EPS)
    return result / math.log(ch.NC)


def _label_from_dist(values):
    if not values:
        return None
    return max(values.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def _pair_trace(data, rho, pair_records, split_pairs, mode="top3"):
    """Return predictions plus inference-time structural diagnostics."""
    nodes = data["nodes"]
    rows = {}
    for key, split_rec in split_pairs.items():
        aid, pair = str(key[0]), tuple(key[1])
        records = pair_records.get((aid, pair), [])
        album_agg = aggregate_pair(records, mode=mode)
        base_dist = {}
        if album_agg:
            base_dist = {
                int(label): float(score)
                for label, score in (album_agg.get("distribution") or {}).items()
            }
        base_norm = _normalise(base_dist)

        hyper_dist = Counter()
        used_nodes = 0
        used_mass = 0.0
        node_ids = data["by_album_pair"].get((aid, pair), [])
        for node_id in node_ids:
            node = nodes[node_id]
            reliability = float(rho.get(node_id, 0.0))
            if reliability <= 0:
                continue
            hyper_dist[node.label] += node.q * reliability
            used_nodes += 1
            used_mass += node.q * reliability
        hyper_norm = _normalise(hyper_dist)

        photos = {nodes[i].photo for i in node_ids}
        top1_labels = {
            nodes[i].label for i in node_ids if nodes[i].rank == 0
        }
        by_label = Counter(nodes[i].label for i in node_ids)
        same_label_max = max(by_label.values(), default=0)
        incident_orders = []
        for node_id in node_ids:
            node = nodes[node_id]
            triads = data["_index"]["triad_edges"].get(
                (node.album, node.photo, node.pair), []
            )
            incident_orders.extend(len(group) for group in triads if len(group) >= 3)

        base_pred = _label_from_dist(base_norm)
        hyper_pred = _label_from_dist(hyper_norm)
        rows[(aid, pair)] = {
            "key": [aid, list(pair)],
            "gt": [
                gt for gt in split_rec["edges"] if isinstance(gt, int)
            ],
            "base_pred": base_pred,
            "hyper_pred": hyper_pred,
            "base_scores": base_norm,
            "hyper_scores": hyper_norm,
            "candidate_labels": sorted(
                set(base_norm) | set(hyper_norm)
            ),
            "base_top": max(base_norm.values(), default=0.0),
            "hyper_top": max(hyper_norm.values(), default=0.0),
            "base_margin": _margin(base_norm),
            "hyper_margin": _margin(hyper_norm),
            "base_entropy": _entropy(base_dist),
            "hyper_entropy": _entropy(hyper_dist),
            "n_photos": len(photos),
            "n_nodes": len(node_ids),
            "used_nodes": used_nodes,
            "used_mass": used_mass,
            "n_top1_labels": len(top1_labels),
            "same_label_max": same_label_max,
            "n_triads": len(incident_orders),
            "max_triad_order": max(incident_orders, default=0),
            "disagree": bool(
                base_pred is not None
                and hyper_pred is not None
                and base_pred != hyper_pred
            ),
        }
    return rows


def _accuracy(rows, pred_key):
    correct = total = 0
    for row in rows.values():
        for gt in row["gt"]:
            total += 1
            correct += int(row[pred_key] == gt)
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "correct": correct,
        "total": total,
    }


def _apply_gate(rows, gate):
    out = {}
    for key, row in rows.items():
        use_hyper = bool(gate(row))
        pred = row["hyper_pred"] if use_hyper else row["base_pred"]
        out[key] = {
            **row,
            "use_hyper": use_hyper,
            "pred": pred,
        }
    return out


def _shift(rows, pred_key="pred", base_key="base_pred"):
    fixed = broken = changed_pairs = 0
    for row in rows.values():
        if row[pred_key] != row[base_key]:
            changed_pairs += 1
        for gt in row["gt"]:
            before = row[base_key] == gt
            after = row[pred_key] == gt
            fixed += int(not before and after)
            broken += int(before and not after)
    return {
        "fix_edges": fixed,
        "break_edges": broken,
        "net_edges": fixed - broken,
        "changed_pairs": changed_pairs,
    }


def _coverage(rows):
    selected = [row for row in rows.values() if row["use_hyper"]]
    selected_edges = sum(len(row["gt"]) for row in selected)
    return {
        "selected_pairs": len(selected),
        "pair_rate": len(selected) / len(rows) if rows else 0.0,
        "selected_edges": selected_edges,
        "edge_rate": (
            selected_edges / sum(len(row["gt"]) for row in rows.values())
            if rows else 0.0
        ),
    }


def _subset(rows, predicate):
    return {
        key: row for key, row in rows.items() if predicate(row)
    }


def _subset_report(rows):
    buckets = {
        "all": lambda row: True,
        "uncertain_base_margin_le_0.20": (
            lambda row: row["base_margin"] <= 0.20
        ),
        "uncertain_base_margin_le_0.30": (
            lambda row: row["base_margin"] <= 0.30
        ),
        "top1_conflict": lambda row: row["n_top1_labels"] > 1,
        "multi_photo": lambda row: row["n_photos"] >= 2,
        "hypergraph_supported": lambda row: row["used_nodes"] >= 3,
        "prediction_disagreement": lambda row: row["disagree"],
    }
    report = {}
    for name, predicate in buckets.items():
        current = _subset(rows, predicate)
        if not current:
            continue
        base = _accuracy(current, "base_pred")
        gated = _accuracy(current, "pred")
        report[name] = {
            "n_pairs": len(current),
            "n_edges": base["total"],
            "base_accuracy": base["accuracy"],
            "gated_accuracy": gated["accuracy"],
            "delta_pt": gated["accuracy"] - base["accuracy"],
        }
    return report


def _rule_catalog():
    """Small, transparent gate family declared before validation selection."""
    rules = [{"name": "all", "description": "use hypergraph for every pair",
              "fn": lambda row: True}]
    for margin_limit in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        rules.append({
            "name": f"uncertain_m{margin_limit:.2f}",
            "description": f"base margin <= {margin_limit:.2f}",
            "fn": lambda row, limit=margin_limit: (
                row["base_margin"] <= limit
            ),
        })
        rules.append({
            "name": f"uncertain_supported_m{margin_limit:.2f}",
            "description": (
                f"base margin <= {margin_limit:.2f} and at least 3 "
                "reliable candidate nodes"
            ),
            "fn": lambda row, limit=margin_limit: (
                row["base_margin"] <= limit and row["used_nodes"] >= 3
            ),
        })
        rules.append({
            "name": f"disagree_confident_h_m{margin_limit:.2f}",
            "description": (
                f"predictions disagree, base margin <= {margin_limit:.2f}, "
                "hypergraph margin >= 0.10"
            ),
            "fn": lambda row, limit=margin_limit: (
                row["disagree"]
                and row["base_margin"] <= limit
                and row["hyper_margin"] >= 0.10
                and row["used_nodes"] >= 3
            ),
        })
    return rules


def _select_validation_rule(val_rows):
    base = _accuracy(val_rows, "base_pred")
    candidates = []
    for rule in _rule_catalog():
        gated = _apply_gate(val_rows, rule["fn"])
        acc = _accuracy(gated, "pred")
        shift = _shift(gated)
        coverage = _coverage(gated)
        candidates.append({
            "name": rule["name"],
            "description": rule["description"],
            "accuracy": acc["accuracy"],
            "correct": acc["correct"],
            "total": acc["total"],
            "delta_vs_base_pt": acc["accuracy"] - base["accuracy"],
            "shift": shift,
            "coverage": coverage,
        })
    # Prefer validation accuracy, then positive correction precision, then
    # fewer selected pairs.  The tie-breakers keep the chosen rule selective.
    def key(item):
        attempted = item["shift"]["fix_edges"] + item["shift"]["break_edges"]
        precision = (
            item["shift"]["fix_edges"] / attempted if attempted else 0.0
        )
        return (
            item["accuracy"],
            precision,
            -item["coverage"]["selected_pairs"],
            -item["shift"]["break_edges"],
        )
    selected = max(candidates, key=key)
    return selected, candidates


def _evaluate_rule(rows, rule):
    gated = _apply_gate(rows, rule["fn"])
    acc = _accuracy(gated, "pred")
    shift = _shift(gated)
    coverage = _coverage(gated)
    return {
        "name": rule["name"],
        "description": rule["description"],
        "accuracy": acc["accuracy"],
        "correct": acc["correct"],
        "total": acc["total"],
        "shift": shift,
        "coverage": coverage,
        "rows": gated,
    }


def _rule_by_name(name):
    for rule in _rule_catalog():
        if rule["name"] == name:
            return rule
    raise ValueError(f"unknown gate rule: {name}")


def _serialise_rows(rows):
    return [
        {
            **row,
            "key": row["key"],
            "gt": row["gt"],
        }
        for row in rows.values()
    ]


def main(mode="top3", selected_rule=None):
    t0 = time.time()
    out = settings.ensure_outputs("phase10")
    graphs = ch.load_photo_graphs()
    data = ch._build_nodes(graphs, mode=mode)
    data["_index"] = ch._prepare_index(data)
    pair_records = ch._records_by_pair(graphs)
    splits = ch._load_splits()
    train_ids = set(splits["train"])
    val_ids = set(splits["val"])
    test_ids = set(splits["test"])
    val_pairs = load_test_edges(val_ids)
    test_pairs = load_test_edges(test_ids)

    Xtr, ytr, _ = ch._feature_matrix(data, "hypergraph", train_ids)
    Xva, yva, _ = ch._feature_matrix(data, "hypergraph", val_ids)
    clf, selected_model, grid = ch._fit_reliability(Xtr, ytr, Xva, yva)
    val_rho = ch._node_reliability_map(clf, data, "hypergraph", val_ids)
    test_rho = ch._node_reliability_map(clf, data, "hypergraph", test_ids)

    val_raw = _pair_trace(data, val_rho, pair_records, val_pairs, mode=mode)
    test_raw = _pair_trace(data, test_rho, pair_records, test_pairs, mode=mode)
    selected, catalog = _select_validation_rule(val_raw)
    rule_name = selected_rule or selected["name"]
    rule = _rule_by_name(rule_name)
    val_eval = _evaluate_rule(val_raw, rule)
    test_eval = _evaluate_rule(test_raw, rule)
    val_rows = val_eval["rows"]
    test_rows = test_eval["rows"]

    val_base = _accuracy(val_rows, "base_pred")
    val_result = _accuracy(val_rows, "pred")
    test_base = _accuracy(test_rows, "base_pred")
    test_result = _accuracy(test_rows, "pred")
    test_catalog = []
    for val_item in catalog:
        diagnostic_rule = _rule_by_name(val_item["name"])
        diagnostic = _evaluate_rule(test_raw, diagnostic_rule)
        test_catalog.append({
            "name": val_item["name"],
            "description": val_item["description"],
            "validation_accuracy": val_item["accuracy"],
            "validation_delta_vs_base_pt": val_item["delta_vs_base_pt"],
            "test_accuracy": diagnostic["accuracy"],
            "test_delta_vs_base_pt": (
                diagnostic["accuracy"] - test_base["accuracy"]
            ),
            "test_shift": diagnostic["shift"],
            "test_coverage": diagnostic["coverage"],
        })

    summary = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42",
            "metric": "edge-level accuracy",
            "candidate_mode": mode,
            "gate_selection": (
                "validation accuracy; fixed before test evaluation"
            ),
            "inference_gate_features": [
                "base_margin",
                "hyper_margin",
                "used_nodes",
                "prediction_disagreement",
            ],
        },
        "reliability_model": {
            "selected": selected_model,
            "grid": grid,
        },
        "validation": {
            "base": val_base,
            "selected_rule": selected,
            "gated": val_result,
            "delta_vs_base_pt": val_result["accuracy"] - val_base["accuracy"],
            "catalog": catalog,
            "subsets": _subset_report(val_rows),
        },
        "test": {
            "base": test_base,
            "selected_rule": {
                "name": rule_name,
                "description": rule["description"],
            },
            "gated": test_result,
            "delta_vs_base_pt": test_result["accuracy"] - test_base["accuracy"],
            "shift": _shift(test_rows),
            "coverage": _coverage(test_rows),
            "catalog_diagnostic": test_catalog,
            "subsets": _subset_report(test_rows),
        },
        "structure": ch._structure_stats(data),
        "runtime_sec": round(time.time() - t0, 1),
    }
    if selected_rule is None:
        summary["selection_note"] = (
            "The rule was selected from the declared catalog on validation "
            "albums and then frozen for the test report."
        )
    else:
        summary["selection_note"] = (
            "A rule was supplied explicitly for diagnostic comparison; no "
            "test labels were used."
        )

    json_path = out / "candidate_hypergraph_selective.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "# Candidate hypergraph selective correction",
        "",
        "## Protocol",
        "",
        "- Candidate-coupled hypergraph reliability is trained on train albums.",
        "- A small gate catalog is selected on validation albums.",
        "- The selected rule is frozen before test evaluation.",
        "- Test reporting includes full accuracy and correction accounting.",
        "",
        "## Results",
        "",
        "| split | base | gated | delta | selected pairs | pair rate | net edges |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, block in (("validation", summary["validation"]),
                        ("test", summary["test"])):
        if name == "validation":
            result = block["gated"]
            shift = block["selected_rule"]["shift"]
            coverage = block["selected_rule"]["coverage"]
            base = block["base"]
        else:
            result = block["gated"]
            shift = block["shift"]
            coverage = block["coverage"]
            base = block["base"]
        md_lines.append(
            f"| {name} | {base['accuracy']:.2f}% | "
            f"{result['accuracy']:.2f}% | "
            f"{result['accuracy'] - base['accuracy']:+.2f}pt | "
            f"{coverage['selected_pairs']} | "
            f"{coverage['pair_rate'] * 100:.1f}% | "
            f"{shift['net_edges']} |"
        )
    md_lines.extend([
        "",
        "## Test correction accounting",
        "",
        f"- selected rule: `{rule_name}` ({rule['description']})",
        f"- fixes: {summary['test']['shift']['fix_edges']}",
        f"- breaks: {summary['test']['shift']['break_edges']}",
        f"- changed pairs: {summary['test']['shift']['changed_pairs']}",
        "",
        "## Test subsets",
        "",
        "| subset | edges | base | gated | delta |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, block in summary["test"]["subsets"].items():
        md_lines.append(
            f"| {name} | {block['n_edges']} | "
            f"{block['base_accuracy']:.2f}% | "
            f"{block['gated_accuracy']:.2f}% | "
            f"{block['delta_pt']:+.2f}pt |"
        )
    md_lines.extend([
        "",
        "## Gate catalog diagnostic",
        "",
        "The following table is diagnostic only. The selected rule was still "
        "fixed by validation accuracy before the test result was reported.",
        "",
        "| rule | val delta | test delta | test pair rate | test net edges |",
        "|---|---:|---:|---:|---:|",
    ])
    for item in sorted(
        summary["test"]["catalog_diagnostic"],
        key=lambda x: (-x["validation_accuracy"], x["name"]),
    )[:12]:
        md_lines.append(
            f"| {item['name']} | "
            f"{item['validation_delta_vs_base_pt']:+.2f}pt | "
            f"{item['test_delta_vs_base_pt']:+.2f}pt | "
            f"{item['test_coverage']['pair_rate'] * 100:.1f}% | "
            f"{item['test_shift']['net_edges']} |"
        )
    md_lines.extend([
        "",
        "## Interpretation",
        "",
        "The gate is an inference-time risk filter. It does not inspect labels "
        "or replace the candidate-coupled hypergraph inference rule. A positive "
        "test delta is therefore evidence that higher-order reliability is "
        "most useful on a measurable subset of uncertain or structurally "
        "supported pairs; a negative delta means the correction should remain "
        "an ablation rather than enter the main path.",
    ])
    md_path = out / "candidate_hypergraph_selective.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(
        f"selected rule={rule_name} | "
        f"val {val_base['accuracy']:.2f}% -> {val_result['accuracy']:.2f}% "
        f"({val_result['accuracy'] - val_base['accuracy']:+.2f}pt) | "
        f"test {test_base['accuracy']:.2f}% -> {test_result['accuracy']:.2f}% "
        f"({test_result['accuracy'] - test_base['accuracy']:+.2f}pt)"
    )
    print(
        f"test fixes={summary['test']['shift']['fix_edges']} "
        f"breaks={summary['test']['shift']['break_edges']} "
        f"changed_pairs={summary['test']['shift']['changed_pairs']} "
        f"coverage={summary['test']['coverage']['pair_rate'] * 100:.1f}%"
    )
    return summary


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="top3", choices=("top3", "top1"))
    parser.add_argument(
        "--rule",
        default=None,
        help="optional rule name for diagnostic comparison; default selects on validation",
    )
    args = parser.parse_args()
    main(mode=args.mode, selected_rule=args.rule)
