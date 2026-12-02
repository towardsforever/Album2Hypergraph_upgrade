"""Phase 10: controlled higher-order rule correction.

This experiment starts from the candidate-coupled hypergraph prediction and
adds a small, auditable correction layer:

    candidate hypergraph inference
    -> transitivity evidence from closed person triples
    -> candidate-constrained correction

Rules are mined from training albums and the correction strength/gate are
selected on validation albums.  Test labels are used only for the final
frozen evaluation and diagnostic catalog, never for choosing a configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "Album2Hypergraph_v2" / "experiments"
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import experiment_candidate_hypergraph_selective as selective
from config import settings
from config.label_maps import STR_TO_LABEL_PIPA
from l0_pipeline import load_test_edges


def _load_rules():
    with (settings.CONFIG_DIR / "logic_rules.yaml").open(
        encoding="utf-8"
    ) as f:
        doc = yaml.safe_load(f) or {}
    index = {}
    for rule in doc.get("transitivity_rules", []):
        body = rule.get("body") or []
        head = STR_TO_LABEL_PIPA.get(rule.get("head"))
        if len(body) != 2 or head is None:
            continue
        body_ids = [STR_TO_LABEL_PIPA.get(item) for item in body]
        if any(item is None for item in body_ids):
            continue
        index[tuple(sorted(body_ids))] = {
            "head": int(head),
            "head_name": rule.get("head"),
            "confidence": float(rule.get("confidence", 0.0)),
            "support": int(rule.get("support", 0)),
        }
    return index, doc


def _rule_hits(rows, rule_index):
    """Collect target-pair rule evidence from frozen hypergraph predictions."""
    by_album = defaultdict(dict)
    persons_by_album = defaultdict(set)
    for (album, pair), row in rows.items():
        by_album[album][tuple(pair)] = row
        persons_by_album[album].update(pair)

    out = {}
    for key, row in rows.items():
        album, pair = key
        p1, p2 = pair
        hits = []
        target_candidates = set(row.get("candidate_labels") or [])
        for third in sorted(persons_by_album[album] - {p1, p2}):
            left_key = tuple(sorted((third, p1)))
            right_key = tuple(sorted((third, p2)))
            left = by_album[album].get(left_key)
            right = by_album[album].get(right_key)
            if left is None or right is None:
                continue
            left_pred = left.get("hyper_pred")
            right_pred = right.get("hyper_pred")
            if left_pred is None or right_pred is None:
                continue
            rule = rule_index.get(tuple(sorted((left_pred, right_pred))))
            if rule is None or rule["head"] not in target_candidates:
                continue
            left_conf = float(left.get("hyper_top", 0.0))
            right_conf = float(right.get("hyper_top", 0.0))
            weight = rule["confidence"] * min(left_conf, right_conf)
            hits.append({
                "third": third,
                "body": [left_pred, right_pred],
                "head": rule["head"],
                "head_name": rule["head_name"],
                "rule_confidence": rule["confidence"],
                "support": rule["support"],
                "weight": round(weight, 6),
            })
        out[key] = hits
    return out


def _attach_rule_hits(rows, hits):
    return {
        key: {
            **row,
            "rule_hits": list(hits.get(key) or []),
            "rule_strength": sum(
                float(item.get("weight", 0.0))
                for item in hits.get(key, [])
            ),
        }
        for key, row in rows.items()
    }


def _correct_rows(rows, beta, margin_limit, min_hits, min_strength):
    out = {}
    for key, row in rows.items():
        scores = {
            int(label): float(value)
            for label, value in (row.get("hyper_scores") or {}).items()
        }
        hits = row.get("rule_hits") or []
        apply = (
            bool(scores)
            and len(hits) >= min_hits
            and float(row.get("rule_strength", 0.0)) >= min_strength
            and float(row.get("hyper_margin", 0.0)) <= margin_limit
        )
        corrected_scores = dict(scores)
        if apply:
            support = Counter()
            for hit in hits:
                support[int(hit["head"])] += float(hit["weight"])
            total_support = sum(support.values())
            if total_support > 0:
                for label, value in support.items():
                    corrected_scores[label] = (
                        corrected_scores.get(label, 0.0)
                        + beta * value / total_support
                    )
        corrected_pred = selective._label_from_dist(corrected_scores)
        out[key] = {
            **row,
            "corrected_scores": corrected_scores,
            "corrected_pred": corrected_pred,
            "rule_applied": bool(apply),
        }
    return out


def _accuracy(rows, pred_key):
    correct = total = 0
    for row in rows.values():
        for gt in row["gt"]:
            total += 1
            correct += int(row.get(pred_key) == gt)
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "correct": correct,
        "total": total,
    }


def _shift(rows, before_key="hyper_pred", after_key="corrected_pred"):
    fixed = broken = changed_pairs = 0
    for row in rows.values():
        if row.get(before_key) != row.get(after_key):
            changed_pairs += 1
        for gt in row["gt"]:
            before = row.get(before_key) == gt
            after = row.get(after_key) == gt
            fixed += int(not before and after)
            broken += int(before and not after)
    attempts = fixed + broken
    return {
        "fix_edges": fixed,
        "break_edges": broken,
        "net_edges": fixed - broken,
        "changed_pairs": changed_pairs,
        "attempt_precision": fixed / attempts if attempts else 0.0,
    }


def _coverage(rows):
    selected = [row for row in rows.values() if row.get("rule_applied")]
    return {
        "selected_pairs": len(selected),
        "pair_rate": len(selected) / len(rows) if rows else 0.0,
        "selected_edges": sum(len(row["gt"]) for row in selected),
    }


def _config_catalog():
    catalog = []
    for beta in (0.03, 0.06, 0.10, 0.15, 0.20, 0.30):
        for margin_limit in (0.10, 0.15, 0.20, 0.30, 0.40, 1.00):
            for min_hits in (1, 2):
                for min_strength in (0.10, 0.20):
                    catalog.append({
                        "beta": beta,
                        "margin_limit": margin_limit,
                        "min_hits": min_hits,
                        "min_strength": min_strength,
                    })
    return catalog


def _evaluate_config(rows, config):
    corrected = _correct_rows(rows, **config)
    acc = _accuracy(corrected, "corrected_pred")
    shift = _shift(corrected)
    coverage = _coverage(corrected)
    return {
        "config": dict(config),
        "accuracy": acc["accuracy"],
        "correct": acc["correct"],
        "total": acc["total"],
        "delta_vs_hypergraph_pt": (
            acc["accuracy"] - _accuracy(rows, "hyper_pred")["accuracy"]
        ),
        "shift": shift,
        "coverage": coverage,
        "rows": corrected,
    }


def _select_validation(val_rows):
    base = _accuracy(val_rows, "hyper_pred")
    candidates = []
    for config in _config_catalog():
        item = _evaluate_config(val_rows, config)
        candidates.append({
            key: value for key, value in item.items() if key != "rows"
        })

    def key(item):
        attempts = item["shift"]["fix_edges"] + item["shift"]["break_edges"]
        return (
            item["accuracy"],
            item["shift"]["attempt_precision"] if attempts else 0.0,
            -item["coverage"]["selected_pairs"],
            -item["shift"]["break_edges"],
        )

    selected = max(candidates, key=key)
    selected["base_accuracy"] = base["accuracy"]
    return selected, candidates


def _top_diagnostic_rows(catalog, limit=16):
    return sorted(
        catalog,
        key=lambda item: (
            -item["validation_accuracy"],
            -item["test_accuracy"],
            item["config"]["beta"],
            item["config"]["margin_limit"],
        ),
    )[:limit]


def main(mode="top3", config_override=None):
    t0 = time.time()
    out = settings.ensure_outputs("phase10")
    graphs = selective.ch.load_photo_graphs()
    data = selective.ch._build_nodes(graphs, mode=mode)
    data["_index"] = selective.ch._prepare_index(data)
    pair_records = selective.ch._records_by_pair(graphs)
    splits = selective.ch._load_splits()
    train_ids = set(splits["train"])
    val_ids = set(splits["val"])
    test_ids = set(splits["test"])
    val_pairs = load_test_edges(val_ids)
    test_pairs = load_test_edges(test_ids)

    x_train, y_train, _ = selective.ch._feature_matrix(
        data, "hypergraph", train_ids
    )
    x_val, y_val, _ = selective.ch._feature_matrix(
        data, "hypergraph", val_ids
    )
    clf, selected_model, grid = selective.ch._fit_reliability(
        x_train, y_train, x_val, y_val
    )
    val_rho = selective.ch._node_reliability_map(
        clf, data, "hypergraph", val_ids
    )
    test_rho = selective.ch._node_reliability_map(
        clf, data, "hypergraph", test_ids
    )

    rule_index, rules_doc = _load_rules()
    val_raw = selective._pair_trace(
        data, val_rho, pair_records, val_pairs, mode=mode
    )
    test_raw = selective._pair_trace(
        data, test_rho, pair_records, test_pairs, mode=mode
    )
    val_with_rules = _attach_rule_hits(
        val_raw, _rule_hits(val_raw, rule_index)
    )
    test_with_rules = _attach_rule_hits(
        test_raw, _rule_hits(test_raw, rule_index)
    )

    selected, val_catalog = _select_validation(val_with_rules)
    config = config_override or selected["config"]
    val_eval = _evaluate_config(val_with_rules, config)
    test_eval = _evaluate_config(test_with_rules, config)

    hyper_val = _accuracy(val_with_rules, "hyper_pred")
    hyper_test = _accuracy(test_with_rules, "hyper_pred")
    base_val = _accuracy(val_with_rules, "base_pred")
    base_test = _accuracy(test_with_rules, "base_pred")

    test_catalog = []
    for val_item in val_catalog:
        diagnostic = _evaluate_config(
            test_with_rules, val_item["config"]
        )
        test_catalog.append({
            "config": val_item["config"],
            "validation_accuracy": val_item["accuracy"],
            "validation_delta_vs_hypergraph_pt": (
                val_item["accuracy"] - hyper_val["accuracy"]
            ),
            "test_accuracy": diagnostic["accuracy"],
            "test_delta_vs_hypergraph_pt": (
                diagnostic["accuracy"] - hyper_test["accuracy"]
            ),
            "test_shift": diagnostic["shift"],
            "test_coverage": diagnostic["coverage"],
        })

    def _rule_stats(rows):
        n_pairs = len(rows)
        hit_pairs = sum(bool(row.get("rule_hits")) for row in rows.values())
        applied_pairs = sum(bool(row.get("rule_applied")) for row in rows.values())
        return {
            "pairs": n_pairs,
            "pairs_with_rule_hits": hit_pairs,
            "rule_hit_pair_rate": hit_pairs / n_pairs if n_pairs else 0.0,
            "pairs_rule_applied": applied_pairs,
            "rule_applied_pair_rate": applied_pairs / n_pairs if n_pairs else 0.0,
            "n_rule_hits": sum(
                len(row.get("rule_hits") or []) for row in rows.values()
            ),
        }

    summary = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42",
            "metric": "edge-level accuracy",
            "candidate_mode": mode,
            "rule_source": "config/logic_rules.yaml, training-album mined rules",
            "correction_constraint": (
                "rule heads must already occur in the target pair's candidate set"
            ),
            "selection": "validation accuracy; frozen before test evaluation",
        },
        "reliability_model": {
            "selected": selected_model,
            "grid": grid,
        },
        "rules": {
            "n_transitivity_rules": len(rule_index),
            "n_negative_rules": len(rules_doc.get("negative_rules", [])),
            "validation": _rule_stats(val_eval["rows"]),
            "test": _rule_stats(test_eval["rows"]),
        },
        "validation": {
            "album_base": base_val,
            "candidate_hypergraph": hyper_val,
            "selected_config": selected,
            "corrected": {
                "accuracy": val_eval["accuracy"],
                "correct": val_eval["correct"],
                "total": val_eval["total"],
            },
            "delta_corrected_vs_hypergraph_pt": (
                val_eval["accuracy"] - hyper_val["accuracy"]
            ),
            "shift_vs_hypergraph": val_eval["shift"],
        },
        "test": {
            "album_base": base_test,
            "candidate_hypergraph": hyper_test,
            "selected_config": config,
            "corrected": {
                "accuracy": test_eval["accuracy"],
                "correct": test_eval["correct"],
                "total": test_eval["total"],
            },
            "delta_corrected_vs_album_pt": (
                test_eval["accuracy"] - base_test["accuracy"]
            ),
            "delta_corrected_vs_hypergraph_pt": (
                test_eval["accuracy"] - hyper_test["accuracy"]
            ),
            "shift_vs_hypergraph": test_eval["shift"],
            "coverage": test_eval["coverage"],
            "catalog_diagnostic": test_catalog,
        },
        "structure": selective.ch._structure_stats(data),
        "runtime_sec": round(time.time() - t0, 1),
    }
    summary["selection_note"] = (
        "The selected configuration was chosen using validation labels only. "
        "The test catalog is diagnostic and was not used for selection."
        if config_override is None else
        "An explicit configuration was supplied for diagnostic comparison; "
        "no test labels were used to choose it."
    )

    json_path = out / "candidate_hypergraph_rule_correction.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "# Candidate hypergraph rule correction",
        "",
        "## Protocol",
        "",
        "- Start from candidate-coupled hypergraph inference.",
        "- Use training-album transitivity rules on closed person triples.",
        "- Allow a correction only when the rule head is in the target candidate set.",
        "- Select beta and the risk gate on validation albums, then freeze them.",
        "",
        "## Results",
        "",
        "| split | album | hypergraph | corrected | corrected vs album | corrected vs hypergraph |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, block in (("validation", summary["validation"]),
                        ("test", summary["test"])):
        md_lines.append(
            f"| {name} | {block['album_base']['accuracy']:.2f}% | "
            f"{block['candidate_hypergraph']['accuracy']:.2f}% | "
            f"{block['corrected']['accuracy']:.2f}% | "
            f"{block.get('delta_corrected_vs_album_pt', block['corrected']['accuracy'] - block['album_base']['accuracy']):+.2f}pt | "
            f"{block['delta_corrected_vs_hypergraph_pt']:+.2f}pt |"
        )
    md_lines.extend([
        "",
        "## Selected configuration",
        "",
        "```json",
        json.dumps(config, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Test correction accounting",
        "",
        f"- rule-hit pairs: {summary['rules']['test']['pairs_with_rule_hits']}",
        f"- applied pairs: {summary['rules']['test']['pairs_rule_applied']}",
        f"- fixes: {test_eval['shift']['fix_edges']}",
        f"- breaks: {test_eval['shift']['break_edges']}",
        f"- net edges: {test_eval['shift']['net_edges']}",
        f"- changed pairs: {test_eval['shift']['changed_pairs']}",
        f"- correction precision: {test_eval['shift']['attempt_precision'] * 100:.1f}%",
        "",
        "## Gate catalog diagnostic",
        "",
        "Sorted by validation accuracy; test values are diagnostic only.",
        "",
        "| beta | margin | min hits | min strength | val delta | test delta | test applied rate | test net edges |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for item in _top_diagnostic_rows(test_catalog):
        cfg = item["config"]
        md_lines.append(
            f"| {cfg['beta']:.2f} | {cfg['margin_limit']:.2f} | "
            f"{cfg['min_hits']} | {cfg['min_strength']:.2f} | "
            f"{item['validation_delta_vs_hypergraph_pt']:+.2f}pt | "
            f"{item['test_delta_vs_hypergraph_pt']:+.2f}pt | "
            f"{item['test_coverage']['pair_rate'] * 100:.1f}% | "
            f"{item['test_shift']['net_edges']} |"
        )
    md_lines.extend([
        "",
        "## Interpretation",
        "",
        "This is a controlled higher-order correction probe. A positive "
        "corrected-vs-hypergraph delta supports adding the rule layer after "
        "candidate reliability; a negative delta keeps it as an ablation and "
        "points to insufficient rule calibration or noisy triangle predictions.",
    ])
    md_path = out / "candidate_hypergraph_rule_correction.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(
        f"selected={config} | "
        f"val hypergraph={hyper_val['accuracy']:.2f}% -> "
        f"{val_eval['accuracy']:.2f}% "
        f"({val_eval['accuracy'] - hyper_val['accuracy']:+.2f}pt) | "
        f"test album={base_test['accuracy']:.2f}% -> "
        f"{test_eval['accuracy']:.2f}% "
        f"({test_eval['accuracy'] - base_test['accuracy']:+.2f}pt)"
    )
    print(
        f"test rule hits={summary['rules']['test']['n_rule_hits']} "
        f"applied_pairs={test_eval['coverage']['selected_pairs']} "
        f"fixes={test_eval['shift']['fix_edges']} "
        f"breaks={test_eval['shift']['break_edges']}"
    )
    return summary


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="top3", choices=("top3", "top1"))
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="explicit beta for diagnostic comparison",
    )
    parser.add_argument(
        "--margin-limit",
        type=float,
        default=None,
        help="explicit hypergraph margin gate",
    )
    parser.add_argument("--min-hits", type=int, default=None)
    parser.add_argument("--min-strength", type=float, default=None)
    args = parser.parse_args()
    values = (
        args.beta,
        args.margin_limit,
        args.min_hits,
        args.min_strength,
    )
    override = None
    if any(value is not None for value in values):
        if any(value is None for value in values):
            parser.error(
                "beta, margin-limit, min-hits, and min-strength must be supplied together"
            )
        override = {
            "beta": args.beta,
            "margin_limit": args.margin_limit,
            "min_hits": args.min_hits,
            "min_strength": args.min_strength,
        }
    main(mode=args.mode, config_override=override)
