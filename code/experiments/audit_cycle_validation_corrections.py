"""Audit the frozen soft-cycle correction on the PIPA validation split only.

This script does not select parameters.  It reloads the configuration already
stored by experiment_cycle_hyperedge_constraint.py and decomposes its coverage
and corrections into auditable structural and relation-level buckets.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as rpc
from experiments.experiment_gpcc import _load_cache


def _context_type(profile):
    orders = {int(branch.get("order", 0)) for branch in profile.get("branches", [])}
    if orders == {3}:
        return "triangle_only"
    if orders == {4}:
        return "quadrilateral_only"
    if 3 in orders and 4 in orders:
        return "mixed_triangle_quadrilateral"
    return "no_selected_context"


def _label(label):
    if label is None:
        return "none"
    return LABEL_TO_STR_PIPA.get(int(label), str(label))


def _rate(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _margin(trace):
    return float((trace or {}).get("structural_margin", 0.0))


def main():
    frozen_path = settings.OUTPUTS_DIR / "phase10" / "cycle_hyperedge_constraint.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    profile_config = frozen["selected"]["profile_config"]
    rerank_config = frozen["selected"]["rerank_config"]

    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    for split in ("train", "val"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            view = ((cache.get(key) or {}).get("hypergraph_view") or {})
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []

    train_paths = chc.enumerate_cycle_paths(data["train"], max_hops=3)
    val_paths = chc.enumerate_cycle_paths(data["val"], max_hops=3)
    rules, prior = chc.mine_composition_rules(data["train"], train_paths)
    profiles = chc.build_cycle_profile(
        data["val"], val_paths, rules, prior, **profile_config
    )
    corrected = chc.rerank(data["val"], profiles, **rerank_config)

    total_edges = base_wrong_edges = 0
    layer_pairs = Counter()
    layer_wrong_edges = Counter()
    outcome_edges = Counter()
    proposal_outcome_edges = Counter()
    context_stats = defaultdict(Counter)
    proposal_context_stats = defaultdict(Counter)
    transition_stats = defaultdict(Counter)
    proposal_transition_stats = defaultdict(Counter)
    base_confusions = Counter()
    proposal_confusions = Counter()
    committed_records = []

    for key, row in data["val"].items():
        profile = profiles.get(key) or {}
        result = corrected[key]
        trace = result.get("cycle_trace") or {}
        old = row.get("hyper_pred")
        structural = trace.get("structural_pred")
        new = result.get("cycle_pred")
        gts = [int(gt) for gt in (row.get("gt") or [])]
        has_path = bool(val_paths.get(key))
        has_selected_context = bool(profile.get("n_independent", 0))
        eligible = bool(result.get("cycle_applied"))
        alternative = eligible and structural is not None and structural != old
        committed = new != old
        layers = {
            "has_cycle_path": has_path,
            "has_selected_context": has_selected_context,
            "eligible_after_frozen_thresholds": eligible,
            "alternative_proposal": alternative,
            "committed_change": committed,
        }
        for name, active in layers.items():
            layer_pairs[name] += int(active)

        edge_outcomes = Counter()
        proposal_outcomes = Counter()
        for gt in gts:
            total_edges += 1
            base_wrong = old != gt
            base_wrong_edges += int(base_wrong)
            if base_wrong:
                base_confusions[(_label(gt), _label(old))] += 1
            for name, active in layers.items():
                layer_wrong_edges[name] += int(active and base_wrong)
            if alternative and structural != gt:
                proposal_confusions[(_label(gt), _label(structural))] += 1
            if alternative:
                if old != gt and structural == gt:
                    proposal_outcomes["fix"] += 1
                elif old == gt and structural != gt:
                    proposal_outcomes["break"] += 1
                else:
                    proposal_outcomes["neutral"] += 1
            if committed:
                if old != gt and new == gt:
                    edge_outcomes["fix"] += 1
                elif old == gt and new != gt:
                    edge_outcomes["break"] += 1
                else:
                    edge_outcomes["neutral"] += 1
        outcome_edges.update(edge_outcomes)
        proposal_outcome_edges.update(proposal_outcomes)

        if alternative:
            context = _context_type(profile)
            proposal_context_stats[context]["pairs"] += 1
            proposal_context_stats[context].update(proposal_outcomes)
            transition = (_label(old), _label(structural))
            proposal_transition_stats[transition]["pairs"] += 1
            proposal_transition_stats[transition].update(proposal_outcomes)

        if committed:
            context = _context_type(profile)
            context_stats[context]["pairs"] += 1
            context_stats[context].update(edge_outcomes)
            transition = (_label(old), _label(new))
            transition_stats[transition]["pairs"] += 1
            transition_stats[transition].update(edge_outcomes)
            committed_records.append({
                "album": str(key[0]),
                "pair": list(key[1]),
                "old": _label(old),
                "structural_proposal": _label(structural),
                "new": _label(new),
                "ground_truth": [_label(gt) for gt in gts],
                "context_type": context,
                "selected_branches": len(profile.get("branches") or []),
                "branch_orders": [b.get("order") for b in profile.get("branches") or []],
                "structural_margin": _margin(trace),
                "fix": edge_outcomes["fix"],
                "break": edge_outcomes["break"],
                "neutral": edge_outcomes["neutral"],
            })

    fixes = outcome_edges["fix"]
    breaks = outcome_edges["break"]
    proposal_fixes = proposal_outcome_edges["fix"]
    proposal_breaks = proposal_outcome_edges["break"]
    changed_edges = fixes + breaks + outcome_edges["neutral"]
    base_correct = total_edges - base_wrong_edges
    result = {
        "protocol": {
            "split": "PIPA validation only",
            "parameter_source": str(frozen_path),
            "selection": "no parameter selection in this audit; reuse frozen configuration",
            "test_data_reported": False,
            "profile_config": profile_config,
            "rerank_config": rerank_config,
        },
        "headline": {
            "pairs": len(data["val"]),
            "edge_instances": total_edges,
            "base_correct": base_correct,
            "base_accuracy": 100.0 * _rate(base_correct, total_edges),
            "corrected_correct": base_correct + fixes - breaks,
            "corrected_accuracy": 100.0 * _rate(base_correct + fixes - breaks, total_edges),
            "delta_pt": 100.0 * _rate(fixes - breaks, total_edges),
            "proposal_pairs": layer_pairs["alternative_proposal"],
            "proposal_fix_edges": proposal_fixes,
            "proposal_break_edges": proposal_breaks,
            "proposal_neutral_edges": proposal_outcome_edges["neutral"],
            "proposal_net_corrections": proposal_fixes - proposal_breaks,
            "proposal_correction_precision": _rate(
                proposal_fixes, proposal_fixes + proposal_breaks
            ),
            "committed_pairs": layer_pairs["committed_change"],
            "fix_edges": fixes,
            "break_edges": breaks,
            "neutral_changed_edges": outcome_edges["neutral"],
            "net_corrections": fixes - breaks,
            "correction_precision": _rate(fixes, fixes + breaks),
            "fix_per_committed_edge": _rate(fixes, changed_edges),
        },
        "coverage_funnel": {
            name: {
                "pairs": layer_pairs[name],
                "pair_rate": _rate(layer_pairs[name], len(data["val"])),
                "covered_base_wrong_edges": layer_wrong_edges[name],
                "wrong_edge_coverage": _rate(layer_wrong_edges[name], base_wrong_edges),
            }
            for name in (
                "has_cycle_path",
                "has_selected_context",
                "eligible_after_frozen_thresholds",
                "alternative_proposal",
                "committed_change",
            )
        },
        "context_breakdown": {
            context: {
                **dict(counts),
                "net": counts["fix"] - counts["break"],
                "correction_precision": _rate(
                    counts["fix"], counts["fix"] + counts["break"]
                ),
            }
            for context, counts in sorted(context_stats.items())
        },
        "proposal_context_breakdown": {
            context: {
                **dict(counts),
                "net": counts["fix"] - counts["break"],
                "correction_precision": _rate(
                    counts["fix"], counts["fix"] + counts["break"]
                ),
            }
            for context, counts in sorted(proposal_context_stats.items())
        },
        "committed_transitions": [
            {
                "old": old,
                "new": new,
                **dict(counts),
                "net": counts["fix"] - counts["break"],
            }
            for (old, new), counts in sorted(
                transition_stats.items(), key=lambda item: (-item[1]["pairs"], item[0])
            )
        ],
        "proposal_transitions": [
            {
                "old": old,
                "proposal": proposal,
                **dict(counts),
                "net": counts["fix"] - counts["break"],
            }
            for (old, proposal), counts in sorted(
                proposal_transition_stats.items(),
                key=lambda item: (-item[1]["pairs"], item[0]),
            )
        ],
        "top_base_confusions": [
            {"ground_truth": gt, "prediction": pred, "edges": count}
            for (gt, pred), count in base_confusions.most_common(20)
        ],
        "top_unresolved_proposal_confusions": [
            {"ground_truth": gt, "proposal": pred, "edges": count}
            for (gt, pred), count in proposal_confusions.most_common(20)
        ],
        "committed_records": committed_records,
    }

    out_dir = settings.ensure_outputs("phase10")
    json_path = out_dir / "cycle_validation_correction_audit.json"
    md_path = out_dir / "cycle_validation_correction_audit.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    headline = result["headline"]
    lines = [
        "# Cycle correction audit: PIPA validation",
        "",
        "This audit reuses the frozen configuration and performs no parameter selection.",
        "No test-set metric is computed or reported.",
        "",
        "## Headline",
        "",
        f"- Accuracy: {headline['base_accuracy']:.4f}% -> {headline['corrected_accuracy']:.4f}% "
        f"({headline['delta_pt']:+.4f} pt).",
        f"- Alternative proposals / committed changes: {headline['proposal_pairs']} / "
        f"{headline['committed_pairs']} pairs.",
        f"- Proposal fix / break / net: {proposal_fixes} / {proposal_breaks} / "
        f"{proposal_fixes - proposal_breaks}; proposal precision: "
        f"{100.0 * headline['proposal_correction_precision']:.2f}%.",
        f"- Fix / break / net: {fixes} / {breaks} / {fixes - breaks} edge instances.",
        f"- Correction precision `fix/(fix+break)`: "
        f"{100.0 * headline['correction_precision']:.2f}%.",
        "",
        "## Coverage funnel",
        "",
        "| Stage | Pairs | Pair rate | Covered wrong edges | Wrong-edge coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in result["coverage_funnel"].items():
        lines.append(
            f"| {name} | {values['pairs']} | {100.0 * values['pair_rate']:.2f}% | "
            f"{values['covered_base_wrong_edges']} | "
            f"{100.0 * values['wrong_edge_coverage']:.2f}% |"
        )
    lines.extend([
        "",
        "## Committed changes by structural context",
        "",
        "| Context | Pairs | Fix | Break | Neutral | Net | Precision |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for context, values in result["context_breakdown"].items():
        lines.append(
            f"| {context} | {values.get('pairs', 0)} | {values.get('fix', 0)} | "
            f"{values.get('break', 0)} | {values.get('neutral', 0)} | "
            f"{values['net']} | {100.0 * values['correction_precision']:.2f}% |"
        )
    lines.extend([
        "",
        "## Committed relation transitions",
        "",
        "| Old -> new | Pairs | Fix | Break | Neutral | Net |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for item in result["committed_transitions"]:
        lines.append(
            f"| {item['old']} -> {item['new']} | {item.get('pairs', 0)} | "
            f"{item.get('fix', 0)} | {item.get('break', 0)} | "
            f"{item.get('neutral', 0)} | {item['net']} |"
        )
    lines.extend([
        "",
        "## Largest baseline relation confusions",
        "",
        "| Ground truth | GoH prediction | Wrong edges |",
        "|---|---|---:|",
    ])
    for item in result["top_base_confusions"][:10]:
        lines.append(
            f"| {item['ground_truth']} | {item['prediction']} | {item['edges']} |"
        )
    lines.extend([
        "",
        "## Largest wrong structural proposals",
        "",
        "| Ground truth | Structural proposal | Wrong edges |",
        "|---|---|---:|",
    ])
    for item in result["top_unresolved_proposal_confusions"][:10]:
        lines.append(
            f"| {item['ground_truth']} | {item['proposal']} | {item['edges']} |"
        )
    lines.extend([
        "",
        "## Metric definitions",
        "",
        "- `alternative_proposal`: the frozen structural score prefers a candidate different from GoH.",
        "- `committed_change`: blending actually changes the GoH prediction.",
        "- `correction precision`: fix / (fix + break); neutral changed edges are reported separately.",
        "- `wrong-edge coverage`: baseline-wrong edge instances belonging to pairs present at that stage.",
    ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"headline": headline, "coverage_funnel": result["coverage_funnel"],
                      "context_breakdown": result["context_breakdown"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
