"""Read-only coverage and oracle audit for GoH structural correction.

This script separates pair-level structural availability from edge-instance
coverage.  Train labels are used only to mine the frozen composition table;
validation/test labels are read only when computing audit metrics.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as rpc
from experiments.experiment_gpcc import _load_cache


ARTIFACT = ROOT / "outputs" / "phase10" / "cycle_hyperedge_constraint.json"
OUT = ROOT / "outputs" / "phase10" / "agent_coverage_ceiling"


def _pair_best_correct(row, labels):
    counts = Counter(int(x) for x in (row.get("gt") or []))
    return max((counts.get(int(label), 0) for label in labels), default=0)


def _accuracy(correct, total):
    return {
        "correct": correct,
        "total": total,
        "accuracy_pct": 100.0 * correct / total if total else 0.0,
    }


def _observed_action(stored_item, base_wrong_edges, base_accuracy_pct):
    fixes = int(stored_item["fix_edges"])
    breaks = int(stored_item["break_edges"])
    attempts = fixes + breaks
    accuracy = float(stored_item["accuracy"])
    return {
        "accuracy_pct": accuracy,
        "delta_vs_base_pt": accuracy - base_accuracy_pct,
        "fix_edges": fixes,
        "break_edges": breaks,
        "net_edges": fixes - breaks,
        "correction_precision": fixes / attempts if attempts else 0.0,
        "wrong_edge_fix_recall": fixes / base_wrong_edges if base_wrong_edges else 0.0,
        "changed_pairs": int(stored_item["changed_pairs"]),
    }


def _audit_split(rows, paths, profiles):
    total_edges = 0
    base_correct = 0
    wrong_edges = 0
    pair_count = len(rows)
    wrong_pairs = 0

    edge_counts = Counter()
    pair_counts = Counter()

    oracle_correct = Counter()
    positive_gain_pairs = Counter()

    for key, row in rows.items():
        gt_values = [int(x) for x in (row.get("gt") or [])]
        if not gt_values:
            continue
        base = row.get("hyper_pred")
        candidates = {int(x) for x in (row.get("candidate_labels") or [])}
        profile = profiles.get(key) or {}
        raw_paths = paths.get(key) or []
        branches = profile.get("branches") or []
        supported_heads = {int(x) for x in (profile.get("supported_heads") or [])}
        positive_heads = {
            int(label) for label, score in (profile.get("scores") or {}).items()
            if float(score) > 0
        }
        branch_positive_counts = Counter()
        for branch in branches:
            for label, score in (branch.get("scores") or {}).items():
                branch_positive_counts[int(label)] += int(float(score) > 0)
        multi_positive_heads = {
            label for label, count in branch_positive_counts.items() if count >= 2
        }

        facts = {
            "raw_context": bool(raw_paths),
            "eligible_context": bool(branches),
            "multi_independent_context": len(branches) >= 2,
        }
        for name, value in facts.items():
            pair_counts[name] += int(value)

        counts = Counter(gt_values)
        n_edges = len(gt_values)
        base_pair_correct = counts.get(base, 0)
        pair_wrong_edges = n_edges - base_pair_correct
        total_edges += n_edges
        base_correct += base_pair_correct
        wrong_edges += pair_wrong_edges
        wrong_pairs += int(pair_wrong_edges > 0)

        if pair_wrong_edges:
            pair_counts["wrong_pair_raw_context"] += int(facts["raw_context"])
            pair_counts["wrong_pair_eligible_context"] += int(facts["eligible_context"])
            pair_counts["wrong_pair_multi_independent_context"] += int(
                facts["multi_independent_context"]
            )

        for gt in gt_values:
            if base == gt:
                continue
            edge_counts["raw_context"] += int(facts["raw_context"])
            edge_counts["correct_candidate"] += int(gt in candidates)
            edge_counts["path_and_correct_candidate"] += int(
                facts["raw_context"] and gt in candidates
            )
            edge_counts["eligible_context"] += int(facts["eligible_context"])
            edge_counts["multi_independent_context"] += int(
                facts["multi_independent_context"]
            )
            edge_counts["correct_candidate_supported_head"] += int(
                gt in supported_heads
            )
            edge_counts["correct_candidate_positive_score"] += int(
                gt in positive_heads
            )
            edge_counts["correct_candidate_multi_positive"] += int(
                gt in multi_positive_heads
            )

        choices = {
            "base": ({int(base)} if base is not None else set()),
            "candidate": candidates | ({int(base)} if base is not None else set()),
            "path_candidate": (
                candidates | ({int(base)} if base is not None else set())
                if facts["raw_context"] else ({int(base)} if base is not None else set())
            ),
            "eligible_candidate": (
                candidates | ({int(base)} if base is not None else set())
                if facts["eligible_context"] else ({int(base)} if base is not None else set())
            ),
            "supported_head_action": supported_heads | ({int(base)} if base is not None else set()),
            "positive_score_action": positive_heads | ({int(base)} if base is not None else set()),
            "multi_positive_action": multi_positive_heads | ({int(base)} if base is not None else set()),
            "single_pair_label": set(counts),
        }
        for name, labels in choices.items():
            correct = _pair_best_correct(row, labels)
            oracle_correct[name] += correct
            positive_gain_pairs[name] += int(correct > base_pair_correct)

    edge_coverage = {
        name: {
            "count": count,
            "denominator_wrong_edges": wrong_edges,
            "rate": count / wrong_edges if wrong_edges else 0.0,
        }
        for name, count in sorted(edge_counts.items())
    }
    pair_coverage = {
        "all_pairs": {
            name: {"count": pair_counts[name], "denominator": pair_count,
                   "rate": pair_counts[name] / pair_count if pair_count else 0.0}
            for name in ("raw_context", "eligible_context", "multi_independent_context")
        },
        "pairs_with_at_least_one_wrong_edge": {
            name.removeprefix("wrong_pair_"): {
                "count": pair_counts[name], "denominator": wrong_pairs,
                "rate": pair_counts[name] / wrong_pairs if wrong_pairs else 0.0,
            }
            for name in (
                "wrong_pair_raw_context", "wrong_pair_eligible_context",
                "wrong_pair_multi_independent_context",
            )
        },
    }
    oracles = {}
    for name, correct in oracle_correct.items():
        item = _accuracy(correct, total_edges)
        item["delta_vs_base_pt"] = 100.0 * (correct - base_correct) / total_edges
        item["pairs_with_positive_gain"] = positive_gain_pairs[name]
        oracles[name] = item

    return {
        "unit_note": (
            "pair is one album/person-pair query; edge is one annotated relation "
            "instance in row.gt. A pair can contain multiple edge instances."
        ),
        "counts": {
            "pairs": pair_count,
            "pairs_with_at_least_one_wrong_edge": wrong_pairs,
            "edge_instances": total_edges,
            "base_correct_edges": base_correct,
            "base_wrong_edges": wrong_edges,
            "base_accuracy_pct": 100.0 * base_correct / total_edges if total_edges else 0.0,
        },
        "wrong_edge_coverage": edge_coverage,
        "pair_coverage": pair_coverage,
        "oracles": oracles,
    }


def _pct(item):
    denominator = item.get("denominator_wrong_edges")
    if denominator is None:
        denominator = item["denominator"]
    return f"{100.0 * item['rate']:.2f}% ({item['count']}/{denominator})"


def _markdown(report):
    lines = [
        "# GSCC coverage and correction-ceiling audit",
        "",
        "## Protocol",
        "",
        "- The train split alone mines the relation-composition table.",
        "- Structural paths exclude the target edge and outputs remain in the existing MLLM candidate set.",
        "- The stored validation-selected profile configuration is reused; this audit performs no parameter search.",
        "- Validation is the primary diagnostic. Test numbers are a read-only audit because this test set has already been inspected repeatedly.",
        "- Coverage uses GoH predictions/candidates and frozen train rules. Ground truth is used only to score coverage and compute oracle bounds.",
        "",
        "## Denominators",
        "",
        "A **pair** is one album/person-pair query. An **edge instance** is one entry in that pair's `gt` list; one pair may therefore contribute multiple edge instances. Wrong-edge coverage always divides by GoH-wrong edge instances. Pair coverage is reported separately and must not be substituted for edge coverage.",
        "",
    ]
    for split in ("validation", "test_audit_only"):
        data = report[split]
        c = data["counts"]
        title = "Validation (primary)" if split == "validation" else "Test (audit only)"
        lines += [
            f"## {title}", "",
            f"GoH: {c['base_accuracy_pct']:.2f}% ({c['base_correct_edges']}/{c['edge_instances']}); wrong edges: {c['base_wrong_edges']}; pairs with at least one wrong edge: {c['pairs_with_at_least_one_wrong_edge']}/{c['pairs']}.",
            "",
            "### Wrong-edge funnel", "",
            "| Stage | Coverage | Meaning |",
            "|---|---:|---|",
        ]
        labels = [
            ("raw_context", "at least one target-excluded 2/3-hop context"),
            ("correct_candidate", "ground truth is in the target MLLM candidate set"),
            ("path_and_correct_candidate", "both a raw context and the correct candidate exist"),
            ("eligible_context", "at least one context matches a frozen train rule"),
            ("multi_independent_context", "at least two deduplicated eligible contexts exist"),
            ("correct_candidate_supported_head", "correct candidate is a peak head of at least one fired rule"),
            ("correct_candidate_positive_score", "correct candidate receives positive aggregate structural contrast"),
            ("correct_candidate_multi_positive", "at least two independent eligible contexts positively support the correct candidate"),
        ]
        for key, meaning in labels:
            lines.append(f"| `{key}` | {_pct(data['wrong_edge_coverage'][key])} | {meaning} |")
        lines += ["", "### Pair-level structural availability", "",
                  "| Population | Raw context | Eligible context | >=2 independent eligible contexts |",
                  "|---|---:|---:|---:|"]
        for pop, name in (("all_pairs", "all pairs"),
                          ("pairs_with_at_least_one_wrong_edge", "pairs containing a GoH error")):
            x = data["pair_coverage"][pop]
            lines.append(f"| {name} | {_pct(x['raw_context'])} | {_pct(x['eligible_context'])} | {_pct(x['multi_independent_context'])} |")
        lines += ["", "### Pair-decision oracle ladder", "",
                  "| Action set available to an oracle | Accuracy | Delta vs GoH | Positive-gain pairs |",
                  "|---|---:|---:|---:|"]
        order = ("base", "path_candidate", "eligible_candidate", "supported_head_action",
                 "positive_score_action", "multi_positive_action", "candidate",
                 "single_pair_label")
        for key in order:
            x = data["oracles"][key]
            lines.append(f"| `{key}` | {x['accuracy_pct']:.2f}% ({x['correct']}/{x['total']}) | {x['delta_vs_base_pt']:+.2f}pt | {x['pairs_with_positive_gain']} |")
        observed = data["observed_frozen_rerank"]
        lines += ["", "### Frozen reranker result", "",
                  f"Accuracy {observed['accuracy_pct']:.2f}% ({observed['delta_vs_base_pt']:+.2f}pt): "
                  f"{observed['fix_edges']} fixes / {observed['break_edges']} breaks, "
                  f"net {observed['net_edges']} edges, correction precision "
                  f"{100*observed['correction_precision']:.2f}%, and wrong-edge fix recall "
                  f"{100*observed['wrong_edge_fix_recall']:.2f}%.", ""]
    lines += [
        "## Interpretation", "",
        "The candidate oracle is not an attainable model result: it uses labels to choose the best candidate per pair. Likewise, structural action oracles use labels only to choose among the actions exposed by the frozen structure. They locate the bottleneck but cannot be reported as accuracy improvements.",
        "",
        "`supported_head_action` is the strictest useful rule-action ceiling here: the alternative must be both candidate-closed and an actual peak head of a fired train rule. `positive_score_action` is broader because any positive candidate-specific contrast can be selected. `multi_positive_action` tests whether requiring two independently deduplicated contexts leaves enough coverage.",
        "",
        "A 2-point test gain would require 72 net corrected edge instances out of 3,598. Feasibility requires both an action ceiling above 72 and a non-oracle selector whose fixes minus breaks reach 72; coverage alone does not establish either condition.",
    ]
    return "\n".join(lines) + "\n"


def main():
    stored = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    profile_config = stored["selected"]["profile_config"]

    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            raw = cache.get(key) or {}
            view = raw.get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []

    paths = {
        split: chc.enumerate_cycle_paths(data[split], max_hops=3)
        for split in ("train", "val", "test")
    }
    rules, prior = chc.mine_composition_rules(data["train"], paths["train"])
    profiles = {
        split: chc.build_cycle_profile(
            data[split], paths[split], rules, prior, **profile_config
        )
        for split in ("val", "test")
    }

    validation = _audit_split(data["val"], paths["val"], profiles["val"])
    test = _audit_split(data["test"], paths["test"], profiles["test"])
    validation["observed_frozen_rerank"] = _observed_action(
        stored["validation"], validation["counts"]["base_wrong_edges"],
        validation["counts"]["base_accuracy_pct"],
    )
    test["observed_frozen_rerank"] = _observed_action(
        stored["test"], test["counts"]["base_wrong_edges"],
        test["counts"]["base_accuracy_pct"],
    )
    report = {
        "protocol": {
            "primary_split": "validation",
            "test_status": "audit only; no tuning or selection",
            "rule_source": "train ground truth only",
            "inference_sources": "frozen GoH scores/candidates and target-excluded contexts",
            "candidate_closed": True,
            "target_edge_excluded": True,
            "profile_config_source": str(ARTIFACT),
            "profile_config": profile_config,
            "rule_count": len(rules),
        },
        "validation": validation,
        "test_audit_only": test,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage_ceiling.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "coverage_ceiling.md").write_text(_markdown(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
