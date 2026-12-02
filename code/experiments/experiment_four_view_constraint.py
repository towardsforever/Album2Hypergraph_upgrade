"""Four-view GoH higher-order correction probe.

Views: direct evidence, support branches, candidate incidence and conflict
evidence. The correction remains closed over the MLLM candidate set.
"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
import experiment_higher_order_consistency as hoc
import experiment_related_pair_consensus as rpc
import experiment_candidate_hypergraph_rule_correction as correction
from config import settings
from config.label_maps import STR_TO_LABEL_PIPA


def _conflict_index():
    path = settings.OUTPUTS_DIR / "phase3" / "memory" / "conflict_index.json"
    if not path.exists():
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = defaultdict(set)
    for rec in doc.get("inconsistent_pairs", []):
        key = (str(rec.get("album")), tuple(sorted(str(x) for x in rec.get("pair", []))))
        for name in rec.get("relations", []):
            if name in STR_TO_LABEL_PIPA:
                out[key].add(int(STR_TO_LABEL_PIPA[name]))
    return out


def _views(rows, rules, conflicts):
    paths = hoc._collect_paths(rows, max_len=3)
    hits = hoc._rule_hits(rows, rules, max_len=3)
    out = {}
    for key, row in rows.items():
        candidates = {int(x) for x in (row.get("candidate_labels") or [])}
        direct = {int(k): float(v) for k, v in (row.get("hyper_scores") or {}).items()}
        support = defaultdict(float)
        branch_ids = defaultdict(set)
        for h in hits.get(key, []):
            head = int(h["head"])
            if not candidates or head in candidates:
                branch_id = tuple(h.get("branch_nodes", []))
                branch_ids[head].add(branch_id)
                support[head] += float(h.get("weight", 0.0))
        conflict = {int(x) for x in conflicts.get(key, set()) if not candidates or int(x) in candidates}
        out[key] = {**row, "views": {
            "direct_evidence": direct,
            "support_branches": dict(support),
            "candidate_incidence": sorted(candidates),
            "conflict_evidence": sorted(conflict),
            "branch_counts": {str(k): len(v) for k, v in branch_ids.items()},
        }}
    return out


def _apply(rows, support_weight, conflict_weight, min_branches, margin_limit):
    out = {}
    for key, row in rows.items():
        view = row["views"]
        scores = dict(view["direct_evidence"])
        candidates = set(view["candidate_incidence"])
        eligible = float(row.get("hyper_margin", 0.0)) <= margin_limit
        if eligible:
            for label, value in view["support_branches"].items():
                if int(view["branch_counts"].get(str(label), 0)) >= min_branches:
                    scores[int(label)] = scores.get(int(label), 0.0) + support_weight * float(value)
            for label in view["conflict_evidence"]:
                scores[int(label)] = max(0.0, scores.get(int(label), 0.0) - conflict_weight)
        scores = {label: value for label, value in scores.items() if not candidates or label in candidates}
        pred = max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0] if scores else None
        out[key] = {**row, "corrected_pred": pred,
                    "four_view_applied": bool(eligible and view["support_branches"])}
    return out


def main():
    traced = rpc._setup()
    raw_rules, _ = hoc._mine_rules(traced["train"], max_len=3)
    stable, _ = hoc._bootstrap_filter(traced["train"], repeats=20, min_frequency=0.8)
    rules = {k: v for k, v in raw_rules.items() if k in stable}
    conflicts = _conflict_index()
    val = _views(traced["val"], rules, conflicts)
    test = _views(traced["test"], rules, conflicts)
    catalog = []
    for support_weight in (0.03, 0.06, 0.10, 0.15, 0.20, 0.30):
        for conflict_weight in (0.0, 0.03, 0.06, 0.10):
            for min_branches in (1, 2, 3):
                for margin in (0.05, 0.10, 0.20, 0.50, 1.00):
                    candidate = _apply(val, support_weight, conflict_weight, min_branches, margin)
                    acc = correction._accuracy(candidate, "corrected_pred")
                    shift = correction._shift(candidate)
                    catalog.append({"support_weight": support_weight, "conflict_weight": conflict_weight,
                                    "min_branches": min_branches, "margin": margin, **acc, "shift": shift})
    selected = max(catalog, key=lambda x: (x["accuracy"], x["shift"]["attempt_precision"], -x["shift"]["changed_pairs"]))
    test_out = _apply(test, selected["support_weight"], selected["conflict_weight"], selected["min_branches"], selected["margin"])
    base = correction._accuracy(test, "hyper_pred")
    result = correction._accuracy(test_out, "corrected_pred")
    shift = correction._shift(test_out)
    view_stats = {name: {"pairs": len(test), "nonempty": sum(bool(r["views"][name]) for r in test.values())}
                  for name in ("direct_evidence", "support_branches", "candidate_incidence", "conflict_evidence")}
    summary = {"protocol": "four-view GoH correction; validation selected; test frozen",
               "views": ["direct_evidence", "support_branches", "candidate_incidence", "conflict_evidence"],
               "rules": {"raw": len(raw_rules), "stable": len(rules)},
               "selected": selected, "test_base": base, "test": {**result, **shift},
               "delta_pt": result["accuracy"] - base["accuracy"], "view_stats": view_stats,
               "candidate_closed": True}
    out = settings.ensure_outputs("phase10")
    (out / "four_view_constraint.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "four_view_constraint.md").write_text(
        f"# Four-view GoH constraint\n\nGoH baseline: {base['accuracy']:.2f}%\n\n"
        f"Four-view correction: {result['accuracy']:.2f}% ({summary['delta_pt']:+.2f}pt)\n\n"
        f"Fixed/broken: {shift['fix_edges']}/{shift['break_edges']}; precision: {100*shift['attempt_precision']:.1f}%.\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
