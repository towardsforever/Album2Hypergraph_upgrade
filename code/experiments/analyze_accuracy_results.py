"""Summarize frozen PIPA accuracy artifacts with uncertainty and paired shifts."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase10"


def wilson(correct, total, z=1.959963984540054):
    if not total:
        return [0.0, 0.0]
    p = correct / total
    den = 1 + z * z / total
    ctr = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return [100 * (ctr - half), 100 * (ctr + half)]


def exact_mcnemar(fix, brk):
    n = int(fix) + int(brk)
    if n == 0:
        return 1.0
    k = min(int(fix), int(brk))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main():
    hoc = json.loads((OUT / "higher_order_consistency.json").read_text(encoding="utf-8"))
    rpc = json.loads((OUT / "related_pair_consensus_results.json").read_text(encoding="utf-8"))
    combo_path = OUT / "broad_candidate_correction.json"
    combo = json.loads(combo_path.read_text(encoding="utf-8")) if combo_path.exists() else None
    rows = []
    for name, obj in (("GoH base", hoc["test_base_hypergraph"]),
                      ("Higher-order typed paths", hoc["test"]),
                      ("Related-pair consensus", rpc["test"])):
        total = int(obj["total"])
        correct = int(obj.get("correct", round(obj["accuracy"] * total / 100)))
        rows.append({"method": name, "accuracy": obj["accuracy"], "correct": correct,
                     "total": total, "wilson95": wilson(correct, total)})
    if combo:
        obj = combo["test"]
        rows.append({"method": "Independent-gated combination", "accuracy": obj["accuracy"],
                     "correct": int(obj["correct"]), "total": int(obj["total"]),
                     "wilson95": wilson(int(obj["correct"]), int(obj["total"]))})
    comparisons = [
        {"method": "Higher-order typed paths", "base": "GoH base",
         "delta_pt": hoc["test"]["delta_vs_hypergraph_pt"],
         "fix": hoc["test"]["shift"]["fix_edges"], "break": hoc["test"]["shift"]["break_edges"],
         "attempt_precision": hoc["test"]["shift"]["attempt_precision"]},
        {"method": "Related-pair consensus", "base": "GoH base",
         "delta_pt": rpc["delta_pt"], "fix": rpc["test"]["fix_edges"],
         "break": rpc["test"]["break_edges"], "attempt_precision": rpc["test"]["precision"]},
    ]
    if combo:
        comparisons.append({"method": "Independent-gated combination", "base": "GoH base",
                             "delta_pt": combo["delta_pt"], "fix": combo["test"]["fix_edges"],
                             "break": combo["test"]["break_edges"],
                             "attempt_precision": combo["test"]["attempt_precision"]})
    for row in comparisons:
        row["mcnemar_exact_p"] = exact_mcnemar(row["fix"], row["break"])
    result = {"dataset": "PIPA", "metric": "edge-level accuracy",
              "protocol": "fixed train/validation/test albums; validation-only selection",
              "methods": rows, "paired_comparisons": comparisons,
              "coverage": {
                  "higher_order_rule_hit_wrong_edge_rate": hoc["error_coverage_audit"]["wrong_edges_with_rule_hit"] / hoc["error_coverage_audit"]["base_wrong_edges"],
                  "higher_order_oracle_delta_pt": hoc["error_coverage_audit"]["oracle_max_delta_pt"],
                  "related_pair_evidence_eligible_rate": rpc["test"]["evidence_eligible_rate"],
              }}
    (OUT / "accuracy_analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Frozen PIPA Accuracy Analysis", "", "| Method | Accuracy | 95% Wilson CI | Correct/total |", "|---|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['accuracy']:.3f}% | [{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}] | {r['correct']}/{r['total']} |")
    lines += ["", "| Correction | Delta (pt) | Fix/break | Precision | Exact McNemar p |", "|---|---:|---:|---:|---:|"]
    for r in comparisons:
        lines.append(f"| {r['method']} | {r['delta_pt']:+.3f} | {r['fix']}/{r['break']} | {r['attempt_precision']:.3f} | {r['mcnemar_exact_p']:.4f} |")
    lines += ["", f"Rule-hit coverage among GoH-wrong edges: {result['coverage']['higher_order_rule_hit_wrong_edge_rate']:.3f}.",
              f"Oracle ceiling from eligible higher-order corrections: +{result['coverage']['higher_order_oracle_delta_pt']:.3f} pt."]
    (OUT / "accuracy_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
