"""Candidate-closed combination of semantic triangle rules and related pairs."""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]
from config import settings
import experiment_candidate_hypergraph_rule_correction as tri
import experiment_related_pair_consensus as rpc
from experiment_triangle_semantic_ablation import album_bootstrap


def semantic_hits(hits):
    out = []
    for hit in hits or []:
        body = tuple(int(x) for x in hit.get("body", [])); head = int(hit["head"])
        if (len(body) == 2 and body[0] == body[1] == head) or (body == (0, 0) and head == 5) or (set(body) == {0, 5} and head == 0):
            out.append(hit)
    return out


def apply(rows, beta, gamma, margin):
    out = {}
    for key, row in rows.items():
        scores = {int(k): float(v) for k, v in (row.get("hyper_scores") or {}).items()}
        candidates = {int(x) for x in row.get("candidate_labels") or []}
        if float(row.get("hyper_margin", 0.0)) <= margin:
            rules = Counter()
            for hit in semantic_hits(row.get("rule_hits")):
                rules[int(hit["head"])] += float(hit["weight"])
            z = sum(rules.values()) or 1.0
            for label, value in rules.items():
                if label in candidates:
                    scores[label] = scores.get(label, 0.0) + beta * value / z
            for label, value in (row.get("related_consensus") or {}).items():
                if int(label) in candidates:
                    scores[int(label)] = scores.get(int(label), 0.0) + gamma * float(value)
        pred = max(scores, key=lambda c: (scores[c], -c)) if scores else None
        out[key] = {**row, "corrected_pred": pred,
                    "rule_applied": pred != row.get("hyper_pred")}
    return out


def evaluate(rows):
    return {**tri._accuracy(rows, "corrected_pred"), **tri._shift(rows),
            "changed_pairs": sum(r["corrected_pred"] != r.get("hyper_pred") for r in rows.values())}


def main():
    traced = rpc._setup(); rules, _ = tri._load_rules()
    attached = {s: tri._attach_rule_hits(traced[s], tri._rule_hits(traced[s], rules)) for s in ("val", "test")}
    catalog = []
    val_cache = {}; test_cache = {}
    for limit in (2, 4, 8):
        val_cache[limit] = rpc._consensus(attached["val"], limit)
        test_cache[limit] = rpc._consensus(attached["test"], limit)
        for beta in (0.05, 0.10, 0.15):
            for gamma in (0.02, 0.05, 0.10):
                for margin in (0.10, 0.20):
                    row = apply(val_cache[limit], beta, gamma, margin)
                    catalog.append({"limit": limit, "beta": beta, "gamma": gamma, "margin": margin, **evaluate(row)})
    selected = max(catalog, key=lambda x: (x["accuracy"], x["attempt_precision"], -x["break_edges"], -x["changed_pairs"]))
    test_rows = apply(test_cache[selected["limit"]], selected["beta"], selected["gamma"], selected["margin"])
    test = evaluate(test_rows); base = tri._accuracy(attached["test"], "hyper_pred")
    test["delta_pt"] = test["accuracy"] - base["accuracy"]
    test.update(album_bootstrap(test_rows))
    report = {"protocol": "validation-selected semantic-core plus related-pair consensus; frozen test",
              "baseline": base, "selected": selected, "test": test,
              "candidate_closed": True, "catalog": catalog}
    out = settings.ensure_outputs("phase10")
    (out / "semantic_core_plus_consensus.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("baseline", "selected", "test", "candidate_closed")}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
