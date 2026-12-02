"""Conservative semantic ablation for the paper's triangle correction."""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
import experiment_candidate_hypergraph_rule_correction as tri
import experiment_related_pair_consensus as rpc
from experiments.experiment_gpcc import _load_cache


VARIANTS = ("original", "head_consensus", "semantic_core",
            "semantic_consensus", "hyperedge_grounded", "grounded_consensus")
GRID = [
    {"beta": beta, "margin": margin}
    for beta in (0.10, 0.15, 0.20, 0.30)
    for margin in (0.10, 0.20, 0.40)
]


def _grounded(key, hit, cache):
    pkg = cache.get(key) or {}
    target = set(str(x) for x in key[1])
    third = str(hit.get("third"))
    for edge in (pkg.get("hypergraph_view") or {}).get("selected_hyperedges") or []:
        persons = set(str(x) for x in edge.get("shared_persons", []))
        if int(edge.get("order", 0)) >= 3 and target | {third} <= persons:
            return True
    return False


def _filter_hits(key, hits, variant, cache):
    selected = list(hits)
    if variant in ("semantic_core", "semantic_consensus"):
        def semantic_safe(hit):
            body = tuple(int(x) for x in hit.get("body", []))
            head = int(hit["head"])
            same_relation = len(body) == 2 and body[0] == body[1] == head
            family_closure = (body == (0, 0) and head == 5) or (set(body) == {0, 5} and head == 0)
            return same_relation or family_closure
        selected = [h for h in selected if semantic_safe(h)]
    if variant in ("hyperedge_grounded", "grounded_consensus"):
        selected = [h for h in selected if _grounded(key, h, cache)]
    if variant in ("head_consensus", "semantic_consensus", "grounded_consensus"):
        by_head = defaultdict(list)
        for hit in selected:
            by_head[int(hit["head"])].append(hit)
        selected = [h for vals in by_head.values() if len({str(x["third"]) for x in vals}) >= 2 for h in vals]
    return selected


def apply(rows, cache, variant, beta, margin):
    out = {}
    for key, row in rows.items():
        scores = {int(k): float(v) for k, v in (row.get("hyper_scores") or {}).items()}
        hits = _filter_hits(key, row.get("rule_hits") or [], variant, cache)
        support = Counter()
        for hit in hits:
            support[int(hit["head"])] += float(hit["weight"])
        applied = bool(support) and float(row.get("hyper_margin", 0.0)) <= margin
        corrected = dict(scores)
        if applied:
            z = sum(support.values()) or 1.0
            for label, value in support.items():
                corrected[label] = corrected.get(label, 0.0) + beta * value / z
        pred = max(corrected, key=lambda c: (corrected[c], -c)) if corrected else None
        out[key] = {**row, "corrected_pred": pred, "rule_applied": applied,
                    "semantic_hits": hits}
    return out


def metrics(rows):
    acc = tri._accuracy(rows, "corrected_pred")
    shift = tri._shift(rows)
    return {**acc, **shift,
            "applied_pairs": sum(bool(r.get("rule_applied")) for r in rows.values())}


def exact_mcnemar(fixes, breaks):
    n = fixes + breaks
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(fixes, breaks) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def album_bootstrap(rows, repeats=5000, seed=42):
    by_album = defaultdict(list)
    for (album, _), row in rows.items():
        by_album[album].append(row)
    albums = sorted(by_album)
    rng = random.Random(seed)
    deltas = []
    for _ in range(repeats):
        correct_before = correct_after = total = 0
        for _ in albums:
            album = albums[rng.randrange(len(albums))]
            for row in by_album[album]:
                for gt in row.get("gt", []):
                    total += 1
                    correct_before += int(row.get("hyper_pred") == gt)
                    correct_after += int(row.get("corrected_pred") == gt)
        deltas.append(100.0 * (correct_after - correct_before) / total if total else 0.0)
    ordered = sorted(deltas)
    lo = ordered[int(0.025 * repeats)]
    hi = ordered[min(repeats - 1, int(0.975 * repeats))]
    p = min(1.0, 2.0 * min(sum(x <= 0 for x in deltas) / repeats,
                            sum(x >= 0 for x in deltas) / repeats))
    return {"delta_ci95": [lo, hi], "cluster_bootstrap_p": p,
            "repeats": repeats, "unit": "album"}


def main():
    traced = rpc._setup()
    rule_index, _ = tri._load_rules()
    rows = {name: tri._attach_rule_hits(data, tri._rule_hits(data, rule_index))
            for name, data in traced.items() if name in ("val", "test")}
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    caches = {name: _load_cache(splits[name])[1] for name in ("val", "test")}
    base = {name: tri._accuracy(rows[name], "hyper_pred") for name in rows}
    results = []
    for variant in VARIANTS:
        catalog = []
        for cfg in GRID:
            val_out = apply(rows["val"], caches["val"], variant, cfg["beta"], cfg["margin"])
            catalog.append({**cfg, **metrics(val_out)})
        selected = max(catalog, key=lambda x: (x["accuracy"], x["attempt_precision"], -x["break_edges"], -x["applied_pairs"]))
        test_out = apply(rows["test"], caches["test"], variant, selected["beta"], selected["margin"])
        test = metrics(test_out)
        test["delta_pt"] = test["accuracy"] - base["test"]["accuracy"]
        test["mcnemar_p"] = exact_mcnemar(test["fix_edges"], test["break_edges"])
        test.update(album_bootstrap(test_out))
        results.append({"variant": variant, "selected": {k: selected[k] for k in ("beta", "margin")},
                        "validation": selected, "test": test})
    report = {"protocol": "exploratory semantic ablation; validation selection; frozen test per variant",
              "baseline": base, "variants": results, "candidate_closed": True,
              "multiple_testing_note": "six exploratory variants; raw-edge McNemar is descriptive; album bootstrap accounts for clustered repeats"}
    out = settings.ensure_outputs("phase10")
    (out / "triangle_semantic_ablation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Triangle semantic ablation", "", f"GoH baseline: {base['test']['accuracy']:.3f}%", "",
             "| variant | val acc | test acc | delta | fix/break | precision | album 95% CI | bootstrap p |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for item in results:
        v, t = item["validation"], item["test"]
        ci = t["delta_ci95"]
        lines.append(f"| {item['variant']} | {v['accuracy']:.3f}% | {t['accuracy']:.3f}% | {t['delta_pt']:+.3f}pt | {t['fix_edges']}/{t['break_edges']} | {100*t['attempt_precision']:.1f}% | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {t['cluster_bootstrap_p']:.4f} |")
    (out / "triangle_semantic_ablation.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
