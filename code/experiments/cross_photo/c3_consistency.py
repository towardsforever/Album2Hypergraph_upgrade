# -*- coding: utf-8 -*-
"""C3: is there measurable "logic consistency", and does GoHC improve it?

Metric: triple relation-composition compatibility.

  * Mine a relation-triple table from **training GT**:
        N3[(c1,c2,c3)] over person triples (u<v<w) with all three pairs annotated.
        P(c1 | c2,c3) = (N3 + alpha*pi(c1)) / (N2[(c2,c3)] + alpha)
  * On test, build the predicted album graph for GoH / path GoHC / related-pair /
    full GoHC, enumerate triples with all three pairs predicted, and mark a
    triple as violating if some target relation has P < tau and the context is
    supported (N2 >= min_support).  GT triples give the floor.
  * Report violation rate (GoH vs GoHC), correction of violating triples, and
    pair-level fix/break among violating triples.

Run:
    python Album2Hypergraph_v2/experiments/cross_photo/c3_consistency.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from common import OUT_DIR, write_json
from config import settings

REPO = Path(__file__).resolve().parents[4]   # main_84.77
PRED_PATH = REPO / "results" / "phase10" / "cycle_related_union_test.json"
NC = 16
ALPHA = 1.0
TAU = 0.05
MIN_SUPPORT = 5
MIN_N2 = 3


def _load_gt_graphs(album_set):
    """album -> {pair: gt_majority}, from raw jsonl."""
    votes = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    with settings.PIPA_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            aid = str(d["album_id"])
            if aid not in album_set:
                continue
            pair = tuple(sorted((str(d["person1_id"]), str(d["person2_id"]))))
            key = (aid, str(d["photo_id"]), pair)
            if key in seen:
                continue
            seen.add(key)
            gt = d.get("ground_truth")
            if isinstance(gt, int):
                votes[aid][pair][gt] += 1
    out = {}
    for aid, pairs in votes.items():
        out[aid] = {p: c.most_common(1)[0][0] for p, c in pairs.items()}
    return out


def _load_predictions(field):
    """(album,pair) -> predicted label for a given field."""
    with PRED_PATH.open("r", encoding="utf-8") as f:
        doc = json.load(f)
    out = {}
    for row in doc["instance_predictions"]:
        key = (str(row["album"]), tuple(sorted(map(str, row["pair"]))))
        val = row.get(field)
        if isinstance(val, int):
            out[key] = val
    return out


def _album_graph(pair_labels):
    g = defaultdict(dict)
    for (aid, pair), lab in pair_labels.items():
        g[aid][pair] = lab
    return g


def _triples(graph):
    """Yield (album, (u,v,w), (c_uv,c_uw,c_vw)) for complete triples."""
    for aid, pairs in graph.items():
        persons = sorted({p for pair in pairs for p in pair})
        for u, v, w in combinations(persons, 3):
            p_uv = (u, v) if (u, v) in pairs else (v, u)
            p_uw = (u, w) if (u, w) in pairs else (w, u)
            p_vw = (v, w) if (v, w) in pairs else (w, v)
            if p_uv not in pairs or p_uw not in pairs or p_vw not in pairs:
                continue
            yield aid, (u, v, w), (pairs[p_uv], pairs[p_uw], pairs[p_vw])


def _mine_table(train_graph):
    n3 = Counter()
    n2 = Counter()
    n1 = Counter()
    total = 0
    for _aid, _tri, (c1, c2, c3) in _triples(train_graph):
        n3[(c1, c2, c3)] += 1
        n2[(c2, c3)] += 1
        n2[(c1, c3)] += 1
        n2[(c1, c2)] += 1
        n1[c1] += 1
        n1[c2] += 1
        n1[c3] += 1
        total += 3
    pi = {c: n1[c] / max(1, total) for c in range(NC)}
    return {"n3": n3, "n2": n2, "pi": pi, "n_triples": sum(n3.values())}


def _violations(graph, table):
    """Return per-triple records with violation flags."""
    n3, n2, pi = table["n3"], table["n2"], table["pi"]
    rows = []
    for aid, tri, (c1, c2, c3) in _triples(graph):
        # targets: (c1 | c2,c3), (c2 | c1,c3), (c3 | c1,c2)
        checks = [
            (c1, (c2, c3)),
            (c2, (c1, c3)),
            (c3, (c1, c2)),
        ]
        covered = 0
        viol = 0
        min_p = 1.0
        for target, ctx in checks:
            sup = n2.get(ctx, 0)
            if sup < MIN_N2:
                continue
            covered += 1
            p = (n3.get((target, ctx[0], ctx[1]), 0) + ALPHA * pi.get(target, 0.0)) / (sup + ALPHA)
            min_p = min(min_p, p)
            if p < TAU and sup >= MIN_SUPPORT:
                viol += 1
        rows.append({
            "album": aid, "triple": tri, "labels": (c1, c2, c3),
            "covered": covered, "viol": viol, "min_p": min_p,
        })
    return rows


def _summarize(rows):
    covered = [r for r in rows if r["covered"] > 0]
    violating = [r for r in covered if r["viol"] > 0]
    return {
        "triples_total": len(rows),
        "triples_covered": len(covered),
        "coverage": len(covered) / max(1, len(rows)),
        "violating_triples": len(violating),
        "violation_rate_covered": len(violating) / max(1, len(covered)),
        "violation_rate_all": len(violating) / max(1, len(rows)),
    }


def main():
    splits = json.load(open(settings.CONFIG_DIR / "splits.json", encoding="utf-8"))
    train_albums = {str(a) for a in splits["train"]}
    test_albums = {str(a) for a in splits["test"]}

    print("[C3] loading GT ...", flush=True)
    gt_all = _load_gt_graphs(train_albums | test_albums)
    train_graph = {a: gt_all[a] for a in train_albums if a in gt_all}
    test_gt_graph = {a: gt_all[a] for a in test_albums if a in gt_all}
    table = _mine_table(train_graph)
    print("  train triples:", table["n_triples"], flush=True)

    fields = {
        "GT": None,
        "album_top3_pooling": "album_top3_pooling",
        "GoH": "goh",
        "path_GoHC": "path_gohc",
        "related_pair": "related_pair",
        "full_GoHC": "full_gohc_union",
    }
    result = {
        "protocol": {
            "table": "train GT relation triples, alpha=%.1f, tau=%.2f, min_support=%d, min_n2=%d"
                     % (ALPHA, TAU, MIN_SUPPORT, MIN_N2),
            "metric": "fraction of covered test triples with at least one low-probability target",
        },
        "table_size": {"n3_patterns": len(table["n3"]), "n_triples": table["n_triples"]},
        "fields": {},
    }
    rows_by_field = {}
    for name, field in fields.items():
        if name == "GT":
            graph = test_gt_graph
        else:
            graph = _album_graph(_load_predictions(field))
        rows = _violations(graph, table)
        rows_by_field[name] = rows
        result["fields"][name] = _summarize(rows)
        print("  %-18s violation %.4f (covered %d/%d)" % (
            name, result["fields"][name]["violation_rate_covered"],
            result["fields"][name]["triples_covered"], result["fields"][name]["triples_total"]),
            flush=True)

    # correction analysis: GoH-violating triples -> full GoHC
    goh_rows = {(r["album"], r["triple"]): r for r in rows_by_field["GoH"]}
    full_rows = {(r["album"], r["triple"]): r for r in rows_by_field["full_GoHC"]}
    pred_goh = _load_predictions("goh")
    pred_full = _load_predictions("full_gohc_union")
    fixed = still = 0
    changed_pairs = fixed_pairs = break_pairs = 0
    for key, r in goh_rows.items():
        if r["viol"] == 0 or r["covered"] == 0:
            continue
        fr = full_rows.get(key)
        if fr is None:
            continue
        if fr["viol"] == 0:
            fixed += 1
        else:
            still += 1
        tri = key[1]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            pair = tuple(sorted((tri[i], tri[j])))
            pk = (key[0], pair)
            a, b = pred_goh.get(pk), pred_full.get(pk)
            if a != b:
                changed_pairs += 1
                # pair-level correctness against test GT majority
                gt = test_gt_graph.get(key[0], {}).get(pair)
                if gt is not None:
                    if a != gt and b == gt:
                        fixed_pairs += 1
                    elif a == gt and b != gt:
                        break_pairs += 1
    result["correction"] = {
        "goh_violating_triples": fixed + still,
        "fixed_by_full_gohc": fixed,
        "still_violating": still,
        "triple_fix_rate": fixed / max(1, fixed + still),
        "changed_pairs_in_violating_triples": changed_pairs,
        "pair_fix": fixed_pairs,
        "pair_break": break_pairs,
        "pair_precision": fixed_pairs / max(1, fixed_pairs + break_pairs),
    }

    # pair-level: how many pairs participate in >=1 violating triple
    pair_viol = defaultdict(int)
    for r in rows_by_field["GoH"]:
        if r["covered"] == 0 or r["viol"] == 0:
            continue
        tri = r["triple"]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            pair_viol[(r["album"], tuple(sorted((tri[i], tri[j]))))] += 1
    result["pair_level"] = {
        "pairs_in_violating_triples": len(pair_viol),
        "max_violations_per_pair": max(pair_viol.values()) if pair_viol else 0,
    }

    result["runtime_note"] = "no training; table mined from train GT"
    write_json("C3_results.json", result)

    print("\n=== C3 summary ===")
    for name in fields:
        f = result["fields"][name]
        print("%-18s covered %4d/%4d  violation %.4f" % (
            name, f["triples_covered"], f["triples_total"], f["violation_rate_covered"]))
    print("GoH violating triples:", result["correction"]["goh_violating_triples"],
          "fixed by GoHC:", result["correction"]["fixed_by_full_gohc"],
          "fix rate:", round(result["correction"]["triple_fix_rate"], 4),
          "pair precision:", round(result["correction"]["pair_precision"], 4))
    print("output:", OUT_DIR / "C3_results.json")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
