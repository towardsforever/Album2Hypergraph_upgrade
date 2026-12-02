# -*- coding: utf-8 -*-
"""C3b: sensitivity + family subset check for the composition-consistency metric.

C3 showed GT violating the train triple table 26.65% of the time, which means
the table is not a valid "logic" model at tau=0.05 / min_support=5.  This script
checks whether a stricter table / narrower relation family yields a meaningful
metric:

  - tau in {0.01, 0.02, 0.05}, min_support in {5, 10, 20};
  - top-1 agreement of the table on held-out GT triples;
  - family-only subset (parent/grandparent/siblings/lovers);
  - GoH vs path/full GoHC on each setting.

Run:
    python Album2Hypergraph_v2/experiments/cross_photo/c3b_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations

from common import OUT_DIR, write_json
from c3_consistency import (
    _album_graph, _load_gt_graphs, _load_predictions, _mine_table, _triples,
)
from config import settings
from pathlib import Path

NC = 16
ALPHA = 1.0
FAMILY = {0, 1, 2, 3, 5, 7}  # father/mother/grandpa/grandma/siblings/lovers


def _violations(graph, table, tau, min_support, min_n2, label_filter=None):
    n3, n2, pi = table["n3"], table["n2"], table["pi"]
    rows = []
    for aid, tri, (c1, c2, c3) in _triples(graph):
        if label_filter is not None and not all(c in label_filter for c in (c1, c2, c3)):
            continue
        checks = [(c1, (c2, c3)), (c2, (c1, c3)), (c3, (c1, c2))]
        covered = viol = 0
        min_p = 1.0
        for target, ctx in checks:
            sup = n2.get(ctx, 0)
            if sup < min_n2:
                continue
            covered += 1
            p = (n3.get((target, ctx[0], ctx[1]), 0) + ALPHA * pi.get(target, 0.0)) / (sup + ALPHA)
            min_p = min(min_p, p)
            if p < tau and sup >= min_support:
                viol += 1
        rows.append({"album": aid, "triple": tri, "labels": (c1, c2, c3),
                     "covered": covered, "viol": viol, "min_p": min_p})
    return rows


def _summ(rows):
    cov = [r for r in rows if r["covered"] > 0]
    v = [r for r in cov if r["viol"] > 0]
    return {"total": len(rows), "covered": len(cov),
            "violation_rate": len(v) / max(1, len(cov))}


def _top1_agreement(graph, table, min_n2=3):
    """On GT triples: is the target the argmax of P(c|other two)?"""
    n3, n2, pi = table["n3"], table["n2"], table["pi"]
    hit = tot = 0
    for _aid, _tri, (c1, c2, c3) in _triples(graph):
        for target, ctx in ((c1, (c2, c3)), (c2, (c1, c3)), (c3, (c1, c2))):
            sup = n2.get(ctx, 0)
            if sup < min_n2:
                continue
            scores = []
            for c in range(NC):
                p = (n3.get((c, ctx[0], ctx[1]), 0) + ALPHA * pi.get(c, 0.0)) / (sup + ALPHA)
                scores.append(p)
            tot += 1
            if int(max(range(NC), key=lambda c: scores[c])) == target:
                hit += 1
    return {"targets": tot, "top1_hits": hit, "top1_accuracy": hit / max(1, tot)}


def main():
    splits = json.load(open(settings.CONFIG_DIR / "splits.json", encoding="utf-8"))
    train_albums = {str(a) for a in splits["train"]}
    test_albums = {str(a) for a in splits["test"]}
    gt = _load_gt_graphs(train_albums | test_albums)
    train_graph = {a: gt[a] for a in train_albums if a in gt}
    test_graph = {a: gt[a] for a in test_albums if a in gt}
    table = _mine_table(train_graph)

    graphs = {
        "GT": test_graph,
        "GoH": _album_graph(_load_predictions("goh")),
        "path_GoHC": _album_graph(_load_predictions("path_gohc")),
        "related_pair": _album_graph(_load_predictions("related_pair")),
        "full_GoHC": _album_graph(_load_predictions("full_gohc_union")),
        "pooling": _album_graph(_load_predictions("album_top3_pooling")),
    }
    out = {"table": {"n3": len(table["n3"]), "triples": table["n_triples"]},
           "top1_agreement": {}, "sensitivity": [], "family": {}}

    for name, g in graphs.items():
        out["top1_agreement"][name] = _top1_agreement(g, table)
        print("top1 agreement %-12s %s" % (name, out["top1_agreement"][name]), flush=True)
    for tau in (0.01, 0.02, 0.05):
        for ms in (5, 10, 20):
            row = {"tau": tau, "min_support": ms, "rates": {}}
            for name, g in graphs.items():
                row["rates"][name] = _summ(_violations(g, table, tau, ms, 3))
            out["sensitivity"].append(row)
            print("tau=%.2f ms=%2d  " % (tau, ms) +
                  "  ".join("%s %.3f" % (n, row["rates"][n]["violation_rate"])
                            for n in ("GT", "GoH", "path_GoHC", "full_GoHC")), flush=True)

    print("\nfamily subset (all three labels in %s):" % sorted(FAMILY), flush=True)
    for tau, ms in ((0.05, 5), (0.01, 10)):
        row = {"tau": tau, "min_support": ms, "rates": {}}
        for name, g in graphs.items():
            row["rates"][name] = _summ(_violations(g, table, tau, ms, 3, FAMILY))
        out["family"]["tau%.2f_ms%d" % (tau, ms)] = row
        print("tau=%.2f ms=%d  " % (tau, ms) +
              "  ".join("%s %.3f (n=%d)" % (n, row["rates"][n]["violation_rate"],
                                            row["rates"][n]["covered"])
                        for n in ("GT", "GoH", "full_GoHC")), flush=True)

    # conditional analysis: only triples where GT itself is table-consistent
    tau, ms = 0.05, 5
    gt_rows = {(r["album"], r["triple"]): r for r in _violations(test_graph, table, tau, ms, 3)}
    goh_rows = {(r["album"], r["triple"]): r
                for r in _violations(graphs["GoH"], table, tau, ms, 3)}
    full_rows = {(r["album"], r["triple"]): r
                 for r in _violations(graphs["full_GoHC"], table, tau, ms, 3)}
    pred_goh = _load_predictions("goh")
    pred_full = _load_predictions("full_gohc_union")

    def key(r):
        return (r["album"], r["triple"])

    goh_viol_keys = [k for k, r in goh_rows.items() if r["covered"] > 0 and r["viol"] > 0]
    gt_consistent = [k for k in goh_viol_keys if not (gt_rows.get(k) or {"viol": 0})["viol"]]
    gt_inconsistent = [k for k in goh_viol_keys if (gt_rows.get(k) or {"viol": 0})["viol"] > 0]
    fixed_gtc = [k for k in gt_consistent
                 if not (full_rows.get(k) or {"viol": 1})["viol"]]
    changed = fix = brk = 0
    for k in gt_consistent:
        tri = k[1]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            pair = tuple(sorted((tri[i], tri[j])))
            pk = (k[0], pair)
            a, b = pred_goh.get(pk), pred_full.get(pk)
            if a == b:
                continue
            changed += 1
            gt_lab = test_graph.get(k[0], {}).get(pair)
            if gt_lab is not None:
                if a != gt_lab and b == gt_lab:
                    fix += 1
                elif a == gt_lab and b != gt_lab:
                    brk += 1
    out["conditional_gt_consistent"] = {
        "goh_violating_triples": len(goh_viol_keys),
        "gt_consistent_subset": len(gt_consistent),
        "gt_inconsistent_subset": len(gt_inconsistent),
        "fixed_in_gt_consistent": len(fixed_gtc),
        "fix_rate_gt_consistent": len(fixed_gtc) / max(1, len(gt_consistent)),
        "changed_pairs": changed, "pair_fix": fix, "pair_break": brk,
        "pair_precision": fix / max(1, fix + brk),
    }
    print("\nconditional (tau=0.05, ms=5):", out["conditional_gt_consistent"], flush=True)

    write_json("C3b_sensitivity.json", out)
    print("output:", OUT_DIR / "C3b_sensitivity.json")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
