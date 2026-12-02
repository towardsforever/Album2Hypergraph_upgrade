#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Logical inconsistency metrics on txt split.

Violation: for a target with a usable order-3 path, the composition table
R(c|support labels) has a top label; target prediction != that top label is a
violation. Counts before (GoH proxy) and after (factor-graph GoHC).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from experiments import experiment_candidate_hypergraph_reliability as ch  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
import official_txt_eval as E  # noqa: E402
import official_gohc_v3_coverage as Cv  # noqa: E402
import official_gohc_v3_icm as Ic  # noqa: E402


def gt_label(row):
    gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
    return Counter(gts).most_common(1)[0][0] if gts else None


def constraint_violation(rows, paths, table, pred):
    total = viol = 0
    details = []
    for key, row in rows.items():
        gt = gt_label(row)
        if gt is None or key not in pred or pred.get(key) is None:
            continue
        best = None
        for p in paths.get(key, []):
            if int(p.get("order", 0)) != 3:
                continue
            support = tuple(tuple(s) for s in (p.get("support_keys") or []))
            if not support or any(s not in pred or pred.get(s) is None for s in support):
                continue
            body = tuple(int(pred[s]) for s in support)
            if not table.usable(body):
                continue
            support_n = table.support.get(body, 0)
            if best is None or support_n > best[0]:
                best = (support_n, body)
        if best is None:
            continue
        body = best[1]
        dist = table.posterior[body]
        mode = max(dist, key=lambda c: (dist[c], -c))
        total += 1
        if int(pred[key]) != mode:
            viol += 1
        details.append({"key": [key[0], list(key[1])], "gt": gt, "pred": int(pred[key]),
                        "mode": int(mode), "body": list(body),
                        "support": int(best[0]), "violation": bool(int(pred[key]) != mode)})
    return total, viol, details


def main():
    records = E.build_records()
    graphs = common.build_graphs(records)
    data = ch._build_nodes(graphs, mode="top3")
    data["_index"] = ch._prepare_index(data)
    pair_records = ch._records_by_pair(graphs)
    split_pairs = common.split_pairs_from_records(records)
    albums_te = {r["album"] for r in records}

    tr_records, tr_graphs, tr_data, tr_pairs, tr_splits, tr_albums = R.build_arrays()
    Xtr, ytr, _ = ch._feature_matrix(tr_data, "hypergraph", tr_albums["train"])
    Xva, yva, _ = ch._feature_matrix(tr_data, "hypergraph", tr_albums["val"])
    clf, cfg, _ = ch._fit_reliability(Xtr, ytr, Xva, yva)
    rho_test = ch._node_reliability_map(clf, data, "hypergraph", albums_te)
    rows = selective._pair_trace(data, rho_test, pair_records, split_pairs)
    goh_pred = {k: v.get("hyper_pred") for k, v in rows.items()}

    tr_rows = selective._pair_trace(tr_data, {n.node_id: 1.0 for n in tr_data["nodes"]},
                                    tr_pairs, tr_splits["train"])
    paths_tr = chc.enumerate_cycle_paths(tr_rows, max_hops=4)
    table, _ = Cv.build_table(tr_rows, paths_tr, list(tr_rows), orders=(3, 4), min_support=5)
    paths_te = chc.enumerate_cycle_paths(rows, max_hops=4)

    fg_pred, nf, chg = Ic.icm(rows, paths_te, table, 0.10, 2.0, orders=(3, 4), limit=4)

    out = {"records": len(records), "pairs": len(rows), "scorer": cfg, "table_bodies": len(table.posterior)}
    for name, pred in (("goh", goh_pred), ("factor_gohc", fg_pred)):
        total, viol, details = constraint_violation(rows, paths_te, table, pred)
        out[name] = {"constrained_targets": total, "violations": viol,
                     "violation_rate": 100 * viol / total if total else 0.0}
        if name == "goh":
            out["goh_details"] = details
        else:
            out["factor_details"] = details

    # repair precision: changed targets that were violating and become consistent
    gd = {(x["key"][0], tuple(x["key"][1])): x for x in out["goh_details"]}
    fd = {(x["key"][0], tuple(x["key"][1])): x for x in out["factor_details"]}
    changed = fixed_viol = new_viol = 0
    for k in set(gd) & set(fd):
        old, new = gd[k], fd[k]
        if old["pred"] == new["pred"]:
            continue
        changed += 1
        if old["violation"] and not new["violation"]:
            fixed_viol += 1
        if not old["violation"] and new["violation"]:
            new_viol += 1
    out["repair"] = {"changed": changed, "fixed_violation": fixed_viol,
                     "new_violation": new_viol,
                     "violation_precision": fixed_viol / changed if changed else 0.0}
    p = ROOT / "analysis" / "official_split" / "logical_inconsistency.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("goh", "factor_gohc", "repair")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
