#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run GoH / GoHC on the full txt split (4,775 unique pairs)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2")]

import common  # noqa: E402
import run_official_goh_gohc as R  # noqa: E402
from experiments import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from experiments import experiment_candidate_hypergraph_reliability as ch  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_records():
    txt = [l.split() for l in (ROOT / "data" / "PIPA" / "new_pairwise_face_eval_16.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows, seen = [], set()
    for x in txt:
        key = (x[0] + ".jpg", tuple(map(int, x[1:5])), tuple(map(int, x[5:9])))
        if key in seen:
            continue
        seen.add(key)
        rows.append((key, x))
    full = {r["edge_id"]: r for r in load_jsonl(ROOT / "data" / "PIPA" / "official_candidates_test_glm-5.3-flash_full_schema_v3.jsonl")}
    fman = json.loads((ROOT / "analysis" / "official_split" / "full_manifest_test.json").read_text(encoding="utf-8"))["rows"]
    bbox_full = {(r["image_id"], tuple(r["bbox1_xywh"]), tuple(r["bbox2_xywh"])):
                 f"{r['photoset']}_{r['photo']}_f{r['f1']}_{r['f2']}" for r in fman}
    miss = {r["edge_id"]: r for r in load_jsonl(ROOT / "data" / "PIPA" / "txt_missing_candidates.jsonl")}
    mman = json.loads((ROOT / "analysis" / "official_split" / "txt_missing_manifest.json").read_text(encoding="utf-8"))["rows"]
    bbox_miss = {(r["image_id"], tuple(r["bbox1_xywh"]), tuple(r["bbox2_xywh"])): r["edge_id"] for r in mman}
    records = []
    for key, x in rows:
        eid = bbox_full.get(key)
        rec = full.get(eid) if eid else None
        source = "full_image"
        if rec is None:
            eid = bbox_miss.get(key)
            rec = miss.get(eid) if eid else None
            source = "txt_fallback"
        if rec is None:
            continue
        cands = [(p.get("relation"), p.get("confidence", "")) for p in (rec.get("pseudo_labels") or [])]
        if not cands:
            continue
        image = key[0]
        base = image[:-4]
        if "_" in base:
            photoset, photo = base.split("_", 1)
        else:
            photoset, photo = "txt", base
        records.append({
            "edge_id": eid,
            "album": photoset,
            "photo": photo,
            "persons": tuple(sorted((str(x[9]), str(x[10])))),
            "cands": cands,
            "gt": int(x[11]),
            "identity_source": "txt",
            "source": source,
        })
    return records


def main():
    records = build_records()
    print("records", len(records))
    graphs = common.build_graphs(records)
    data = ch._build_nodes(graphs, mode="top3")
    data["_index"] = ch._prepare_index(data)
    pair_records = ch._records_by_pair(graphs)
    split_pairs = common.split_pairs_from_records(records)
    rho = {n.node_id: 1.0 for n in data["nodes"]}
    rows = selective._pair_trace(data, rho, pair_records, split_pairs)

    out = {"records": len(records), "pairs": len(rows)}
    base_pred = {k: v.get("base_pred") for k, v in rows.items()}
    goh_pred = {k: v.get("hyper_pred") for k, v in rows.items()}
    out["pooling"] = R.eval_preds(base_pred, split_pairs)
    out["goh_rank"] = R.eval_preds(goh_pred, split_pairs)

    # GoHC composition table from official train; paths on txt test
    recs_tr, graphs_tr, data_tr, pr_tr, sp_tr, al_tr = R.build_arrays()
    rho_tr = {n.node_id: 1.0 for n in data_tr["nodes"]}
    rows_tr = selective._pair_trace(data_tr, rho_tr, pr_tr, sp_tr["train"])
    paths_tr = chc.enumerate_cycle_paths(rows_tr, max_hops=3)
    paths_te = chc.enumerate_cycle_paths(rows, max_hops=3)
    rules, prior = chc.mine_composition_rules(rows_tr, paths_tr)
    profiles = chc.build_cycle_profile(rows, paths_te, rules, prior, **R.FROZEN_PROFILE)
    cfg = dict(R.FROZEN_RERANK)
    corrected = chc.rerank(rows, profiles, **cfg)
    path_pred = {k: v.get("cycle_pred") for k, v in corrected.items()}
    out["path_gohc"] = R.eval_preds(path_pred, split_pairs)
    out["path_gohc"]["shift"] = R.shift_metrics(goh_pred, path_pred, split_pairs)
    out["rules"] = len(rules)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    p = ROOT / "analysis" / "official_split" / "txt_split_goh_gohc.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
