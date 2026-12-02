#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared loaders for the official PIPA split GoH/GoHC run.

The official split files identify pairs by photo-local face indices; the GLM
full-image candidate files already carry one record per official pair
(``edge_id = <photoset>_<photo>_f<f1>_f<f2>``).  Person identity for the album
graph is taken from ``official_person_map.json`` (constraint-reconstructed) when
resolved; unresolved pairs receive photo-local synthetic person ids so that they
cannot be linked across photos by mistake.

Nothing here writes outside ``analysis/official_split/``.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "analysis" / "official_split"
PIPA = ROOT / "data" / "PIPA"
CODE_ROOT = ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2"
for _p in (str(CODE_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config.label_maps import STR_TO_LABEL_PIPA  # noqa: E402

TEST_CANDIDATES = PIPA / "official_candidates_test_glm-5.3-flash_full_schema_v3.jsonl"
VAL_CANDIDATES = PIPA / "official_candidates_val_glm-5.3-flash_full_schema.jsonl"
TRAIN_CANDIDATES = PIPA / "ml_edges_results_pipa.jsonl"
MANIFEST = OUT / "manifest.json"
PERSON_MAP = OUT / "official_person_map.json"

PIPA_NC = 16


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def edge_id(photoset, photo, f1, f2):
    return f"{photoset}_{photo}_f{f1}_{f2}"


def official_pairs(split):
    """Ordered official pairs of one split (from the frozen manifest)."""
    doc = _load_json(MANIFEST)
    rows = []
    for r in doc["pairs"][split]:
        rows.append({
            "album": str(r["photoset"]),
            "photo": str(r["photo"]),
            "f1": int(r["f1"]),
            "f2": int(r["f2"]),
            "label": int(r["label"]),
            "image_id": r["image_id"],
            "edge_id": edge_id(r["photoset"], r["photo"], r["f1"], r["f2"]),
        })
    return rows


def person_identity(split):
    return _load_json(PERSON_MAP)["pairs"].get(split, {})


def _read_candidate_jsonl(path):
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        records.append(json.loads(line))
    return records


def load_glm_candidates(split):
    """Return official-split GLM records with reconstructed album identity."""
    path = TEST_CANDIDATES if split == "test" else VAL_CANDIDATES
    off = {r["edge_id"]: r for r in official_pairs(split)}
    pmap = person_identity(split)
    out = []
    for d in _read_candidate_jsonl(path):
        meta = d.get("meta") or {}
        if meta.get("status") != "ok":
            continue
        eid = str(d["edge_id"])
        pair = off.get(eid)
        if pair is None:
            continue
        identity = pmap.get(eid)
        if identity:
            persons = tuple(sorted((str(identity[0]), str(identity[1]))))
            identity_source = "reconstructed"
        else:
            persons = (f"L:{pair['photo']}:f{pair['f1']}",
                       f"L:{pair['photo']}:f{pair['f2']}")
            identity_source = "photo_local"
        cands = [(x.get("relation"), x.get("confidence", ""))
                 for x in (d.get("pseudo_labels") or [])[:3]]
        out.append({
            "edge_id": eid,
            "album": pair["album"],
            "photo": pair["photo"],
            "f1": pair["f1"],
            "f2": pair["f2"],
            "persons": persons,
            "identity_source": identity_source,
            "gt": int(pair["label"]),
            "cands": cands,
            "model": "glm-5.3-flash",
        })
    return out


def load_train_candidates():
    """Legacy Qwen artifact used as the official-train candidate pool.

    The JSONL identifies faces by global person id and carries the official
    split's ground-truth label (same annotation source).  Duplicate
    (album, photo, unordered person pair) rows are de-duplicated, keeping the
    record with the most mappable candidates.
    """
    best = {}
    for d in _read_candidate_jsonl(TRAIN_CANDIDATES):
        p1, p2 = str(d["person1_id"]), str(d["person2_id"])
        if p1 == p2:
            continue
        persons = tuple(sorted((p1, p2)))
        key = (str(d["album_id"]), str(d["photo_id"]), persons)
        cands = [(x.get("relation"), x.get("confidence", ""))
                 for x in (d.get("pseudo_labels") or [])[:3]]
        n_map = sum(1 for rel, _ in cands if rel in STR_TO_LABEL_PIPA)
        cur = best.get(key)
        if cur is None or n_map > cur[0]:
            best[key] = (n_map, {
                "edge_id": str(d.get("edge_id") or ""),
                "album": str(d["album_id"]),
                "photo": str(d["photo_id"]),
                "persons": persons,
                "identity_source": "annotation",
                "gt": int(d["ground_truth"]),
                "cands": cands,
                "model": "legacy_qwen_artifact",
            })
    return [v[1] for v in best.values()]


def load_split_candidates(split):
    if split == "train":
        return load_train_candidates()
    return load_glm_candidates(split)


def build_graphs(records):
    """Evidence-filter graph layout: album -> photo -> persons + pair records."""
    graphs = defaultdict(lambda: defaultdict(lambda: {"persons": set(), "pairs": {}}))
    for rec in records:
        album, photo = rec["album"], rec["photo"]
        pair = tuple(rec["persons"])
        entry = graphs[album][photo]
        entry["persons"].update(pair)
        cands = rec["cands"]
        top = cands[0] if cands else (None, "")
        entry["pairs"][pair] = {
            "rel": top[0],
            "conf": top[1],
            "cands": cands,
            "reasons": [""] * len(cands),
            "gt": rec["gt"],
            "bbox1": None,
            "bbox2": None,
            "mappable": top[0] in STR_TO_LABEL_PIPA,
            "identity_source": rec["identity_source"],
            "edge_id": rec["edge_id"],
        }
    return {album: dict(photos) for album, photos in graphs.items()}


def records_by_pair(records):
    """(album, pair) -> list of per-photo records (with photo added)."""
    out = defaultdict(list)
    for rec in records:
        out[(str(rec["album"]), tuple(rec["persons"]))].append(
            dict(rec, photo=str(rec["photo"])))
    return dict(out)


def split_pairs_from_records(records):
    """(album, pair) -> {'edges': [gt instances], 'mllm_top1': [per-photo top1]}."""
    grouped = defaultdict(list)
    for rec in records:
        grouped[(str(rec["album"]), tuple(rec["persons"]))].append(rec)
    out = {}
    for key, recs in grouped.items():
        gts, top1 = [], []
        for rec in recs:
            gts.append(int(rec["gt"]))
            top_rel = rec["cands"][0][0] if rec["cands"] else None
            top1.append(STR_TO_LABEL_PIPA.get(top_rel))
        out[key] = {"edges": gts, "mllm_top1": top1}
    return out


def coverage_counts(split):
    """Covered vs official instance counts for one split."""
    pairs = official_pairs(split)
    records = load_split_candidates(split)
    if split == "train":
        # The legacy train artifact is keyed by (album, photo, person pair), not
        # by official edge id.  Coverage is therefore reported as unique
        # candidate edges against official train pair instances.
        edges = {(r["album"], r["photo"], tuple(r["persons"])) for r in records}
        covered = min(len(edges), len(pairs))
        return {"official_pairs": len(pairs), "covered_pairs": covered,
                "uncovered_pairs": max(0, len(pairs) - covered),
                "coverage": covered / len(pairs) if pairs else 0.0,
                "basis": "unique candidate edges (album, photo, person pair); "
                         "the legacy artifact carries no official edge ids"}
    covered_eids = {r["edge_id"] for r in records}
    covered = sum(1 for p in pairs if p["edge_id"] in covered_eids)
    return {"official_pairs": len(pairs), "covered_pairs": covered,
            "uncovered_pairs": len(pairs) - covered,
            "coverage": covered / len(pairs) if pairs else 0.0}


def album_cluster_map(split):
    """instance (album, pair) -> photoset, for album-cluster bootstrap."""
    return {p["edge_id"]: p["album"] for p in official_pairs(split)}
