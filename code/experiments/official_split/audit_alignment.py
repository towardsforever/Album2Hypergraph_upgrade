#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Protocol/alignment audit for the official PIPA split (read-only)."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "analysis" / "official_split"
PIPA = ROOT / "data" / "PIPA"
MANIFEST = OUT / "manifest.json"


def eid_of(r):
    return f"{r['image_id'][:-4]}_f{r['f1']}_{r['f2']}"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_candidate_file(path):
    rows, bad, status = [], 0, Counter()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            bad += 1
            continue
        status[d.get("meta", {}).get("status")] += 1
        rows.append(d)
    return rows, bad, status


def main():
    manifest = load_json(MANIFEST)
    full = {sp: load_json(OUT / f"full_manifest_{sp}.json")["rows"]
            for sp in ("val", "test")}
    pmap = load_json(OUT / "official_person_map.json")["pairs"]
    pmap_audit = load_json(OUT / "official_person_map_audit.json")

    test_rows, test_bad, test_status = load_candidate_file(
        PIPA / "official_candidates_test_glm-5.3-flash_full_schema_v3.jsonl")
    val_rows, val_bad, val_status = load_candidate_file(
        PIPA / "official_candidates_val_glm-5.3-flash_full_schema.jsonl")
    train_rows, train_bad, train_status = load_candidate_file(
        PIPA / "ml_edges_results_pipa.jsonl")

    report = {"splits": {}, "candidates": {}, "identity": {}, "album_structure": {}}

    for split in ("train", "val", "test"):
        pairs = manifest["pairs"][split]
        images = {r["image_id"] for r in pairs}
        photosets = {r["photoset"] for r in pairs}
        report["splits"][split] = {
            "pairs": len(pairs),
            "images": len(images),
            "photosets": len(photosets),
            "label_hist": dict(sorted(Counter(r["label"] for r in pairs).items())),
        }

    # candidate coverage per split
    test_ids = {d["edge_id"] for d in test_rows if d["meta"]["status"] == "ok"}
    val_ids = {d["edge_id"] for d in val_rows if d["meta"]["status"] == "ok"}
    all_test = {eid_of(r) for r in manifest["pairs"]["test"]}
    all_val = {eid_of(r) for r in manifest["pairs"]["val"]}
    train_quads = {(str(d["album_id"]), str(d["photo_id"]), str(d["person1_id"]),
                    str(d["person2_id"])) for d in train_rows}
    report["candidates"] = {
        "test": {
            "records": len(test_rows),
            "bad_json": test_bad,
            "status": dict(test_status),
            "valid_edge_ids": len(test_ids),
            "official_pairs_covered": len(test_ids & all_test),
            "official_pairs": len(all_test),
            "coverage": len(test_ids & all_test) / len(all_test),
            "model": sorted({d["meta"].get("model") for d in test_rows}),
            "prompt_sha256": sorted({d["meta"].get("prompt_sha256") for d in test_rows}),
            "image_kind": "full_image_with_boxes",
            "duplicate_edge_ids": len(test_rows) - len(test_ids),
        },
        "val": {
            "records": len(val_rows),
            "bad_json": val_bad,
            "status": dict(val_status),
            "valid_edge_ids": len(val_ids),
            "official_pairs_covered": len(val_ids & all_val),
            "official_pairs": len(all_val),
            "coverage": len(val_ids & all_val) / len(all_val),
            "model": sorted({d["meta"].get("model") for d in val_rows}),
            "prompt_sha256": sorted({d["meta"].get("prompt_sha256") for d in val_rows}),
        },
        "train": {
            "records": len(train_rows),
            "bad_json": train_bad,
            "unique_edges": len(train_quads),
            "official_pairs": len(manifest["pairs"]["train"]),
            "model": "legacy Qwen artifact (no model field in records)",
            "input_kind": "marked full image (marked_image_path), no schema meta",
        },
    }
    # train GT vs official train labels is not directly keyable (train official
    # manifests carry face indices, the JSONL carries person ids); report count.
    report["candidates"]["train"]["records_per_gt_class"] = dict(
        sorted(Counter(d.get("ground_truth") for d in train_rows).items(),
               key=lambda kv: str(kv[0])))

    # identity reconstruction coverage on official pairs and on candidate-covered pairs
    for split in ("val", "test"):
        per_pair = pmap[split]
        pairs = manifest["pairs"][split]
        ids = [eid_of(r) for r in pairs]
        resolved = sum(1 for e in ids if per_pair.get(e))
        if split == "test":
            covered = ids_covered = test_ids & all_test
        else:
            covered = ids_covered = val_ids & all_val
        resolved_covered = sum(1 for e in ids_covered if per_pair.get(e))
        report["identity"][split] = {
            "official_pairs": len(ids),
            "identity_resolved": resolved,
            "identity_resolved_rate": resolved / len(ids),
            "candidate_covered_pairs": len(ids_covered),
            "candidate_covered_identity_resolved": resolved_covered,
            "candidate_covered_identity_resolved_rate": (
                resolved_covered / len(ids_covered) if ids_covered else None),
            "manifest_comparison": pmap_audit["comparison_to_full_manifests"].get(split),
        }

    # album structure: photoset sizes, cross-photo repeated pairs (as-built ids)
    for split in ("val", "test"):
        rows = full[split]
        by_album = defaultdict(set)
        photos_of_pair = defaultdict(set)
        for r in rows:
            pair_ids = frozenset((str(r["person1_id"]), str(r["person2_id"])))
            by_album[r["photoset"]].add(r["image_id"])
            photos_of_pair[(r["photoset"], pair_ids)].add(r["image_id"])
        sizes = Counter(len(v) for v in by_album.values())
        repeated = 0
        total = 0
        for r in rows:
            total += 1
            pair_ids = frozenset((str(r["person1_id"]), str(r["person2_id"])))
            repeated += int(len(photos_of_pair[(r["photoset"], pair_ids)]) >= 2)
        report["album_structure"][split] = {
            "candidate_pairs": total,
            "albums_with_candidates": len(by_album),
            "photos_per_album_hist": dict(sorted(sizes.items())),
            "pairs_with_cross_photo_same_pair": repeated,
            "pair_view_evidence_rate": repeated / total if total else 0.0,
        }

    # split disjointness
    def sets(split):
        pairs = manifest["pairs"][split]
        return ({r["image_id"] for r in pairs},
                {r["photoset"] for r in pairs},
                {r["label"] for r in pairs})
    img = {sp: sets(sp)[0] for sp in ("train", "val", "test")}
    ps = {sp: sets(sp)[1] for sp in ("train", "val", "test")}
    full_by_split = {sp: {frozenset((str(r["person1_id"]), str(r["person2_id"])))
                          for r in full[sp]} for sp in ("val", "test")}
    report["split_disjointness"] = {
        "image_overlap_train_val": len(img["train"] & img["val"]),
        "image_overlap_train_test": len(img["train"] & img["test"]),
        "image_overlap_val_test": len(img["val"] & img["test"]),
        "photoset_overlap_train_val": len(ps["train"] & ps["val"]),
        "photoset_overlap_train_test": len(ps["train"] & ps["test"]),
        "photoset_overlap_val_test": len(ps["val"] & ps["test"]),
        "person_pair_overlap_val_test": len(full_by_split["val"] & full_by_split["test"]),
    }

    # label consistency: candidate ground_truth vs official manifest label
    def gt_check(cand_ids_rows, pairs, split):
        off = {eid_of(r): r["label"] for r in pairs}
        ok = mismatch = 0
        examples = []
        for d in cand_ids_rows:
            if d.get("meta", {}).get("status") != "ok":
                continue
            e = d["edge_id"]
            if e not in off:
                continue
            if int(d.get("ground_truth")) == int(off[e]):
                ok += 1
            else:
                mismatch += 1
                if len(examples) < 5:
                    examples.append([e, d.get("ground_truth"), off[e]])
        return {"checked": ok + mismatch, "match": ok, "mismatch": mismatch,
                "examples": examples}
    report["label_mapping"] = {
        "test": gt_check(test_rows, manifest["pairs"]["test"], "test"),
        "val": gt_check(val_rows, manifest["pairs"]["val"], "val"),
    }

    # as-built full manifests: does one face index receive two person ids?
    # (A face index denotes one face; two different person ids for it is a
    # direct contradiction of the official split's own face indexing.)
    conflicts = {}
    for split in ("val", "test"):
        rows = full[split]
        by_image = defaultdict(list)
        for r in rows:
            by_image[r["image_id"]].append(r)
        bad_images = 0
        bad_rows = 0
        same_person_rows = 0
        examples = []
        for image, irows in by_image.items():
            face_person = defaultdict(set)
            for r in irows:
                face_person[r["f1"]].add(str(r["person1_id"]))
                face_person[r["f2"]].add(str(r["person2_id"]))
                if str(r["person1_id"]) == str(r["person2_id"]):
                    same_person_rows += 1
            bad_faces = {f for f, ps in face_person.items() if len(ps) > 1}
            if bad_faces:
                bad_images += 1
                involved = [r for r in irows
                            if r["f1"] in bad_faces or r["f2"] in bad_faces]
                bad_rows += len(involved)
                if len(examples) < 5:
                    examples.append({"image_id": image,
                                     "bad_faces": sorted(bad_faces)})
        conflicts[split] = {
            "manifest_rows": len(rows),
            "images": len(by_image),
            "images_with_face_person_conflict": bad_images,
            "rows_involved": bad_rows,
            "row_rate_involved": bad_rows / len(rows) if rows else None,
            "rows_with_person1_equal_person2": same_person_rows,
            "examples": examples,
        }
    report["as_built_manifest_identity_conflicts"] = conflicts

    (OUT / "official_alignment_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
