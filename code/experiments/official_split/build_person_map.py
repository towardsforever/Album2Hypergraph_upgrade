#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reconstruct the official PIPA split's face-index -> person-id map.

Why this exists
---------------
The official split files identify a pair by *photo-local face indices*
(``f1_f2_<photoset>_<photo>.jpg``).  The local bbox/identity tables
(``data/PIPA/new_pairwise_face_{eval,test}_16.txt``) list one row per pair with
two bboxes and the global PIPA person ids of the two faces, but *not* the face
indices.  ``tools/build_official_full_images.py`` matched the two lists by
per-image row order when the counts agreed and by a label/order fallback when
they did not.  This script reconstructs the mapping exactly with a small
constraint solve and audits the existing manifests against it.

Model
-----
For one photo:
  * ``raw``   : ordered list of (f1, f2, label) from pairwise_face_*.txt.
  * ``local`` : ordered list of (p1, p2, label) rows with bboxes.  The local
                list is a label-preserving subsequence of ``raw`` (verified on
                every image in this dataset).
  * An alignment maps local row j to raw row i_j, i_j strictly increasing and
    labels equal.  Orientation: local p1 is the smaller face index f1 and p2
    the larger f2 (validated against every forced-alignment image).
  * A face index may not receive two different person ids.  A person id may
    appear on two different face indices of one photo (the source split files
    do contain duplicate face annotations).
  * An official pair edge must join two *distinct* person ids.

A pair's identity is ``resolved`` only when every consistent alignment yields
the same unordered person pair; otherwise it is ``ambiguous`` and the album
graph keeps no cross-photo identity for it.

Outputs (under analysis/official_split/):
  official_person_map.json         per-split pair -> [p1, p2] or null
  official_person_map_audit.json   resolution/ambiguity/mismatch statistics
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
BASE = (ROOT / "IRH_Research" / "data" / "PIPA" / "train_test_eval_splits"
        / "train_test_eval_splits" / "annotator_consistency3(used in our paper)")
OUT = ROOT / "analysis" / "official_split"
MANIFEST = OUT / "manifest.json"
FULL_MANIFESTS = {sp: OUT / f"full_manifest_{sp}.json" for sp in ("val", "test")}
PAIR_RE = re.compile(r"f(\d+)_f(\d+)_(\d+)_(\d+)\.jpg")
MAX_ALIGNMENTS = 200_000


def eid_of(r):
    return f"{r['image_id'][:-4]}_f{r['f1']}_{r['f2']}"


def read_raw(path: Path):
    out = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        m = PAIR_RE.search(parts[0])
        if m:
            out[m.group(3) + "_" + m.group(4)].append(
                (int(m.group(1)), int(m.group(2)), int(parts[1])))
    return out


def read_local(path: Path):
    out = defaultdict(list)
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        x = line.split()
        if len(x) < 12:
            continue
        out[x[0]].append((tuple(int(v) for v in x[1:5]),
                          tuple(int(v) for v in x[5:9]),
                          str(x[9]), str(x[10]), int(x[11])))
    return out


def find_alignments(raw, local):
    """All increasing injections local -> raw row indices with equal labels."""
    n, m = len(raw), len(local)
    if m > n:
        return []
    results = []

    def walk(li, ri, current):
        if len(results) >= MAX_ALIGNMENTS:
            return
        if li == m:
            results.append(tuple(current))
            return
        remaining = m - li
        for j in range(ri, n - remaining + 1):
            if raw[j][2] != local[li][4]:
                continue
            current.append(j)
            walk(li + 1, j + 1, current)
            current.pop()

    walk(0, 0, [])
    return results


def evaluate_alignment(raw, local, alignment):
    """Return (face->person, valid, official assignments) for one alignment."""
    face_person = {}
    face_bbox = {}
    valid = True
    for li, ri in enumerate(alignment):
        f1, f2, _ = raw[ri]
        b1, b2 = local[li][0], local[li][1]
        p1, p2 = local[li][2], local[li][3]
        if p1 == p2:
            # A pair annotation between two faces of the same identity is not a
            # valid official relation edge.
            valid = False
        for face, person, bbox in ((f1, p1, b1), (f2, p2, b2)):
            prev = face_person.get(face)
            if prev is None:
                face_person[face] = person
                face_bbox[face] = bbox
            elif prev != person:
                valid = False
    return face_person, valid, face_bbox


def solve_image(raw_rows, local_rows, official_pairs):
    """Resolve official pairs of one photo.

    ``official_pairs`` is the sorted list of (f1, f2, label) for the photo
    (subset of raw rows).  Returns a status plus pair -> (p1, p2) candidates.
    """
    alignments = find_alignments(raw_rows, local_rows)
    official_index = {(f1, f2, label): i for i, (f1, f2, label)
                      in enumerate(raw_rows)}
    valid_maps = []
    for alignment in alignments:
        face_person, valid, _ = evaluate_alignment(raw_rows, local_rows, alignment)
        if not valid:
            continue
        if not set(official_pairs) <= set(raw_rows):
            raise RuntimeError("official pair not in raw row universe")
        valid_maps.append((alignment, face_person))
    if not alignments:
        return {"status": "no_alignment", "pairs": {}, "n_valid": 0}
    if not valid_maps:
        return {"status": "no_consistent_alignment", "pairs": {}, "n_valid": 0}
    per_pair = {}
    for f1, f2, label in official_pairs:
        eid = f"_f{f1}_{f2}"
        values = set()
        missing = False
        for _, face_person in valid_maps:
            p1 = face_person.get(f1)
            p2 = face_person.get(f2)
            if p1 is None or p2 is None:
                missing = True
                continue
            values.add(tuple(sorted((str(p1), str(p2)))))
        if missing and not values:
            per_pair[eid] = None
        elif len(values) == 1 and not missing:
            pair = list(next(iter(values)))
            # A relation edge between two faces of the same identity is not a
            # usable person pair (the face-order reconstruction is degenerate
            # for this photo); keep it unresolved instead of linking it.
            per_pair[eid] = pair if pair[0] != pair[1] else None
        else:
            per_pair[eid] = None
            if len(values) > 1:
                per_pair[eid] = None
    status = ("resolved" if all(v is not None for v in per_pair.values())
              else "ambiguous")
    return {"status": status, "pairs": per_pair,
            "n_alignments": len(alignments), "n_valid": len(valid_maps)}


def load_manifest_pairs(split):
    doc = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return doc["pairs"][split]


def main():
    raw_eval = read_raw(BASE / "pairwise_face_eval_16.txt")
    raw_val = read_raw(BASE / "pairwise_face_test_16.txt")
    local_eval = read_local(ROOT / "data" / "PIPA" / "new_pairwise_face_eval_16.txt")
    local_val = read_local(ROOT / "data" / "PIPA" / "new_pairwise_face_test_16.txt")

    audit, person_map = {}, {}
    image_status_all = {}
    for split, raw, local in (("test", raw_eval, local_eval),
                              ("val", raw_val, local_val)):
        pairs = load_manifest_pairs(split)
        by_image = defaultdict(list)
        for r in pairs:
            by_image[r["image_id"][:-4]].append(r)
        per_pair = {}
        stat = defaultdict(int)
        image_status = {}
        for image, rows in by_image.items():
            rows = sorted(rows, key=lambda r: (r["f1"], r["f2"]))
            official = [(r["f1"], r["f2"], r["label"]) for r in rows]
            if not local.get(image):
                image_status[image] = "no_local_rows"
                for r in rows:
                    per_pair[eid_of(r)] = None
                continue
            sol = solve_image(raw.get(image, []), local[image], official)
            image_status[image] = sol["status"]
            stat[sol["status"]] += 1
            for f1, f2, label in official:
                per_pair[f"{image}_f{f1}_{f2}"] = sol["pairs"].get(f"_f{f1}_{f2}")
        person_map[split] = per_pair
        image_status_all[split] = image_status
        audit[split] = {
            "official_pairs": len(pairs),
            "images": len(by_image),
            "images_resolved": stat["resolved"],
            "images_ambiguous": stat["ambiguous"],
            "images_no_alignment": stat["no_alignment"],
            "images_no_consistent_alignment": stat["no_consistent_alignment"],
            "images_no_local_rows": sum(
                1 for v in image_status.values() if v == "no_local_rows"),
            "pairs_with_resolved_identity": sum(
                1 for v in per_pair.values() if v),
            "pairs_without_identity": sum(
                1 for v in per_pair.values() if not v),
        }

    comparison = {}
    for split, path in FULL_MANIFESTS.items():
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        matched = mismatched = unverifiable = 0
        examples = []
        for r in rows:
            rebuilt = person_map[split].get(eid_of(r))
            if rebuilt is None:
                unverifiable += 1
                continue
            old = sorted((str(r.get("person1_id")), str(r.get("person2_id"))))
            if old == sorted(rebuilt):
                matched += 1
            else:
                mismatched += 1
                if len(examples) < 12:
                    examples.append({"edge_id": eid_of(r),
                                     "manifest": old,
                                     "rebuilt": sorted(rebuilt),
                                     "label": r["label"]})
        comparison[split] = {
            "manifest_rows": len(rows),
            "matched": matched,
            "mismatched": mismatched,
            "unverifiable_ambiguous": unverifiable,
            "match_rate_of_verifiable": (
                matched / (matched + mismatched) if matched + mismatched else None),
            "examples": examples,
        }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "official_person_map.json").write_text(json.dumps({
        "method": "per-photo label-preserving subsequence alignment + face->person consistency",
        "orientation": "local p1 -> face f1 (smaller index), local p2 -> face f2",
        "pairs": person_map,
        "image_status": image_status_all,
    }, ensure_ascii=False), encoding="utf-8")
    (OUT / "official_person_map_audit.json").write_text(json.dumps({
        "splits": audit,
        "comparison_to_full_manifests": comparison,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"splits": audit,
                      "comparison_to_full_manifests": comparison},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
