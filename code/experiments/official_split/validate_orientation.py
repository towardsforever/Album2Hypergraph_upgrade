#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Validate the local-row orientation convention used by build_person_map.

For images whose alignment is forced (exactly one label-preserving alignment)
check how many face->person conflicts each orientation convention produces.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
BASE = (ROOT / "IRH_Research" / "data" / "PIPA" / "train_test_eval_splits"
        / "train_test_eval_splits" / "annotator_consistency3(used in our paper)")
PAIR_RE = re.compile(r"f(\d+)_f(\d+)_(\d+)_(\d+)\.jpg")


def read_raw(path):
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


def read_local(path):
    out = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        x = line.split()
        if len(x) >= 12:
            out[x[0]].append((str(x[9]), str(x[10]), int(x[11])))
    return out


def find_alignments(raw, local):
    results = []

    def walk(li, ri, cur):
        if li == len(local):
            results.append(tuple(cur))
            return
        for j in range(ri, len(raw) - (len(local) - li) + 1):
            if raw[j][2] == local[li][2]:
                cur.append(j)
                walk(li + 1, j + 1, cur)
                cur.pop()

    walk(0, 0, [])
    return results


def conflicts(raw, local, alignment, swap=False):
    face_person = {}
    bad = 0
    for li, ri in enumerate(alignment):
        f1, f2, _ = raw[ri]
        p1, p2 = local[li][0], local[li][1]
        if swap:
            p1, p2 = p2, p1
        for face, person in ((f1, p1), (f2, p2)):
            prev = face_person.get(face)
            if prev is None:
                face_person[face] = person
            elif prev != person:
                bad += 1
    return bad


def main():
    for split, raw_path, local_path in (
            ("test", BASE / "pairwise_face_eval_16.txt",
             ROOT / "data" / "PIPA" / "new_pairwise_face_eval_16.txt"),
            ("val", BASE / "pairwise_face_test_16.txt",
             ROOT / "data" / "PIPA" / "new_pairwise_face_test_16.txt")):
        raw = read_raw(raw_path)
        local = read_local(local_path)
        forced = 0
        better_fixed = {"p1_f1": 0, "p2_f1": 0, "tie": 0}
        for image, rows in local.items():
            al = find_alignments(raw.get(image, []), rows)
            if len(al) != 1:
                continue
            forced += 1
            c_fixed = conflicts(raw[image], rows, al[0], swap=False)
            c_swap = conflicts(raw[image], rows, al[0], swap=True)
            if c_fixed < c_swap:
                better_fixed["p1_f1"] += 1
            elif c_swap < c_fixed:
                better_fixed["p2_f1"] += 1
            else:
                better_fixed["tie"] += 1
        print(split, "forced-alignment images:", forced, better_fixed)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
