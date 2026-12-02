#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Enumerate GoHC failure cases from the saved local test details."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
sys.path[:0] = [str(ROOT), str(EXP), str(ROOT / "experiments" / "cross_photo")]

import bayes_proto as bp  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402

FAMILY = {0, 1, 2, 3, 5}


def gt_of(row):
    gts = [int(x) for x in (row.get("gt") or []) if isinstance(x, int)]
    return Counter(gts).most_common(1)[0][0] if gts else None


def main():
    detail = json.loads((ROOT.parents[2] / "analysis" / "cross_photo" / "bayes_proto_results.json").read_text(encoding="utf-8"))["test_details"]
    data = bp.E.rpc._setup()["test"]
    out = []
    for item in detail:
        if item["kind"] not in ("fix", "break", "changed_other"):
            continue
        key = (str(item["album"]), tuple(item["pair"]))
        row = data.get(key)
        if row is None:
            continue
        gt = gt_of(row)
        support = []
        support_wrong = False
        support_family = False
        for branch in item.get("branches") or []:
            for sk in branch.get("support_keys") or []:
                sk = (str(sk[0]), tuple(sk[1]))
                srow = data.get(sk)
                if srow is None:
                    continue
                sgt = gt_of(srow)
                spred = srow.get("hyper_pred")
                support.append({"edge": list(sk), "gt": sgt, "pred": spred})
                if sgt is not None and spred is not None and int(spred) != sgt:
                    support_wrong = True
                if sgt in FAMILY:
                    support_family = True
        target_family = gt in FAMILY
        out.append({
            "album": key[0], "pair": list(key[1]), "kind": item["kind"],
            "gt": gt, "base": item["base_pred"], "post": item["post_pred"],
            "base_margin": item.get("base_margin"),
            "n_independent": item.get("n_independent"),
            "support_wrong": support_wrong,
            "target_family": target_family,
            "support_family": support_family,
            "support": support[:6],
        })

    for kind in ("break", "fix", "changed_other"):
        sub = [x for x in out if x["kind"] == kind]
        print("\n==", kind, len(sub))
        print("support_wrong", sum(x["support_wrong"] for x in sub),
              "single_channel", sum((x["n_independent"] or 0) < 2 for x in sub),
              "target_family", sum(x["target_family"] for x in sub),
              "support_family", sum(x["support_family"] for x in sub),
              "base_margin<0.2", sum((x["base_margin"] or 0) < 0.2 for x in sub))
        print("examples:")
        for x in sub[:8]:
            print(json.dumps(x, ensure_ascii=False)[:700])

    p = ROOT.parents[2] / "analysis" / "cross_photo" / "gohc_failure_cases.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
