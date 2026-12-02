"""Validation-selected anchor weighting for candidate-closed GoHC.

Correct labels are never used to mark test anchors.  The proxy is computed
only from frozen GoH confidence/evidence quality (margin, photo support and
top score), and is applied to target-excluded support branches.  A separate
high-confidence protection rule prevents structural correction from
overriding a stable base edge unless the structural margin is substantial.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from copy import deepcopy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]
from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as related
from experiment_gohc_anchor_coverage import _attach

def _quality(row, margin_thr, photo_thr):
    margin = float(row.get("hyper_margin", 0.0) or 0.0)
    top = float(row.get("hyper_top", 0.0) or 0.0)
    photos = float(row.get("n_photos", 0.0) or 0.0)
    q_margin = min(1.0, margin / max(1e-6, margin_thr))
    q_photo = min(1.0, photos / max(1.0, photo_thr))
    return 0.55 * q_margin + 0.30 * q_photo + 0.15 * top

def _profiles(rows, train_rows, cfg):
    paths_tr = chc.enumerate_cycle_paths(train_rows, max_hops=3)
    paths = chc.enumerate_cycle_paths(rows, max_hops=3)
    rules, prior = chc.mine_composition_rules(train_rows, paths_tr, smoothing=2.0)
    profiles = chc.build_cycle_profile(rows, paths, rules, prior, min_support=3,
        min_album_support=2, min_confidence=.60, top_labels=2, max_branches=4)
    # Rescale each branch by the mean quality of its masked support edges.
    for key, profile in profiles.items():
        weighted = []
        for branch in profile.get("branches", []):
            qs = [_quality(rows[s], cfg["margin_thr"], cfg["photo_thr"])
                  for s in branch.get("support_keys", ()) if s in rows]
            q = float(np.mean(qs)) if qs else 0.0
            b = dict(branch)
            b["anchor_quality"] = q
            b["scores"] = {int(k): float(v) * (cfg["floor"] + (1-cfg["floor"]) * q)
                            for k,v in (branch.get("scores") or {}).items()}
            b["strength"] = float(branch.get("strength", 0.0)) * (cfg["floor"] + (1-cfg["floor"]) * q)
            weighted.append(b)
        profile["branches"] = weighted
        profile["scores"] = {int(label): float(sum(b["scores"].get(label, 0.0) for b in weighted) / len(weighted))
                              for label in (profile.get("scores") or {})} if weighted else profile.get("scores", {})
    return profiles

def _run(rows, train_rows, cfg):
    profiles = _profiles(rows, train_rows, cfg)
    out = chc.rerank(rows, profiles, **cfg["rerank"])
    fixed = broken = total = correct = changed = 0
    for key, row in out.items():
        base = row.get("hyper_pred")
        pred = row.get("cycle_pred")
        # Protect only a high-confidence base; no GT is consulted here.
        if float(row.get("hyper_margin", 0.0) or 0.0) >= cfg["protect_margin"]:
            tr = row.get("cycle_trace") or {}
            if float(tr.get("structural_margin", 0.0) or 0.0) < cfg["override_margin"]:
                pred = base
        changed += int(pred != base)
        for gt in row.get("gt", []):
            total += 1; correct += int(pred == gt)
            before = base == gt; after = pred == gt
            fixed += int((not before) and after); broken += int(before and (not after))
    return {"accuracy": 100*correct/total if total else 0.0, "total": total,
            "fix_edges": fixed, "break_edges": broken, "net_edges": fixed-broken,
            "changed_pairs": changed, "precision": fixed/(fixed+broken) if fixed+broken else 0.0}

def main():
    data = related._setup()
    for split in ("train", "val", "test"): _attach(data[split], split)
    base = {"alpha": .4, "replacement_alpha": .65, "confirmation_alpha": .20,
            "min_independent": 1, "structural_margin": .05}
    # Keep the pilot deliberately small: anchors are a structural safeguard,
    # not a new hyper-parameter search space.
    grid=[]
    for floor, protect, override in ((.50,.70,.20),(.75,.70,.20),(.50,.90,.30),
                                     (1.0,9.0,0.0)):
        cfg={"margin_thr":.30,"photo_thr":1,"floor":floor,
             "protect_margin":protect,"override_margin":override,"rerank":base}
        m=_run(data["val"], data["train"], cfg); grid.append({**cfg, **m})
    selected=max(grid,key=lambda x:(x["accuracy"],x["precision"],-x["changed_pairs"]))
    test=_run(data["test"], {**data["train"],**data["val"]}, selected)
    raw=_run(data["test"], {**data["train"],**data["val"]}, {**selected,"floor":1.0,"protect_margin":9.0,"override_margin":0.0})
    report={"method":"proxy anchor-weighted GoHC","protocol":{"candidate_closed":True,"target_excluded":True,"selection":"validation only","test_status":"diagnostic"},"selected":selected,"test":test,"test_unprotected":raw}
    out=settings.ensure_outputs("phase10"); (out/"gohc_anchor_weighting.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"gohc_anchor_weighting.md").write_text(f"# Proxy anchor-weighted GoHC\n\nValidation: {selected['accuracy']:.3f}% ({selected['fix_edges']} fix/{selected['break_edges']} break).\n\nTest diagnostic: {test['accuracy']:.3f}% ({test['fix_edges']} fix/{test['break_edges']} break), changed pairs={test['changed_pairs']}.\n\nAnchors are proxy-weighted from GoH margin/photo support; no test labels are used.\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
