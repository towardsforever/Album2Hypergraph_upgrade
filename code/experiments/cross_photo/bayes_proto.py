#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Minimal Bayesian/conformal prototype on the existing custom split.

Builds on the GoH soft-cycle profiles:
  base       : GoH hyper_scores -> hyper_pred (83.10 test)
  cycle      : existing soft-cycle rerank (84.10 test)
  posterior  : calibrated base likelihood * soft composition factor, MAP
  posterior+ : posterior MAP + conformal risk-controlled acceptance

Output: analysis/cross_photo/bayes_proto_results.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT.parents[1]
WORKSPACE = ROOT.parents[2]
EXP = ROOT / "experiments"
sys.path[:0] = [str(ROOT), str(EXP)]

import experiment_cycle_hyperedge_constraint as E  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402

SELECTED = json.loads(
    (RESULTS / "results" / "phase10" / "cycle_hyperedge_constraint.json").read_text(encoding="utf-8")
)["selected"]


def softmax(scores):
    if not scores:
        return {}
    peak = max(scores.values())
    exps = {k: math.exp(min(30.0, v - peak)) for k, v in scores.items()}
    z = sum(exps.values()) or 1.0
    return {k: v / z for k, v in exps.items()}


def base_dist(row):
    labels = sorted({int(x) for x in (row.get("candidate_labels") or [])})
    dist = chc._norm(row.get("hyper_scores"))
    return {l: dist.get(l, 0.0) for l in labels}


def posterior(row, profile, beta, temp):
    base = base_dist(row)
    if not base:
        return {}, None
    struct = profile.get("scores") or {}
    logits = {}
    for label, p in base.items():
        logits[label] = math.log(max(p, 1e-9)) / max(temp, 1e-3) + beta * float(struct.get(label, 0.0))
    post = softmax(logits)
    pred = max(post, key=lambda x: (post[x], -x))
    return post, pred


def eval_pred(rows, preds):
    correct = total = 0
    for key, row in rows.items():
        pred = preds[key]
        for gt in row.get("gt") or []:
            total += 1
            correct += int(pred == gt)
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total}


def shift(rows, preds):
    fixed = broken = changed = 0
    for key, row in rows.items():
        old, new = row.get("hyper_pred"), preds[key]
        if old == new:
            continue
        changed += 1
        for gt in row.get("gt") or []:
            fixed += int(old != gt and new == gt)
            broken += int(old == gt and new != gt)
    n = fixed + broken
    return {"fix_edges": fixed, "break_edges": broken, "net_edges": fixed - broken,
            "changed_pairs": changed,
            "attempt_precision": fixed / n if n else 0.0,
            "risk": broken / n if n else 0.0}


def wilson_upper(k, n, z=1.645):
    if n == 0:
        return 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + half) / denom


def choose_tau(val_rows, post_pred, post_conf, alpha):
    """Largest coverage with Wilson-upper risk <= alpha on val."""
    changed = [(key, row) for key, row in val_rows.items()
               if post_pred[key] != row.get("hyper_pred")]
    if not changed:
        return 1.0, 0, 0.0, 0.0, 1.0
    candidates = sorted({float(post_conf[key]) for key, _ in changed}, reverse=True)
    best = (1.0, 0, 0.0, 0.0, 1.0)  # tau, selected, risk, upper, coverage
    for tau in candidates:
        sel = [(k, r) for k, r in changed if post_conf[k] >= tau]
        if not sel:
            continue
        fixed = broken = 0
        for k, r in sel:
            for gt in r.get("gt") or []:
                fixed += int(r.get("hyper_pred") != gt and post_pred[k] == gt)
                broken += int(r.get("hyper_pred") == gt and post_pred[k] != gt)
        n = fixed + broken
        if n == 0:
            continue
        risk = broken / n
        upper = wilson_upper(broken, n)
        coverage = len(sel) / len(changed)
        if upper <= alpha and (best[1] == 0 or coverage > best[4]):
            best = (tau, len(sel), risk, upper, coverage)
    return best


def bootstrap_delta(rows, preds, repeats=2000, seed=42):
    import random
    by_album = defaultdict(list)
    for key, row in rows.items():
        by_album[str(key[0])].append((row, preds[key]))
    albums = sorted(by_album)
    rng = random.Random(seed)
    deltas = []
    for _ in range(repeats):
        old = new = total = 0
        for _ in albums:
            album = albums[rng.randrange(len(albums))]
            for row, pred in by_album[album]:
                for gt in row.get("gt") or []:
                    total += 1
                    old += int(row.get("hyper_pred") == gt)
                    new += int(pred == gt)
        deltas.append(100.0 * (new - old) / total if total else 0.0)
    ordered = sorted(deltas)
    return {"delta_ci95": [ordered[int(0.025 * repeats)], ordered[min(repeats - 1, int(0.975 * repeats))]],
            "p": min(1.0, 2.0 * min(sum(x <= 0 for x in deltas) / repeats,
                                     sum(x >= 0 for x in deltas) / repeats)),
            "repeats": repeats, "unit": "album"}


def main():
    data = E.rpc._setup()
    splits = json.loads((E.settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        _, cache = E._load_cache(splits[split])
        for key, row in data[split].items():
            raw = cache.get(key) or {}
            view = raw.get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []

    paths = {split: chc.enumerate_cycle_paths(data[split], max_hops=3)
             for split in ("train", "val", "test")}
    rules, prior = chc.mine_composition_rules(data["train"], paths["train"])
    cfg = SELECTED["profile_config"]
    profiles = {split: chc.build_cycle_profile(data[split], paths[split], rules, prior, **cfg)
                for split in ("val", "test")}

    # 1) grid calibrate temperature / beta on val by accuracy and NLL
    grid = []
    for beta, temp in product((0.0, 0.25, 0.5, 1.0, 2.0), (0.5, 0.75, 1.0, 1.5, 2.0)):
        preds, nll = {}, 0.0
        total = 0
        for key, row in data["val"].items():
            post, pred = posterior(row, profiles["val"].get(key) or {}, beta, temp)
            preds[key] = pred
            for gt in row.get("gt") or []:
                total += 1
                nll -= math.log(max(post.get(int(gt), 1e-9), 1e-9))
        acc = eval_pred(data["val"], preds)["accuracy"]
        grid.append({"beta": beta, "temp": temp, "val_acc": acc,
                     "val_nll": nll / total if total else 1e9})
    best = max(grid, key=lambda x: (x["val_acc"], -x["beta"]))
    best_nll = min(grid, key=lambda x: (x["val_nll"], x["beta"]))
    beta, temp = best["beta"], best["temp"]
    print("calibrated", best, "best_nll", best_nll)

    out = {"selected_profile": cfg, "calibration": best, "calibration_nll": best_nll,
           "grid_top": sorted(grid, key=lambda x: -x["val_acc"])[:5],
           "grid_top_nll": sorted(grid, key=lambda x: x["val_nll"])[:5],
           "splits": {}}

    # 2) per-split posterior, existing cycle, and conformal sweep
    post_pred, post_conf = {}, {}
    for split in ("val", "test"):
        rows = data[split]
        preds, confs = {}, {}
        for key, row in rows.items():
            post, pred = posterior(row, profiles[split].get(key) or {}, beta, temp)
            preds[key] = pred
            confs[key] = post.get(pred, 0.0) if post else 0.0
        post_pred[split], post_conf[split] = preds, confs
        base_pred = {k: r.get("hyper_pred") for k, r in rows.items()}
        base_metric = eval_pred(rows, base_pred)
        post_metric = eval_pred(rows, preds)
        cycle_rows = chc.rerank(rows, profiles[split], **SELECTED["rerank_config"])
        cycle_pred = {k: v.get("cycle_pred") for k, v in cycle_rows.items()}
        cycle_metric = eval_pred(rows, cycle_pred)
        out["splits"][split] = {
            "base": {**base_metric, **shift(rows, base_pred)},
            "posterior": {**post_metric, **shift(rows, preds)},
            "cycle": {**cycle_metric, **shift(rows, cycle_pred)},
        }
        if split in ("val", "test"):
            details = []
            for key, row in rows.items():
                prof = profiles[split].get(key) or {}
                base = base_dist(row)
                struct = prof.get("scores") or {}
                base_pred_k = row.get("hyper_pred")
                new_pred = preds[key]
                gt = [int(x) for x in (row.get("gt") or [])]
                kind = ("fix" if new_pred != base_pred_k and new_pred in gt and base_pred_k not in gt
                        else "break" if new_pred != base_pred_k and base_pred_k in gt and new_pred not in gt
                        else "changed_other" if new_pred != base_pred_k else "same")
                support = []
                for b in (prof.get("branches") or [])[:4]:
                    support.append({
                        "support_keys": [list(x) for x in b.get("support_keys") or []],
                        "order": b.get("order"),
                        "strength": b.get("strength"),
                        "scores": b.get("scores"),
                    })
                details.append({
                    "album": str(key[0]), "pair": list(key[1]),
                    "gt": gt, "base_pred": base_pred_k, "post_pred": new_pred,
                    "kind": kind, "post_conf": post_conf[split][key],
                    "base_margin": (max(base.values()) - sorted(base.values(), reverse=True)[1]
                                    if len(base) > 1 else max(base.values(), default=0.0)),
                    "base_dist": base, "struct_scores": struct,
                    "n_independent": prof.get("n_independent", 0),
                    "supported_heads": prof.get("supported_heads"),
                    "branches": support,
                })
            out[f"{split}_details"] = details
        print(split, json.dumps(out["splits"][split], ensure_ascii=False)[:1200])

    out["conformal"] = {}
    for alpha in (0.10, 0.20, 0.30, 0.40):
        tau, n_sel, val_risk, val_upper, val_cov = choose_tau(
            data["val"], post_pred["val"], post_conf["val"], alpha=alpha)
        entry = {"alpha": alpha, "tau": tau, "val_selected": n_sel,
                 "val_risk": val_risk, "val_upper": val_upper, "val_coverage": val_cov}
        for split in ("val", "test"):
            rows = data[split]
            conf_pred = {k: (post_pred[split][k]
                             if post_pred[split][k] != rows[k].get("hyper_pred")
                             and post_conf[split][k] >= tau
                             else rows[k].get("hyper_pred")) for k in rows}
            entry[split] = {**eval_pred(rows, conf_pred), **shift(rows, conf_pred)}
        out["conformal"][str(alpha)] = entry
        print("conformal", alpha, json.dumps(entry, ensure_ascii=False)[:900])

    out["posterior_bootstrap_test"] = bootstrap_delta(data["test"], post_pred["test"])
    print("bootstrap", out["posterior_bootstrap_test"])

    # 3) NLL-selected posterior (sensitivity check)
    nll_pred = {}
    for key, row in data["test"].items():
        nll_pred[key] = posterior(row, profiles["test"].get(key) or {},
                                  best_nll["beta"], best_nll["temp"])[1]
    out["posterior_nll_selected_test"] = {
        **eval_pred(data["test"], nll_pred), **shift(data["test"], nll_pred)}

    # 4) test risk-coverage curve for the posterior (oracle analysis, not selection)
    changed = [(key, row) for key, row in data["test"].items()
               if post_pred["test"][key] != row.get("hyper_pred")]
    curve = []
    for tau in sorted({float(post_conf["test"][k]) for k, _ in changed}, reverse=True):
        sel = [(k, r) for k, r in changed if post_conf["test"][k] >= tau]
        fixed = broken = 0
        for k, r in sel:
            for gt in r.get("gt") or []:
                fixed += int(r.get("hyper_pred") != gt and post_pred["test"][k] == gt)
                broken += int(r.get("hyper_pred") == gt and post_pred["test"][k] != gt)
        n = fixed + broken
        curve.append({"tau": tau, "coverage": len(sel) / len(changed),
                      "precision": fixed / n if n else 0.0,
                      "risk": broken / n if n else 0.0,
                      "selected": len(sel)})
    out["posterior_risk_coverage_test"] = curve
    print("curve points", len(curve), "max coverage", max((p["coverage"] for p in curve), default=0.0))

    outp = WORKSPACE / "analysis" / "cross_photo" / "bayes_proto_results.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", outp)


if __name__ == "__main__":
    main()
