#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Optimization variants 2-5 on the custom split (no cross-conformal).

2) iterative ICM: recompute structural scores from updated posteriors
3) album-level context prior
4) base-margin-aware risk decision
5) matched controls: shuffled structure / shuffled evidence

Output: analysis/cross_photo/bayes_opt_results.json
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT.parents[1]
WORKSPACE = ROOT.parents[2]
EXP = ROOT / "experiments"
sys.path[:0] = [str(ROOT), str(EXP), str(ROOT / "experiments" / "cross_photo")]

import bayes_proto as bp  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402


def eval_rows(rows, preds):
    return {**bp.eval_pred(rows, preds), **bp.shift(rows, preds)}


def calibrate(rows, profiles, grid_beta=(0.0, 0.25, 0.5, 1.0, 2.0),
              grid_temp=(0.5, 0.75, 1.0, 1.5, 2.0)):
    best = None
    for beta, temp in product(grid_beta, grid_temp):
        preds = {}
        nll = 0.0
        total = 0
        for key, row in rows.items():
            post, pred = bp.posterior(row, profiles.get(key) or {}, beta, temp)
            preds[key] = pred
            for gt in row.get("gt") or []:
                total += 1
                nll -= math.log(max(post.get(int(gt), 1e-9), 1e-9))
        acc = bp.eval_pred(rows, preds)["accuracy"]
        rec = {"beta": beta, "temp": temp, "val_acc": acc,
               "val_nll": nll / total if total else 1e9}
        if best is None or (rec["val_acc"], -rec["beta"]) > (best["val_acc"], -best["beta"]):
            best = rec
    return best


def posterior_all(rows, profiles, beta, temp):
    preds, confs, dists = {}, {}, {}
    for key, row in rows.items():
        post, pred = bp.posterior(row, profiles.get(key) or {}, beta, temp)
        dists[key] = post
        preds[key] = pred
        confs[key] = post.get(pred, 0.0) if post else 0.0
    return preds, confs, dists


def profiles_from_q(rows, q, paths, rules, prior, cfg):
    rows2 = {}
    for key, row in rows.items():
        r = dict(row)
        r["hyper_scores"] = {int(l): float(q.get(key, {}).get(int(l), 0.0))
                             for l in (row.get("candidate_labels") or [])}
        rows2[key] = r
    return chc.build_cycle_profile(rows2, paths, rules, prior, **cfg)


def evaluate_icm(data, paths, rules, prior, cfg, beta, temp, splits=("val", "test"), iters=3):
    out = {}
    q = {split: {key: bp.base_dist(row) for key, row in data[split].items()}
         for split in splits}
    profiles = {split: profiles_from_q(data[split], q[split], paths[split], rules, prior, cfg)
                for split in splits}
    for it in range(iters + 1):
        preds, confs, dists = {}, {}, {}
        for split in splits:
            preds[split], confs[split], dists[split] = posterior_all(
                data[split], profiles[split], beta, temp)
            out.setdefault(split, []).append(eval_rows(data[split], preds[split]))
        if it == iters:
            break
        for split in splits:
            q[split] = dists[split]
            profiles[split] = profiles_from_q(data[split], q[split], paths[split], rules, prior, cfg)
    return out


def album_context(rows, dists, gamma, base_dist_map):
    by_album = defaultdict(list)
    for key in rows:
        by_album[str(key[0])].append(key)
    prior = {}
    for album, keys in by_album.items():
        acc = defaultdict(float)
        for key in keys:
            for label, p in (dists.get(key) or {}).items():
                acc[int(label)] += p
        z = sum(acc.values()) or 1.0
        prior[album] = {k: v / z for k, v in acc.items()}
    preds, confs = {}, {}
    for key, row in rows.items():
        dist = dists.get(key) or base_dist_map.get(key) or {}
        ap = prior.get(str(key[0])) or {}
        logits = {}
        for label, p in dist.items():
            logits[int(label)] = math.log(max(p, 1e-9)) + gamma * math.log(max(ap.get(int(label), 1e-6), 1e-6))
        if not logits:
            preds[key] = row.get("hyper_pred")
            confs[key] = 0.0
            continue
        z = sum(math.exp(v) for v in logits.values()) or 1.0
        post = {k: math.exp(v) / z for k, v in logits.items()}
        pred = max(post, key=lambda x: (post[x], -x))
        preds[key] = pred
        confs[key] = post[pred]
    return preds, confs


def margin_risk(rows, dists, base_dist_map, lam):
    """Penalize changing labels when the base distribution is confident."""
    preds, confs = {}, {}
    for key, row in rows.items():
        dist = dists.get(key) or {}
        base = base_dist_map.get(key) or {}
        base_pred = row.get("hyper_pred")
        base_margin = (max(base.values()) - sorted(base.values(), reverse=True)[1]
                       if len(base) > 1 else max(base.values(), default=0.0))
        score = {}
        for label, p in dist.items():
            score[int(label)] = p - (lam * base_margin if int(label) != base_pred else 0.0)
        pred = max(score, key=lambda x: (score[x], -x)) if score else base_pred
        preds[key] = pred
        confs[key] = score.get(pred, 0.0)
    return preds, confs


def main():
    data = bp.E.rpc._setup()
    splits = json.loads((bp.E.settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        _, cache = bp.E._load_cache(splits[split])
        for key, row in data[split].items():
            raw = cache.get(key) or {}
            view = raw.get("hypergraph_view") or {}
            row["selected_hyperedges"] = view.get("selected_hyperedges") or []
    paths = {split: chc.enumerate_cycle_paths(data[split], max_hops=3)
             for split in ("train", "val", "test")}
    rules, prior = chc.mine_composition_rules(data["train"], paths["train"])
    cfg = bp.SELECTED["profile_config"]
    profiles = {split: chc.build_cycle_profile(data[split], paths[split], rules, prior, **cfg)
                for split in ("val", "test")}

    cal = calibrate(data["val"], profiles["val"])
    beta, temp = cal["beta"], cal["temp"]
    print("calibration", cal)
    base_dist_map = {split: {k: bp.base_dist(r) for k, r in data[split].items()}
                     for split in ("val", "test")}
    base_pred = {split: {k: r.get("hyper_pred") for k, r in data[split].items()}
                 for split in ("val", "test")}

    out = {"calibration": cal, "variants": {}}

    # 0) base posterior
    for split in ("val", "test"):
        preds, confs, dists = posterior_all(data[split], profiles[split], beta, temp)
        out["variants"].setdefault("posterior", {})[split] = eval_rows(data[split], preds)
    print("posterior", json.dumps(out["variants"]["posterior"], ensure_ascii=False)[:500])

    # 2) iterative ICM
    icm = evaluate_icm(data, paths, rules, prior, cfg, beta, temp, iters=3)
    out["variants"]["icm"] = icm
    print("icm", json.dumps({s: v[-1] for s, v in icm.items()}, ensure_ascii=False)[:800])

    # 3) album context
    post_pred, post_conf, post_dist = {}, {}, {}
    for split in ("val", "test"):
        post_pred[split], post_conf[split], post_dist[split] = posterior_all(
            data[split], profiles[split], beta, temp)
    album_grid = []
    for gamma in (0.0, 0.05, 0.1, 0.2, 0.4):
        preds, _ = album_context(data["val"], post_dist["val"], gamma, base_dist_map["val"])
        album_grid.append({"gamma": gamma, "val_acc": bp.eval_pred(data["val"], preds)["accuracy"]})
    best_gamma = max(album_grid, key=lambda x: (x["val_acc"], -x["gamma"]))["gamma"]
    out["album_context"] = {"grid": album_grid, "gamma": best_gamma, "splits": {}}
    for split in ("val", "test"):
        preds, _ = album_context(data[split], post_dist[split], best_gamma, base_dist_map[split])
        out["album_context"]["splits"][split] = eval_rows(data[split], preds)
    print("album_context", json.dumps(out["album_context"], ensure_ascii=False)[:700])

    # 4) base-margin-aware risk
    margin_grid = []
    for lam in (0.0, 0.1, 0.2, 0.5, 1.0, 2.0):
        preds, _ = margin_risk(data["val"], post_dist["val"], base_dist_map["val"], lam)
        margin_grid.append({"lam": lam, "val_acc": bp.eval_pred(data["val"], preds)["accuracy"]})
    best_lam = max(margin_grid, key=lambda x: (x["val_acc"], -x["lam"]))["lam"]
    out["margin_risk"] = {"grid": margin_grid, "lam": best_lam, "splits": {}}
    for split in ("val", "test"):
        preds, _ = margin_risk(data[split], post_dist[split], base_dist_map[split], best_lam)
        out["margin_risk"]["splits"][split] = eval_rows(data[split], preds)
    print("margin_risk", json.dumps(out["margin_risk"], ensure_ascii=False)[:700])

    # 4b) family abstention: only change families represented in val changes
    supported = {chc.relation_family(post_pred["val"][key])
                 for key, row in data["val"].items()
                 if post_pred["val"][key] != row.get("hyper_pred")}
    out["family_abstention"] = {"supported_families": sorted(supported), "splits": {}}
    for split in ("val", "test"):
        preds = {}
        for key, row in data[split].items():
            old = row.get("hyper_pred")
            new = post_pred[split][key]
            use = (new != old and new is not None
                   and chc.relation_family(new) in supported)
            preds[key] = new if use else old
        out["family_abstention"]["splits"][split] = eval_rows(data[split], preds)
    print("family_abstention", json.dumps(out["family_abstention"], ensure_ascii=False)[:700])

    # 5) matched controls: shuffle structure / evidence
    rng = random.Random(42)
    for split in ("test",):
        keys = list(data[split])
        shuffled_struct = {}
        for key in keys:
            src = keys[rng.randrange(len(keys))]
            shuffled_struct[key] = dict(profiles[split].get(src) or {})
        # post with shuffled structure (base stays correct)
        pred_s, conf_s, _ = posterior_all(data[split], shuffled_struct, beta, temp)
        # shuffle base evidence across pairs, keep structure at target
        rows_shuf = {}
        for key in keys:
            src = keys[rng.randrange(len(keys))]
            r = dict(data[split][key])
            r["hyper_scores"] = dict(data[split][src].get("hyper_scores") or {})
            rows_shuf[key] = r
        pred_b, conf_b, _ = posterior_all(rows_shuf, profiles[split], beta, temp)
        out["controls"] = {
            "shuffle_struct": eval_rows(data[split], pred_s),
            "shuffle_base": eval_rows(data[split], pred_b),
        }
    print("controls", json.dumps(out["controls"], ensure_ascii=False)[:600])

    outp = WORKSPACE / "analysis" / "cross_photo" / "bayes_opt_results.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", outp)


if __name__ == "__main__":
    main()
