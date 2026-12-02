#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GoH + GoHC on the OFFICIAL PIPA split, as far as the frozen artifacts allow.

Protocol that is actually executable
-------------------------------------
* Split: official PIPA (13,729 / 709 / 5,106 relation instances; 389 / 8 / 161
  photosets for train / val / test).  Images and photosets are disjoint across
  splits (audited).  Ground truth and the relation label map are aligned.
* Candidates: official GLM-5.3-flash full-image candidates for val (586) and
  test (4,318); the legacy Qwen artifact (`ml_edges_results_pipa.jsonl`,
  12,057 unique person-pair edges) is the only candidate pool available on
  official train.  The paper's mainline candidates are Qwen3-VL-30B on the
  custom album split, so no same-model train/val/test candidate set exists.
* Identity: person ids for the album graph come from
  `official_person_map.json` (constraint-reconstructed); pairs whose identity
  is under-determined receive photo-local synthetic ids and stay islands.

Two GoH variants are reported
-----------------------------
A. `rank_only`:  rho_x = 1 (the paper's "w/o learned reliability" ablation).
   This is fully evaluation-consistent: nothing is trained, so there is no
   train/test MLLM mismatch.
B. `proxy_reliability`: the paper's 58-feature GBDT reliability head trained on
   the official-train legacy Qwen candidates and applied to GLM val/test.
   Clearly a cross-model proxy.

GoHC (path composition + related pair + gate) is run on top of both.  The
composition tensor N(body, c) is mined from official TRAIN GT only; profile and
rerank settings are selected on official VAL only; official TEST is evaluated
once with frozen settings.  Official test performance is reported both
coverage-conditionally and with abstentions counted as errors over the full
official denominator.

Run:
  python run_official_goh_gohc.py
"""
from __future__ import annotations

import os
# The DSH file sandbox blocks the named pipes joblib/OpenMP use for worker
# pools.  Single-threaded training is deterministic and numerically equal.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import json
import math
import platform
import random
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
CODE = ROOT / "main_84.77" / "code" / "Album2Hypergraph_v2"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(CODE),
                str(CODE / "experiments")]

import common  # noqa: E402
import experiment_candidate_hypergraph_reliability as ch  # noqa: E402
import experiment_candidate_hypergraph_selective as selective  # noqa: E402
from models import cycle_hyperedge_constraint as chc  # noqa: E402
from models import gohc as gohc_mod  # noqa: E402

OUT = ROOT / "analysis" / "official_split"
RESULT_JSON = OUT / "official_goh_gohc_results.json"
RESULT_MD = OUT / "official_goh_gohc_report.md"

PROFILE_GRID = {
    "min_support": (3, 5, 10),
    "min_album_support": (2, 3),
    "min_confidence": (0.40, 0.50, 0.60),
    "top_labels": (2,),
    "max_branches": (2, 4),
}
RERANK_GRID = {
    "alpha": (0.25, 0.40, 0.55, 0.70),
    "replacement_alpha": (0.55, 0.75, 0.90),
    "confirmation_alpha": (0.10, 0.25),
    "min_independent": (2,),
    "structural_margin": (0.02, 0.05, 0.10),
}
FROZEN_PROFILE = {"min_support": 3, "min_album_support": 2, "min_confidence": 0.60,
                  "top_labels": 2, "max_branches": 4}
FROZEN_RERANK = {"alpha": 0.25, "replacement_alpha": 0.75,
                 "confirmation_alpha": 0.10, "min_independent": 2,
                 "structural_margin": 0.02}
RELATED_GAMMAS = (0.05, 0.10, 0.20)
RELATED_MARGINS = (0.10, 0.20)
FROZEN_RELATED = {"gamma": 0.20, "margin_limit": 0.20, "retrieval_limit": 4}


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _label_from_scores(scores, order_hint=None):
    if not scores:
        return None
    return max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def eval_preds(preds, split_pairs):
    correct = total = 0
    for key, sp in split_pairs.items():
        pred = preds.get(key)
        for gt in sp["edges"]:
            total += 1
            correct += int(pred == gt)
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total}


def eval_mllm_top1(split_pairs):
    correct = total = 0
    for sp in split_pairs.values():
        for gt, pred in zip(sp["edges"], sp["mllm_top1"]):
            total += 1
            correct += int(pred == gt)
    return {"accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total}


def shift_metrics(base_preds, new_preds, split_pairs):
    fixed = broken = changed_pairs = 0
    for key, sp in split_pairs.items():
        old, new = base_preds.get(key), new_preds.get(key)
        changed_pairs += int(old != new)
        for gt in sp["edges"]:
            fixed += int(old != gt and new == gt)
            broken += int(old == gt and new != gt)
    n = fixed + broken
    if n:
        tail = sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / 2 ** n
        mcnemar = min(1.0, 2.0 * tail)
    else:
        mcnemar = 1.0
    return {"fix_edges": fixed, "break_edges": broken,
            "net_edges": fixed - broken, "changed_pairs": changed_pairs,
            "attempt_precision": fixed / n if n else 0.0,
            "mcnemar_exact_p": mcnemar}


def full_denominator_metrics(split, covered):
    official = len(common.official_pairs(split))
    covered_total = covered["total"]
    return {
        "official_instances": official,
        "covered_instances": covered_total,
        "uncovered_instances_abstain_wrong": official - covered_total,
        "coverage": covered_total / official if official else 0.0,
        "accuracy_coverage_conditional": covered["accuracy"],
        "accuracy_full_denominator_abstain_wrong": (
            100.0 * covered["correct"] / official if official else 0.0),
    }


def album_bootstrap(base_preds, new_preds, split_pairs, repeats=2000, seed=42):
    by_album = defaultdict(list)
    for key, sp in split_pairs.items():
        by_album[key[0]].append((key, sp))
    albums = sorted(by_album)
    rng = random.Random(seed)
    deltas = []
    for _ in range(repeats):
        old = new = total = 0
        for _ in albums:
            album = albums[rng.randrange(len(albums))]
            for key, sp in by_album[album]:
                b, n = base_preds.get(key), new_preds.get(key)
                for gt in sp["edges"]:
                    total += 1
                    old += int(b == gt)
                    new += int(n == gt)
        deltas.append(100.0 * (new - old) / total if total else 0.0)
    ordered = sorted(deltas)
    return {"delta_ci95": [ordered[int(0.025 * repeats)],
                           ordered[min(repeats - 1, int(0.975 * repeats))]],
            "cluster_bootstrap_p": min(1.0, 2.0 * min(
                sum(x <= 0 for x in deltas) / repeats,
                sum(x >= 0 for x in deltas) / repeats)),
            "repeats": repeats, "unit": "photoset"}


# --------------------------------------------------------------------------- #
# GoHC helpers (same semantics as experiment_cycle_hyperedge_constraint)
# --------------------------------------------------------------------------- #
def derive_family_weights(rows, profiles, rerank_cfg):
    trial = chc.rerank(rows, profiles, **rerank_cfg)
    totals, breaks = Counter(), Counter()
    for key, row in rows.items():
        old, new = row.get("hyper_pred"), trial[key].get("cycle_pred")
        if old == new:
            continue
        family = chc.relation_family(new)
        for gt in row.get("gt") or []:
            totals[family] += 1
            breaks[family] += int(old == gt and new != gt)
    weights = {family: max(0.80, min(1.05,
                                  1.05 - 0.25 * ((breaks[family] + 2.0) /
                                                 (totals[family] + 4.0))))
               for family in totals}
    diagnostics = {family: {"breaks": breaks[family], "attempts": totals[family],
                            "break_rate": (breaks[family] / totals[family]
                                           if totals[family] else 0.0)}
                   for family in totals}
    return weights, diagnostics


def _precision(shift):
    attempted = shift["fix_edges"] + shift["break_edges"]
    return shift["fix_edges"] / attempted if attempted else 0.0


def select_val_config(rows_val, paths_val, rules, prior, logger):
    catalog = []
    for (min_support, min_album_support, min_confidence,
         max_branches) in product(
            PROFILE_GRID["min_support"], PROFILE_GRID["min_album_support"],
            PROFILE_GRID["min_confidence"], PROFILE_GRID["max_branches"]):
        profile_cfg = {"min_support": min_support,
                       "min_album_support": min_album_support,
                       "min_confidence": min_confidence,
                       "top_labels": 2, "max_branches": max_branches}
        profiles = chc.build_cycle_profile(rows_val, paths_val, rules, prior,
                                           **profile_cfg)
        for alpha, replacement_alpha, confirmation_alpha, structural_margin in product(
                RERANK_GRID["alpha"], RERANK_GRID["replacement_alpha"],
                RERANK_GRID["confirmation_alpha"], RERANK_GRID["structural_margin"]):
            rerank_cfg = {"alpha": alpha,
                          "replacement_alpha": replacement_alpha,
                          "confirmation_alpha": confirmation_alpha,
                          "min_independent": 2,
                          "structural_margin": structural_margin}
            family_weights, family_diagnostics = derive_family_weights(
                rows_val, profiles, rerank_cfg)
            rerank_cfg["family_weights"] = family_weights
            corrected = chc.rerank(rows_val, profiles, **rerank_cfg)
            preds = {k: v.get("cycle_pred") for k, v in corrected.items()}
            metric = eval_preds(preds, {k: {"edges": r.get("gt") or []}
                                        for k, r in rows_val.items()})
            shift = shift_metrics({k: r.get("hyper_pred") for k, r in rows_val.items()},
                                  preds,
                                  {k: {"edges": r.get("gt") or []}
                                   for k, r in rows_val.items()})
            catalog.append({"profile_config": profile_cfg,
                            "rerank_config": rerank_cfg,
                            "family_diagnostics": family_diagnostics,
                            **metric, **shift})
    selected = max(catalog, key=lambda x: (x["accuracy"],
                                           _precision(x),
                                           -x["break_edges"],
                                           -x["changed_pairs"]))
    logger(f"  val catalog size {len(catalog)}; selected val acc "
           f"{selected['accuracy']:.4f} (profile={selected['profile_config']}, "
           f"alpha={selected['rerank_config']['alpha']}, "
           f"repl={selected['rerank_config']['replacement_alpha']}, "
           f"margin={selected['rerank_config']['structural_margin']})")
    return selected, catalog


def cycle_stage(rows_val, rows_test, train_rows, logger):
    paths_train = chc.enumerate_cycle_paths(train_rows, max_hops=3)
    paths_val = chc.enumerate_cycle_paths(rows_val, max_hops=3)
    paths_test = chc.enumerate_cycle_paths(rows_test, max_hops=3)
    rules, prior = chc.mine_composition_rules(train_rows, paths_train)
    logger(f"  composition rules mined on official train GT: {len(rules)}")

    selected, catalog = select_val_config(rows_val, paths_val, rules, prior, logger)

    out = {"rules": len(rules),
           "rule_order_hist": dict(Counter(len(k) for k in rules)),
           "path_coverage": {},
           "selected": {k: selected[k] for k in
                        ("profile_config", "rerank_config", "accuracy", "fix_edges",
                         "break_edges", "changed_pairs")}}
    for name, rows, paths in (("train", train_rows, paths_train),
                              ("val", rows_val, paths_val),
                              ("test", rows_test, paths_test)):
        out["path_coverage"][name] = {
            "pairs": len(rows),
            "pairs_with_paths": sum(bool(paths.get(k)) for k in rows),
            "path_instances": sum(len(v) for v in paths.values()),
        }

    profiles_val = chc.build_cycle_profile(rows_val, paths_val, rules, prior,
                                           **selected["profile_config"])
    profiles_test = chc.build_cycle_profile(rows_test, paths_test, rules, prior,
                                            **selected["profile_config"])
    corrected_val = chc.rerank(rows_val, profiles_val,
                               **selected["rerank_config"])
    corrected_test = chc.rerank(rows_test, profiles_test,
                                **selected["rerank_config"])

    def _pack(rows, corrected, split):
        base = {k: r.get("hyper_pred") for k, r in rows.items()}
        new = {k: v.get("cycle_pred") for k, v in corrected.items()}
        sp = {k: {"edges": r.get("gt") or []} for k, r in rows.items()}
        return {"_preds": new,
                "metrics": eval_preds(new, sp),
                "shift": shift_metrics(base, new, sp),
                "coverage": full_denominator_metrics(split, eval_preds(new, sp)),
                "bootstrap": album_bootstrap(base, new, sp),
                "n_applied": sum(1 for v in corrected.values() if v.get("cycle_applied"))}

    out["val"] = _pack(rows_val, corrected_val, "val")
    out["test"] = _pack(rows_test, corrected_test, "test")

    # frozen paper configuration (no official-val tuning of profile or rerank;
    # the family weights are re-derived on official val because the paper's
    # values came from the custom validation albums)
    frozen_profiles_val = chc.build_cycle_profile(rows_val, paths_val, rules,
                                                  prior, **FROZEN_PROFILE)
    frozen_profiles_test = chc.build_cycle_profile(rows_test, paths_test, rules,
                                                   prior, **FROZEN_PROFILE)
    frozen = dict(FROZEN_RERANK)
    weights, diag = derive_family_weights(rows_val, frozen_profiles_val, frozen)
    frozen["family_weights"] = weights
    frozen_val = chc.rerank(rows_val, frozen_profiles_val, **frozen)
    frozen_test = chc.rerank(rows_test, frozen_profiles_test, **frozen)
    out["frozen_config"] = {
        "profile_config": FROZEN_PROFILE,
        "rerank_config": frozen,
        "family_diagnostics": diag,
        "val": _pack(rows_val, frozen_val, "val"),
        "test": _pack(rows_test, frozen_test, "test"),
    }
    out["_profiles_val"] = profiles_val
    out["_profiles_test"] = profiles_test
    out["_catalog"] = catalog
    return out


# --------------------------------------------------------------------------- #
# related-pair branch (candidate-closed, target-excluded)
# --------------------------------------------------------------------------- #
def related_apply(rows, related, gamma, margin_limit):
    preds = {}
    for key, row in rows.items():
        base = {int(k): float(v) for k, v in (row.get("hyper_scores") or {}).items()}
        candidates = {int(x) for x in (row.get("candidate_labels") or [])}
        scores = dict(base)
        if float(row.get("hyper_margin", 0.0)) <= margin_limit:
            for label, value in (related.get(key, {}).get("scores") or {}).items():
                if int(label) in candidates:
                    scores[int(label)] = scores.get(int(label), 0.0) + gamma * float(value)
        preds[key] = _label_from_scores(scores)
    return preds


def select_related(rows_val, rows_test, related_val, related_test):
    sp_val = {k: {"edges": r.get("gt") or []} for k, r in rows_val.items()}
    sp_test = {k: {"edges": r.get("gt") or []} for k, r in rows_test.items()}
    base_val = {k: r.get("hyper_pred") for k, r in rows_val.items()}
    base_test = {k: r.get("hyper_pred") for k, r in rows_test.items()}
    catalog = []
    for gamma, margin in product(RELATED_GAMMAS, RELATED_MARGINS):
        preds = related_apply(rows_val, related_val, gamma, margin)
        metric = eval_preds(preds, sp_val)
        shift = shift_metrics(base_val, preds, sp_val)
        catalog.append({"gamma": gamma, "margin_limit": margin, **metric, **shift})
    selected = max(catalog, key=lambda x: (x["accuracy"], _precision(x),
                                           -x["break_edges"], -x["gamma"], -x["margin_limit"]))
    best = {**selected}
    best["val"] = {"metrics": {k: selected[k] for k in ("accuracy", "correct", "total")},
                   "shift": {k: selected[k] for k in
                             ("fix_edges", "break_edges", "net_edges", "changed_pairs",
                              "attempt_precision", "mcnemar_exact_p")}}
    test_preds = related_apply(rows_test, related_test, selected["gamma"],
                               selected["margin_limit"])
    test_metric = eval_preds(test_preds, sp_test)
    best["test"] = {"metrics": test_metric,
                    "shift": shift_metrics(base_test, test_preds, sp_test),
                    "coverage": full_denominator_metrics("test", test_metric),
                    "bootstrap": album_bootstrap(base_test, test_preds, sp_test),
                    "_preds": test_preds}
    frozen_preds = related_apply(rows_test, related_test,
                                 FROZEN_RELATED["gamma"], FROZEN_RELATED["margin_limit"])
    frozen_metric = eval_preds(frozen_preds, sp_test)
    best["frozen"] = {"gamma": FROZEN_RELATED["gamma"],
                      "margin_limit": FROZEN_RELATED["margin_limit"],
                      "test": {"metrics": frozen_metric,
                               "shift": shift_metrics(base_test, frozen_preds, sp_test),
                               "coverage": full_denominator_metrics("test", frozen_metric)}}
    best["related_coverage"] = {
        name: {"pairs": len(rows),
               "pairs_with_related": sum(
                   1 for k in rows if (related.get(k, {}) or {}).get("related_count", 0)),
               "mean_related_count": (sum((related.get(k, {}) or {}).get("related_count", 0)
                                          for k in rows) / len(rows) if rows else 0.0)}
        for name, rows, related in (("val", rows_val, related_val),
                                    ("test", rows_test, related_test))}
    best["_catalog"] = catalog
    best["_test_preds"] = test_preds
    best["_val_preds"] = related_apply(rows_val, related_val, selected["gamma"],
                                       selected["margin_limit"])
    return best


def choose(base, cycle, related, strategy):
    c_change, r_change = cycle != base, related != base
    if strategy == "agreement_only":
        return cycle if c_change and cycle == related else base
    if strategy == "exclusive_union":
        if c_change and r_change:
            return cycle if cycle == related else base
        return cycle if c_change else related
    if strategy == "cycle_priority":
        return cycle if c_change else related
    if strategy == "related_priority":
        return related if r_change else cycle
    raise ValueError(strategy)


STRATEGIES = ("agreement_only", "exclusive_union", "cycle_priority",
              "related_priority")


def union_stage(rows_val, rows_test, cycle_val, cycle_test, related_val, related_test,
                logger):
    base_val = {k: r.get("hyper_pred") for k, r in rows_val.items()}
    base_test = {k: r.get("hyper_pred") for k, r in rows_test.items()}
    sp_val = {k: {"edges": r.get("gt") or []} for k, r in rows_val.items()}
    sp_test = {k: {"edges": r.get("gt") or []} for k, r in rows_test.items()}
    catalog = []
    for strategy in STRATEGIES:
        preds = {k: choose(base_val.get(k), cycle_val.get(k), related_val.get(k),
                           strategy) for k in rows_val}
        metric = eval_preds(preds, sp_val)
        shift = shift_metrics(base_val, preds, sp_val)
        catalog.append({"strategy": strategy, **metric, **shift})
    selected = max(catalog, key=lambda x: (x["accuracy"], _precision(x),
                                           -x["break_edges"]))
    out = {"selected_strategy": selected["strategy"], "val_catalog": catalog}
    for name, strategy in (("selected", selected["strategy"]),
                           ("frozen_exclusive_union", "exclusive_union")):
        preds = {k: choose(base_test.get(k), cycle_test.get(k), related_test.get(k),
                           strategy) for k in rows_test}
        metric = eval_preds(preds, sp_test)
        out[name] = {"strategy": strategy, "metrics": metric,
                     "shift": shift_metrics(base_test, preds, sp_test),
                     "coverage": full_denominator_metrics("test", metric),
                     "bootstrap": album_bootstrap(base_test, preds, sp_test),
                     "_preds": preds}
        out[name + "_val"] = {
            "metrics": eval_preds(
                {k: choose(base_val.get(k), cycle_val.get(k), related_val.get(k),
                           strategy) for k in rows_val}, sp_val)}
    logger(f"  union strategy selected on official val: {selected['strategy']} "
           f"(val acc {selected['accuracy']:.4f})")
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_arrays():
    records = {split: common.load_split_candidates(split)
               for split in ("train", "val", "test")}
    graphs = common.build_graphs([r for sp in ("train", "val", "test")
                                  for r in records[sp]])
    data = ch._build_nodes(graphs, mode="top3")
    data["_index"] = ch._prepare_index(data)
    pair_records = ch._records_by_pair(graphs)
    split_pairs = {sp: common.split_pairs_from_records(records[sp])
                   for sp in ("train", "val", "test")}
    album_sets = {sp: {r["album"] for r in records[sp]}
                  for sp in ("train", "val", "test")}
    return records, graphs, data, pair_records, split_pairs, album_sets


def run_variant(name, rows_train, rows_val, rows_test, logger, data=None, clf=None):
    """Run path GoHC + related branch + union for one GoH variant."""
    logger(f"\n=== GoHC on GoH variant: {name} ===")
    cycle = cycle_stage(rows_val, rows_test, rows_train, logger)
    related_val = gohc_mod.related_evidence(rows_val, retrieval_limit=4)
    related_test = gohc_mod.related_evidence(rows_test, retrieval_limit=4)
    related = select_related(rows_val, rows_test, related_val, related_test)

    cycle_val_preds = cycle["val"]["_preds"]
    cycle_test_preds = cycle["test"]["_preds"]
    related_val_preds = related["_val_preds"]
    related_test_preds = related["_test_preds"]
    union = union_stage(rows_val, rows_test, cycle_val_preds, cycle_test_preds,
                        related_val_preds, related_test_preds, logger)

    out = {"variant": name,
           "cycle": cycle,
           "related": related,
           "union": union}
    # strip predicate maps that would bloat the JSON
    for stage in ("cycle",):
        pass
    _strip(out)
    return out


def _strip(obj, depth=0):
    """Remove private helper payloads from serialisable report."""
    if isinstance(obj, dict):
        for key in list(obj.keys()):
            if not isinstance(key, str):
                continue
            if key in ("_profiles_val", "_profiles_test", "_catalog", "_test_preds",
                       "_val_preds"):
                obj.pop(key)
            elif key.startswith("_"):
                obj.pop(key)
            else:
                _strip(obj[key], depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            _strip(item, depth + 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def logger(msg):
        print(msg, flush=True)
        log_lines.append(str(msg))

    logger("loading official-split candidates and building GoH incidence ...")
    records, graphs, data, pair_records, split_pairs, album_sets = build_arrays()
    logger(f"  records: train {len(records['train'])}, val {len(records['val'])}, "
           f"test {len(records['test'])}")
    logger(f"  candidate nodes: {len(data['nodes'])}")

    # ------------------------------------------------------------------ #
    # baselines
    # ------------------------------------------------------------------ #
    baselines = {}
    for split in ("val", "test"):
        top1 = eval_mllm_top1(split_pairs[split])
        pooling = ch._predict_album_aggregate(pair_records, split_pairs[split],
                                              mode="top3")
        baselines[split] = {
            "mllm_top1": {**top1, "coverage": full_denominator_metrics(split, top1)},
            "album_top3_pooling": {
                "metrics": {k: pooling[k] for k in ("accuracy", "correct", "total")},
                "coverage": full_denominator_metrics(
                    split, {k: pooling[k] for k in ("accuracy", "correct", "total")}),
            },
        }
        logger(f"  [{split}] MLLM top-1 {top1['accuracy']:.4f} "
               f"({top1['correct']}/{top1['total']}); album top-3 pooling "
               f"{pooling['accuracy']:.4f} ({pooling['correct']}/{pooling['total']})")

    # ------------------------------------------------------------------ #
    # GoH variant A: rank-only aggregation (no learned reliability)
    # ------------------------------------------------------------------ #
    rho_uniform = {node.node_id: 1.0 for node in data["nodes"]}
    rows_rank = {}
    for split in ("train", "val", "test"):
        rows_rank[split] = selective._pair_trace(data, rho_uniform, pair_records,
                                          split_pairs[split])
    rank_goh = {}
    for split in ("val", "test"):
        metric = eval_preds({k: v.get("hyper_pred") for k, v in rows_rank[split].items()},
                            split_pairs[split])
        rank_goh[split] = {"metrics": metric,
                           "coverage": full_denominator_metrics(split, metric)}
        logger(f"  [{split}] GoH rank-only {metric['accuracy']:.4f} "
               f"({metric['correct']}/{metric['total']})")

    # ------------------------------------------------------------------ #
    # GoH variant B: proxy reliability head (train = legacy Qwen artifact)
    # ------------------------------------------------------------------ #
    logger("\nfitting the 58-feature reliability head on official-train "
           "candidates (legacy Qwen artifact) ...")
    Xtr, ytr, _ = ch._feature_matrix(data, "hypergraph", album_sets["train"])
    Xva, yva, _ = ch._feature_matrix(data, "hypergraph", album_sets["val"])
    clf, best_cfg, grid = ch._fit_reliability(Xtr, ytr, Xva, yva)
    logger(f"  reliability head selected on official val candidate AUC: {best_cfg}")
    rho = {}
    rows_proxy = {}
    for split in ("train", "val", "test"):
        rho[split] = ch._node_reliability_map(clf, data, "hypergraph",
                                              album_sets[split])
        rows_proxy[split] = selective._pair_trace(data, rho[split], pair_records,
                                           split_pairs[split])
    proxy_goh = {}
    for split in ("val", "test"):
        metric = eval_preds({k: v.get("hyper_pred") for k, v in rows_proxy[split].items()},
                            split_pairs[split])
        proxy_goh[split] = {"metrics": metric,
                            "coverage": full_denominator_metrics(split, metric)}
        logger(f"  [{split}] GoH proxy-reliability {metric['accuracy']:.4f} "
               f"({metric['correct']}/{metric['total']})")

    # ------------------------------------------------------------------ #
    # GoHC on both variants
    # ------------------------------------------------------------------ #
    variants = {}
    variants["rank_only"] = run_variant(
        "rank_only", rows_rank["train"], rows_rank["val"], rows_rank["test"], logger)
    variants["proxy_reliability"] = run_variant(
        "proxy_reliability", rows_proxy["train"], rows_proxy["val"],
        rows_proxy["test"], logger)

    # ------------------------------------------------------------------ #
    # assemble report
    # ------------------------------------------------------------------ #
    coverage = {}
    for split in ("train", "val", "test"):
        cov = common.coverage_counts(split)
        coverage[split] = cov
    identity = json.loads((OUT / "official_person_map_audit.json")
                          .read_text(encoding="utf-8"))
    report = {
        "task": "official PIPA split GoH + GoHC run",
        "generated_by": "main_84.77/code/Album2Hypergraph_v2/experiments/official_split/"
                        "run_official_goh_gohc.py",
        "environment": {"python": platform.python_version(),
                        "platform": platform.platform()},
        "protocol": {
            "split": "official PIPA (Sun et al. CVPR'17 annotator_consistency3)",
            "official_instances": {"train": 13729, "val": 709, "test": 5106},
            "candidate_models": {
                "test": "glm-5.3-flash full-image (frozen schema v3)",
                "val": "glm-5.3-flash full-image (frozen schema)",
                "train": "legacy Qwen artifact (ml_edges_results_pipa.jsonl)",
                "paper_mainline": "Qwen3-VL-30B on the custom album split "
                                  "(different split and candidate file)",
            },
            "alignment_level": "A2",
            "alignment_note": (
                "official split and labels are aligned and composition counts are "
                "mined from official-train GT only; but the candidate MLLM is not "
                "the same across train/val/test (legacy Qwen train vs GLM val/test) "
                "and candidate coverage of the official test set is 84.6%."),
            "identity_mapping": (
                "reconstructed per photo; 94.1% of candidate-covered test pairs and "
                "91.1% of val pairs have a uniquely resolved person pair; unresolved "
                "pairs use photo-local ids and cannot link across photos."),
            "no_test_tuning": "profile/rerank/related/union settings selected on "
                             "official val only; test evaluated once with frozen settings.",
            "abstain_handling": "pairs without candidates are counted wrong in the "
                               "full-denominator numbers and excluded from the "
                               "coverage-conditional numbers.",
        },
        "candidate_coverage": coverage,
        "baselines": baselines,
        "goh": {"rank_only": rank_goh,
                "proxy_reliability": {
                    **proxy_goh,
                    "fit": {"selected_hyperparameters": best_cfg,
                            "grid": grid,
                            "train_nodes": int(len(ytr)),
                            "val_nodes": int(len(yva)),
                            "train_positive_rate": float(
                                sum(int(v) for v in ytr) / len(ytr))}}},
        "gohc": variants,
        "identity": identity.get("splits", {}),
        "identity_comparison_to_full_manifests": identity.get(
            "comparison_to_full_manifests", {}),
        "log": log_lines,
    }
    RESULT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    logger(f"\nsaved {RESULT_JSON}")
    logger("markdown report: run write_results_report.py on this JSON")


def write_markdown(report):
    cov = report["candidate_coverage"]
    lines = []
    a = lines.append
    a("# Official PIPA split: GoH + GoHC run")
    a("")
    a(f"> Generated by `{report['generated_by']}`  ")
    a(f"> Python {report['environment']['python']}")
    a("")
    a("## 1. What is aligned and what is not")
    a("")
    a("| Item | Official split | This run | Status |")
    a("|---|---|---|---|")
    a(f"| Split | 13,729 / 709 / 5,106 | same | aligned |")
    a(f"| GT labels | 16-class PIPA map | same (0 mismatches) | aligned |")
    a("| Composition counts N(b,c) | official train GT | official train GT | aligned |")
    a("| Profile/rerank selection | official val only | official val only | aligned |")
    a("| Candidates train | official train images | legacy Qwen artifact "
      f"({cov['train']['covered_pairs']}/{cov['train']['official_pairs']} pairs) | proxied |")
    a(f"| Candidates val | official val | GLM-5.3-flash ({cov['val']['covered_pairs']}"
      f"/{cov['val']['official_pairs']}) | model mismatch |")
    a(f"| Candidates test | official test | GLM-5.3-flash ({cov['test']['covered_pairs']}"
      f"/{cov['test']['official_pairs']}) | model mismatch |")
    a("| Person identity | not in split files | reconstructed | partially aligned |")
    a("")
    a("**Alignment level: A2.** The split, ground truth and the GoHC composition")
    a("tensor are aligned; the candidate MLLM is not the same across train/val/test")
    a("and the official test candidate coverage is 84.6%.")
    a("")
    a("## 2. Coverage and denominators")
    a("")
    a("| Split | Official instances | Candidate-covered | Coverage | Abstain "
      "(counted wrong) |")
    a("|---|---:|---:|---:|---:|")
    for split in ("train", "val", "test"):
        c = cov[split]
        a(f"| {split} | {c['official_pairs']:,} | {c['covered_pairs']:,} | "
          f"{100*c['coverage']:.2f}% | {c['uncovered_pairs']:,} |")
    a("")
    a("## 3. Results (coverage-conditional / full denominator abstain-as-wrong)")
    a("")
    b = report["baselines"]
    a("| Stage | val acc (covered) | val acc (full) | test acc (covered) | "
      "test acc (full) |")
    a("|---|---:|---:|---:|---:|")
    for stage in ("mllm_top1", "album_top3_pooling"):
        v = b["val"][stage]
        t = b["test"][stage]
        a(f"| {stage} | {v['coverage']['accuracy_coverage_conditional']:.4f} | "
          f"{v['coverage']['accuracy_full_denominator_abstain_wrong']:.4f} | "
          f"{t['coverage']['accuracy_coverage_conditional']:.4f} | "
          f"{t['coverage']['accuracy_full_denominator_abstain_wrong']:.4f} |")
    g = report["goh"]
    for name, label in (("rank_only", "GoH rank-only"), ("proxy_reliability",
                                                         "GoH proxy reliability")):
        v = g[name]["val"]
        t = g[name]["test"]
        a(f"| {label} | {v['coverage']['accuracy_coverage_conditional']:.4f} | "
          f"{v['coverage']['accuracy_full_denominator_abstain_wrong']:.4f} | "
          f"{t['coverage']['accuracy_coverage_conditional']:.4f} | "
          f"{t['coverage']['accuracy_full_denominator_abstain_wrong']:.4f} |")
    for name, label in (("rank_only", "GoH rank-only + full GoHC"),
                        ("proxy_reliability", "GoH proxy + full GoHC")):
        union = report["gohc"][name]["union"]
        frozen = union["frozen_exclusive_union"]
        sel = union["selected"]
        a(f"| {label} (selected {sel['strategy']}) | "
          f"{union['selected_val']['metrics']['accuracy']:.4f} | - | "
          f"{sel['coverage']['accuracy_coverage_conditional']:.4f} | "
          f"{sel['coverage']['accuracy_full_denominator_abstain_wrong']:.4f} |")
        a(f"| {label} (paper frozen exclusive_union) | "
          f"{union['frozen_exclusive_union_val']['metrics']['accuracy']:.4f} | - | "
          f"{frozen['coverage']['accuracy_coverage_conditional']:.4f} | "
          f"{frozen['coverage']['accuracy_full_denominator_abstain_wrong']:.4f} |")
    a("")
    a("### GoHC branch detail (test, coverage-conditional)")
    a("")
    a("| Variant | Path GoHC | + related pair | Full union | Fix/Break/Net vs GoH |")
    a("|---|---:|---:|---:|---:|")
    for name in ("rank_only", "proxy_reliability"):
        v = report["gohc"][name]
        cyc = v["cycle"]["test"]
        rel = v["related"]["test"]
        un = v["union"]["frozen_exclusive_union"]
        a(f"| {name} | {cyc['metrics']['accuracy']:.4f} | "
          f"{rel['metrics']['accuracy']:.4f} | {un['metrics']['accuracy']:.4f} | "
          f"{un['shift']['fix_edges']}/{un['shift']['break_edges']}/"
          f"{un['shift']['net_edges']} |")
    a("")
    a("## 4. What remains for a fair official comparison")
    a("")
    a("1. Generate GLM (or any single model) candidates for official **train** and")
    a("   **val** so reliability is trained and selected on the same model as test.")
    a("2. Generate candidates for the 788 official test pairs currently missing")
    a("   full-image bboxes (2,140/2,452 images covered today).")
    a("3. Freeze the identity table before candidate generation; the current GLM")
    a("   records inherit a person-id mapping that is inconsistent with official")
    a("   face indices for ~6% of rows (see `official_person_map_audit.json`).")
    a("4. If the official protocol is single-image only, report the MLLM top-1 and")
    a("   a single-image GoH variant; the album-level numbers above use extra")
    a("   cross-photo evidence and must not be compared to pair-level baselines")
    a("   as a like-for-like result.")
    a("")
    RESULT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
