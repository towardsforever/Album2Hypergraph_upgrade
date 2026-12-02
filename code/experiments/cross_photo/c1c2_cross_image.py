# -*- coding: utf-8 -*-
"""C1 + C2: does the method actually use multi-image evidence?

C1 (phenomenon):
  - pairs by #photos, same-pair cross-photo top-1 conflict rate;
  - MLLM top-1 accuracy by #photos;
  - cross-photo oracle (any-photo-correct) vs majority vote;
  - conflict rate by class.

C2 (causal ablation, keep-1):
  - for each test pair, keep only one photo (random, 5 seeds);
  - apply the frozen full-evidence GoH model to the keep-1 candidate graph;
  - compare pair-level accuracy on multi-photo pairs: full vs keep-1;
  - same for pooling and MLLM top-1.

Run:
    python Album2Hypergraph_v2/experiments/cross_photo/c1c2_cross_image.py --seeds 42,0,1,2,3
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import Counter, defaultdict

import numpy as np

from common import (
    OUT_DIR, evaluate_predictions, load_all, pair_gt_majority, write_json,
)
import experiment_candidate_hypergraph_reliability as base
from config import settings
from config.label_maps import STR_TO_LABEL_PIPA


# ---------------------------------------------------------------- C1
def _read_test_rows(splits):
    test_albums = {str(a) for a in splits["test"]}
    rows = []
    seen = set()
    with settings.PIPA_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if str(d["album_id"]) not in test_albums:
                continue
            key = (str(d["album_id"]), str(d["photo_id"]),
                   tuple(sorted((str(d["person1_id"]), str(d["person2_id"])))))
            if key in seen:
                continue
            seen.add(key)
            pl = d.get("pseudo_labels") or []
            top = pl[0] if pl else {}
            rel = top.get("relation")
            rows.append({
                "album": str(d["album_id"]),
                "photo": str(d["photo_id"]),
                "pair": key[2],
                "gt": d.get("ground_truth"),
                "top1": STR_TO_LABEL_PIPA.get(rel),
            })
    return rows


def c1(splits):
    rows = _read_test_rows(splits)
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[(r["album"], r["pair"])].append(r)

    def majority(vals):
        vals = [v for v in vals if isinstance(v, int)]
        if not vals:
            return None
        return Counter(vals).most_common(1)[0][0]

    groups = {"1": "1 photo", "2": "2 photos", "3": "3 photos", "4+": ">=4 photos"}
    out = {"pairs": len(by_pair), "rows": len(rows), "by_n_photos": {}}
    for g in groups:
        out["by_n_photos"][g] = {"pairs": 0, "rows": 0, "conflict_pairs": 0,
                                 "majority_correct": 0, "any_correct": 0,
                                 "row_top1_correct": 0}

    class_conflict = defaultdict(lambda: [0, 0])  # class -> [conflict, total]
    total_conflict = total_majority = total_any = 0
    pair_level = {}

    for (album, pair), rs in by_pair.items():
        nph = len({r["photo"] for r in rs})
        g = "1" if nph == 1 else "2" if nph == 2 else "3" if nph == 3 else "4+"
        top1s = [r["top1"] for r in rs]
        valid = [t for t in top1s if isinstance(t, int)]
        conflict = len(set(valid)) > 1
        gt = majority([r["gt"] for r in rs])
        maj = majority(top1s)
        any_ok = any(isinstance(t, int) and t == gt for t in top1s) if gt is not None else False
        maj_ok = maj is not None and maj == gt
        row_ok = sum(1 for r in rs if isinstance(r["top1"], int) and r["top1"] == gt) if gt is not None else 0
        b = out["by_n_photos"][g]
        b["pairs"] += 1
        b["rows"] += len(rs)
        b["conflict_pairs"] += int(conflict)
        b["majority_correct"] += int(maj_ok)
        b["any_correct"] += int(any_ok)
        b["row_top1_correct"] += row_ok
        if conflict:
            total_conflict += 1
        total_majority += int(maj_ok)
        total_any += int(any_ok)
        if gt is not None and conflict:
            class_conflict[gt][0] += 1
        if gt is not None:
            class_conflict[gt][1] += 1
        pair_level[(album, pair)] = {
            "n_photos": nph, "gt": gt, "majority_top1": maj,
            "majority_correct": maj_ok, "any_correct": any_ok,
        }

    for g, b in out["by_n_photos"].items():
        n = max(1, b["pairs"])
        b["conflict_rate"] = b["conflict_pairs"] / n
        b["majority_accuracy"] = b["majority_correct"] / n
        b["any_correct_rate"] = b["any_correct"] / n
        b["row_top1_accuracy"] = b["row_top1_correct"] / max(1, b["rows"])

    out["overall"] = {
        "pairs": len(by_pair),
        "rows": len(rows),
        "conflict_pairs": total_conflict,
        "conflict_rate": total_conflict / max(1, len(by_pair)),
        "majority_accuracy": total_majority / max(1, len(by_pair)),
        "any_correct_rate": total_any / max(1, len(by_pair)),
        "oracle_gap": (total_any - total_majority) / max(1, len(by_pair)),
        "single_photo_pair_rate": out["by_n_photos"]["1"]["pairs"] / max(1, len(by_pair)),
        "multi_photo_pair_rate": (len(by_pair) - out["by_n_photos"]["1"]["pairs"]) / max(1, len(by_pair)),
    }
    out["by_class_conflict"] = {
        str(c): {"conflict": v[0], "total": v[1], "rate": v[0] / max(1, v[1])}
        for c, v in sorted(class_conflict.items(), key=lambda kv: -kv[1][1])
    }
    out["pair_level"] = {f"{a}|{p[0]}|{p[1]}": v for (a, p), v in pair_level.items()}
    return out


# ---------------------------------------------------------------- C2
def _fast_fit(Xtr, ytr, seed=42):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(
        learning_rate=0.06, max_leaf_nodes=31, max_iter=220,
        l2_regularization=0.02, early_stopping=True,
        validation_fraction=0.15, random_state=seed)
    clf.fit(Xtr, ytr)
    return clf


def _select_one_photo_per_pair(graphs, albums, seed):
    """For each (album,pair), keep exactly one photo (random)."""
    rng = np.random.default_rng(seed)
    out = {}
    for aid, photos in graphs.items():
        if str(aid) not in albums:
            continue
        pair_photos = defaultdict(list)
        for photo, pdata in photos.items():
            for pair in pdata["pairs"]:
                pair_photos[tuple(pair)].append(str(photo))
        chosen = {}
        for pair, plist in pair_photos.items():
            chosen[pair] = plist[int(rng.integers(0, len(plist)))]
        keep = defaultdict(lambda: {"persons": set(), "pairs": {}})
        for pair, photo in chosen.items():
            rec = photos[photo]["pairs"].get(pair)
            if rec is None:
                continue
            keep[photo]["pairs"][pair] = rec
            keep[photo]["persons"].update(pair)
        out[str(aid)] = dict(keep)
    return out


def _pair_photos(data):
    out = defaultdict(set)
    for n in data["nodes"]:
        out[(n.album, n.pair)].add(n.photo)
    return out


def c2(loaded, seeds):
    data = loaded["data"]
    graphs = loaded["graphs"]
    splits = loaded["splits"]
    test_pairs = loaded["test_pairs"]
    train_ids = {str(a) for a in splits["train"]}
    test_albums = {str(a) for a in splits["test"]}

    print("[C2] training full-evidence GoH model ...", flush=True)
    Xtr, ytr, _ = base._feature_matrix(data, "hypergraph", train_ids, require_gt=True)
    clf = _fast_fit(Xtr, ytr)

    print("[C2] full-evidence predictions ...", flush=True)
    Xte, _, ids_te = base._feature_matrix(data, "hypergraph", test_albums, require_gt=False)
    rho = {int(i): float(p) for i, p in zip(ids_te, clf.predict_proba(Xte)[:, 1])}
    full_pred = base._infer_from_hypergraph(data, rho, test_pairs)["preds"]
    full_album = base._predict_album_aggregate(data["_pair_records"], test_pairs, mode="top3")
    full_pool = full_album["preds"]

    pp = _pair_photos(data)
    pair_gt = pair_gt_majority(test_pairs)
    groups = {"2": [], "3": [], "4+": []}
    for key in test_pairs:
        nph = len(pp.get(key, ()))
        if nph == 2:
            groups["2"].append(key)
        elif nph == 3:
            groups["3"].append(key)
        elif nph >= 4:
            groups["4+"].append(key)

    def acc(preds, keys):
        c = t = 0
        for k in keys:
            gt = pair_gt.get(k)
            if gt is None:
                continue
            t += 1
            c += int(preds.get(k) == gt)
        return c / t if t else None, c, t

    result = {
        "full": {}, "keep1": {}, "seeds": seeds,
        "protocol": {"classifier": "HGB fixed lr=0.06/31", "keep": "one random photo per pair"},
    }
    for g, keys in groups.items():
        a, c, t = acc(full_pred, keys)
        p, pc, pt = acc(full_pool, keys)
        result["full"][g] = {"l1": a, "l1_correct": c, "pool": p, "n": t}
    for g in groups:
        result["keep1"][g] = []

    for seed in seeds:
        print(f"[C2] seed={seed}: building keep-1 graph ...", flush=True)
        keep_graphs = _select_one_photo_per_pair(graphs, test_albums, seed)
        keep_data = base._build_nodes(keep_graphs, mode="top3")
        keep_data["_index"] = base._prepare_index(keep_data)
        keep_pairs_all = {k for k in keep_data["by_album_pair"]}
        keep_split = {k: {"edges": [pair_gt[k]]} for k in test_pairs
                      if k in keep_pairs_all and k in pair_gt}
        Xk, _, idk = base._feature_matrix(keep_data, "hypergraph", test_albums, require_gt=False)
        rk = {int(i): float(p) for i, p in zip(idk, clf.predict_proba(Xk)[:, 1])}
        keep_pred = base._infer_from_hypergraph(keep_data, rk, keep_split)["preds"]
        keep_rec = base._records_by_pair(keep_graphs)
        keep_pool = base._predict_album_aggregate(keep_rec, keep_split, mode="top3")["preds"]
        for g, keys in groups.items():
            a, c, t = acc(keep_pred, keys)
            p, pc, pt = acc(keep_pool, keys)
            result["keep1"][g].append({"seed": seed, "l1": a, "l1_correct": c,
                                       "pool": p, "pool_correct": pc, "n": t})

    # aggregate keep-1 across seeds
    for g in groups:
        rows = result["keep1"][g]
        result["keep1"][g] = {
            "l1_mean": float(np.mean([r["l1"] for r in rows])),
            "l1_std": float(np.std([r["l1"] for r in rows])),
            "pool_mean": float(np.mean([r["pool"] for r in rows])),
            "pool_std": float(np.std([r["pool"] for r in rows])),
            "per_seed": rows,
        }
        result["keep1"][g]["delta_l1"] = result["full"][g]["l1"] - result["keep1"][g]["l1_mean"]
        result["keep1"][g]["delta_pool"] = result["full"][g]["pool"] - result["keep1"][g]["pool_mean"]
    return result


def main(seeds):
    t0 = time.time()
    loaded = load_all()
    print("[C1] phenomenon ...", flush=True)
    c1_out = c1(loaded["splits"])
    print("[C2] keep-1 ablation ...", flush=True)
    c2_out = c2(loaded, seeds)
    out = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "c1": c1_out,
        "c2": c2_out,
        "runtime_sec": round(time.time() - t0, 1),
    }
    write_json("C1C2_results.json", out)

    print("\n=== C1 phenomenon ===")
    print("pairs %d rows %d | single-photo %.1f%% | conflict %.1f%% | majority %.2f%% | any-correct %.2f%%" % (
        c1_out["overall"]["pairs"], c1_out["overall"]["rows"],
        100 * c1_out["overall"]["single_photo_pair_rate"],
        100 * c1_out["overall"]["conflict_rate"],
        100 * c1_out["overall"]["majority_accuracy"],
        100 * c1_out["overall"]["any_correct_rate"]))
    for g in ("1", "2", "3", "4+"):
        b = c1_out["by_n_photos"][g]
        print("  %-5s pairs %4d conflict %.2f majority %.2f any %.2f row %.2f" % (
            g, b["pairs"], b["conflict_rate"], b["majority_accuracy"],
            b["any_correct_rate"], b["row_top1_accuracy"]))
    print("\n=== C2 keep-1 (pair-level accuracy) ===")
    print("%-5s %8s %8s %8s %8s %8s" % ("group", "full_l1", "keep_l1", "delta", "full_pool", "keep_pool"))
    for g in ("2", "3", "4+"):
        f = c2_out["full"][g]
        k = c2_out["keep1"][g]
        print("%-5s %8.4f %8.4f %8.4f %8.4f %8.4f" % (
            g, f["l1"], k["l1_mean"], k["delta_l1"], f["pool"], k["pool_mean"]))
    print("\noutput:", OUT_DIR / "C1C2_results.json")
    print("runtime %.1fs" % out["runtime_sec"])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,0,1,2,3")
    args = parser.parse_args()
    main([int(x) for x in args.seeds.split(",") if x.strip()])
