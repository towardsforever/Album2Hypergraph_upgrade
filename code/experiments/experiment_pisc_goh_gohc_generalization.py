"""PISC GoH -> GoHC generalization audit.

PISC does not provide album-level persistent person identities: person indices
are local to each source photo.  This experiment therefore instantiates the
same candidate-evidence method without inventing cross-photo identity links.
GoH retains the pair-local candidate set and the within-photo context/triad
incidences; the repeated-pair and pair-relation incidence families are marked
unavailable.  GoHC then consumes the frozen GoH distributions using the same
candidate-closed, target-excluded, single-pass structural correction.

The split unit is source photo.  GoH model selection uses train/validation
photos; the selected model is refit on development photos.  GoHC operating
parameters are transferred from PIPA without PISC test tuning.
"""
from __future__ import annotations

import json
import platform
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]

from config import settings
from config.label_maps import LABEL_TO_STR_PISC, STR_TO_LABEL_PISC
from experiments import experiment_candidate_hypergraph_reliability as core
from experiments import experiment_pisc_extreme_goh as structural
from models import cycle_hyperedge_constraint as chc
from models import pisc_extreme_goh as peg

SEED = 42
LABELS = sorted(LABEL_TO_STR_PISC)
CLASSES = tuple(LABEL_TO_STR_PISC[i] for i in LABELS)
RANK = (0.60, 0.30, 0.10)
CONFIDENCE = {
    "High": 3.0, "Moderately High": 2.0, "Moderate": 2.0,
    "Medium": 1.0, "Moderately Low": 0.0, "Low": 0.0,
    "Very Low": 0.0, "": 0.0,
}


def _normalise(values):
    total = float(sum(values))
    return [float(x) / total for x in values] if total > 0 else [0.0] * len(values)


def _load():
    # The shared feature code is label-count generic after setting NC.
    core.NC = len(LABELS)
    nodes = []
    by_album = defaultdict(list)
    by_album_pair = defaultdict(list)
    by_album_photo = defaultdict(list)
    by_record = defaultdict(list)
    by_photo_pair = defaultdict(set)
    gt_by_key = {}
    top1_by_key = {}

    with Path(settings.PISC_JSONL).open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            photo = str(item["photo_id"])
            pair = tuple(sorted((str(item["person1_id"]), str(item["person2_id"]))))
            gt_name = item.get("ground_truth")
            if gt_name not in STR_TO_LABEL_PISC:
                continue
            raw = []
            for rank, candidate in enumerate((item.get("pseudo_labels") or [])[:3]):
                name = candidate.get("relation")
                if name not in STR_TO_LABEL_PISC:
                    continue
                conf = candidate.get("confidence", "")
                raw.append((rank, name, conf, RANK[rank] * CONFIDENCE.get(conf, 0.0)))
            if not raw:
                continue
            masses = _normalise([x[3] for x in raw])
            if not any(masses):
                masses = _normalise([RANK[x[0]] for x in raw])
            key = (photo, pair)
            gt = STR_TO_LABEL_PISC[gt_name]
            gt_by_key[key] = gt
            top1_by_key[key] = STR_TO_LABEL_PISC[raw[0][1]]
            by_photo_pair[(photo, photo)].add(pair)
            for (rank, name, conf, _), q in zip(raw, masses):
                node = core.CandidateNode(
                    node_id=len(nodes), album=photo, photo=photo, pair=pair,
                    rank=rank, label=STR_TO_LABEL_PISC[name], rel_name=name,
                    conf=conf, q=q, gt=gt, mappable_record=True,
                )
                nodes.append(node)
                by_album[photo].append(node.node_id)
                by_album_pair[(photo, pair)].append(node.node_id)
                by_album_photo[(photo, photo)].append(node.node_id)
                by_record[(photo, photo, pair)].append(node.node_id)

    data = {
        "nodes": nodes, "by_album": by_album,
        "by_album_pair": by_album_pair, "by_album_photo": by_album_photo,
        "by_record": by_record, "by_photo_pair": by_photo_pair,
    }
    data["_index"] = core._prepare_index(data)
    return data, gt_by_key, top1_by_key


def _split(photo_ids):
    ids = sorted(photo_ids)
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    return set(ids[: int(.60 * n)]), set(ids[int(.60 * n): int(.75 * n)]), set(ids[int(.75 * n):])


def _fit_goh(data, train_ids, val_ids):
    xtr, ytr, _ = core._feature_matrix(data, "hypergraph", train_ids)
    xva, yva, _ = core._feature_matrix(data, "hypergraph", val_ids)
    _, selected, grid = core._fit_reliability(xtr, ytr, xva, yva)
    dev_ids = set(train_ids) | set(val_ids)
    xdev, ydev, _ = core._feature_matrix(data, "hypergraph", dev_ids)
    model = HistGradientBoostingClassifier(
        learning_rate=selected["learning_rate"],
        max_leaf_nodes=selected["max_leaf_nodes"], max_iter=220,
        l2_regularization=0.02, early_stopping=True,
        validation_fraction=0.15, random_state=SEED,
    )
    model.fit(xdev, ydev)
    return model, selected, grid


def _pair_rows(data, reliability, photo_ids, gt_by_key):
    nodes = data["nodes"]
    rows = {}
    for (photo, pair), ids in data["by_album_pair"].items():
        if photo not in photo_ids:
            continue
        pooling = Counter()
        goh = Counter()
        candidates = set()
        for node_id in ids:
            node = nodes[node_id]
            pooling[node.label] += node.q
            goh[node.label] += node.q * reliability.get(node_id, 0.0)
            candidates.add(node.label)
        pooling = peg.normalise(pooling)
        goh = peg.normalise(goh) if sum(goh.values()) > 0 else pooling
        pred = max(goh, key=lambda x: (goh[x], -x))
        rows[(photo, pair)] = {
            "gt": [gt_by_key[(photo, pair)]],
            "pooling_scores": pooling, "pooling_pred": max(pooling, key=lambda x: (pooling[x], -x)),
            "hyper_scores": goh, "hyper_pred": pred,
            "hyper_margin": peg.margin(goh),
            "candidate_labels": sorted(candidates),
        }
    return rows


def _metrics(rows, pred_key, score_key, base_key=None):
    truth, scores = [], []
    correct = changed = fix = broken = 0
    for row in rows.values():
        gt, pred = int(row["gt"][0]), int(row[pred_key])
        correct += pred == gt
        if base_key is not None:
            base = int(row[base_key])
            changed += pred != base
            fix += base != gt and pred == gt
            broken += base == gt and pred != gt
        truth.append([int(gt == label) for label in LABELS])
        dist = peg.normalise(row[score_key])
        scores.append([dist.get(label, 0.0) for label in LABELS])
    y, s = np.asarray(truth), np.asarray(scores)
    ap = {name: 100.0 * float(average_precision_score(y[:, i], s[:, i]))
          for i, name in enumerate(CLASSES)}
    return {
        "n_edges": len(rows), "accuracy": 100.0 * correct / len(rows),
        "mAP": float(np.mean(list(ap.values()))), "AP": ap,
        "changed": changed, "fix": fix, "break": broken,
        "net": fix - broken,
        "precision": fix / (fix + broken) if fix + broken else 0.0,
    }


def _top1_rows(rows, top1_by_key):
    out = {}
    for key, row in rows.items():
        label = top1_by_key[key]
        out[key] = {**row, "top1_pred": label, "top1_scores": {label: 1.0}}
    return out


def _bootstrap_delta(base_rows, corrected_rows, corrected_score_key, repeats=2000):
    by_photo = defaultdict(list)
    for key in base_rows:
        by_photo[key[0]].append(key)
    photos = sorted(by_photo)
    rng = random.Random(SEED + 101)
    deltas = []
    for _ in range(repeats):
        keys = []
        for _ in photos:
            keys.extend(by_photo[photos[rng.randrange(len(photos))]])
        truth, base_scores, corrected_scores = [], [], []
        for key in keys:
            gt = int(base_rows[key]["gt"][0])
            truth.append([int(gt == label) for label in LABELS])
            base = peg.normalise(base_rows[key]["hyper_scores"])
            corrected = peg.normalise(corrected_rows[key][corrected_score_key])
            base_scores.append([base.get(label, 0.0) for label in LABELS])
            corrected_scores.append([corrected.get(label, 0.0) for label in LABELS])
        y = np.asarray(truth)
        b, c = np.asarray(base_scores), np.asarray(corrected_scores)
        bm = np.mean([average_precision_score(y[:, i], b[:, i]) for i in range(len(LABELS))])
        cm = np.mean([average_precision_score(y[:, i], c[:, i]) for i in range(len(LABELS))])
        deltas.append(100.0 * float(cm - bm))
    ordered = sorted(deltas)
    p = min(1.0, 2.0 * min(sum(x <= 0 for x in deltas) / repeats,
                           sum(x >= 0 for x in deltas) / repeats))
    return {
        "delta_mAP_ci95": [ordered[int(.025 * repeats)],
                             ordered[min(repeats - 1, int(.975 * repeats))]],
        "two_sided_p": p, "repeats": repeats, "unit": "source photo",
    }


def _mcnemar(base_rows, corrected_rows, corrected_pred_key):
    base_only = corrected_only = 0
    for key, row in base_rows.items():
        gt = int(row["gt"][0])
        b = int(row["hyper_pred"]) == gt
        c = int(corrected_rows[key][corrected_pred_key]) == gt
        base_only += int(b and not c)
        corrected_only += int(c and not b)
    discordant = base_only + corrected_only
    p = float(binomtest(min(base_only, corrected_only), discordant, 0.5).pvalue) if discordant else 1.0
    return {"goh_only_correct": base_only, "gohc_only_correct": corrected_only,
            "discordant": discordant, "exact_two_sided_p": p}


def main():
    data, gt_by_key, top1_by_key = _load()
    train_ids, val_ids, test_ids = _split(data["by_album"].keys())
    model, selected, grid = _fit_goh(data, train_ids, val_ids)
    dev_ids = train_ids | val_ids
    dev_rho = core._node_reliability_map(model, data, "hypergraph", dev_ids)
    test_rho = core._node_reliability_map(model, data, "hypergraph", test_ids)
    dev = _pair_rows(data, dev_rho, dev_ids, gt_by_key)
    test = _pair_rows(data, test_rho, test_ids, gt_by_key)
    test = _top1_rows(test, top1_by_key)

    train_paths = chc.enumerate_cycle_paths(dev, max_hops=3)
    test_paths = chc.enumerate_cycle_paths(test, max_hops=3)
    rules, prior = chc.mine_composition_rules(dev, train_paths, smoothing=2.0)
    profiles = chc.build_cycle_profile(
        test, test_paths, rules, prior, min_support=3, min_album_support=2,
        min_confidence=0.60, top_labels=2, max_branches=4,
    )
    path = chc.rerank(
        test, profiles, alpha=0.25, replacement_alpha=0.75,
        confirmation_alpha=0.10, min_independent=2,
        structural_margin=0.02, family_weights=None,
    )
    related = peg.related_pair_rerank(test, gamma=0.20, margin_limit=0.20, retrieval_limit=4)
    union = peg.no_conflict_union(test, path, related)

    top1 = _metrics(test, "top1_pred", "top1_scores")
    pooling = _metrics(test, "pooling_pred", "pooling_scores")
    goh = _metrics(test, "hyper_pred", "hyper_scores", base_key="pooling_pred")
    path_m = _metrics(path, "cycle_pred", "cycle_scores", base_key="hyper_pred")
    related_m = _metrics(related, "related_pred", "related_scores", base_key="hyper_pred")
    union_m = _metrics(union, "union_pred", "union_scores", base_key="hyper_pred")
    coverage = structural._coverage(test, test_paths, profiles)
    path_bootstrap = _bootstrap_delta(test, path, "cycle_scores")
    full_bootstrap = _bootstrap_delta(test, union, "union_scores")
    path_mcnemar = _mcnemar(test, path, "cycle_pred")
    full_mcnemar = _mcnemar(test, union, "union_pred")
    structure_stats = core._structure_stats(data)

    result = {
        "method": "PISC restricted-incidence GoH followed by frozen GoHC",
        "protocol": {
            "split_unit": "source photo",
            "split": {"train_photos": len(train_ids), "val_photos": len(val_ids), "test_photos": len(test_ids)},
            "pseudo_album": "one source photo is one pseudo-album; all pair queries in that photo share one local person graph",
            "identity_scope": "person indices are photo-local; no cross-photo identity edges",
            "subgraph_variant": "not used in the main result; requires a separate rerun",
            "goh_active_incidence": ["pair-local candidates", "within-photo shared-person context", "within-photo triads"],
            "goh_unavailable_incidence": ["cross-photo repeated pair", "cross-photo pair-relation"],
            "goh_selection": "train fit; validation model selection; development refit",
            "gohc_parameters": "transferred from PIPA without PISC test tuning",
            "candidate_closed": True, "target_excluded": True, "non_feedback": True,
            "shared_pixel_caveat": "same-photo support edges are dependent relational views",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
        "goh_model": {"selected": selected, "validation_grid": grid},
        "structure": {**structure_stats, "composition_rules": len(rules)},
        "test": {
            "mllm_top1": top1, "top3_pooling": pooling, "goh": goh,
            "path_gohc": path_m, "related_pair_gohc": related_m, "full_gohc_hard_union": union_m,
            "coverage": coverage,
        },
        "statistics": {
            "path_gohc_vs_goh": {"bootstrap": path_bootstrap, "mcnemar": path_mcnemar},
            "full_gohc_vs_goh": {"bootstrap": full_bootstrap, "mcnemar": full_mcnemar},
        },
        "interpretation": (
            "This tests method transfer under the evidence that PISC actually exposes. "
            "It is not an exact replication of the four-family album GoH because persistent "
            "cross-photo person identities are unavailable."
        ),
    }
    out = settings.ensure_outputs("phase10")
    (out / "pisc_goh_gohc_generalization.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# PISC GoH--GoHC generalization audit", "",
        "PISC person indices are photo-local. Cross-photo repeated-pair incidence is therefore disabled rather than fabricated.", "",
        "| stage | accuracy | mAP | fix / break / net |",
        "|---|---:|---:|---:|",
        f"| MLLM top-1 | {top1['accuracy']:.2f}% | {top1['mAP']:.2f}% | -- |",
        f"| top-3 pooling | {pooling['accuracy']:.2f}% | {pooling['mAP']:.2f}% | -- |",
        f"| restricted-incidence GoH | {goh['accuracy']:.2f}% | {goh['mAP']:.2f}% | {goh['fix']} / {goh['break']} / {goh['net']:+d} vs pooling |",
        f"| + path GoHC | {path_m['accuracy']:.2f}% | {path_m['mAP']:.2f}% | {path_m['fix']} / {path_m['break']} / {path_m['net']:+d} vs GoH |",
        f"| + full GoHC hard union | {union_m['accuracy']:.2f}% | {union_m['mAP']:.2f}% | {union_m['fix']} / {union_m['break']} / {union_m['net']:+d} vs GoH |",
        "",
        f"Wrong-edge path coverage: {coverage['wrong_path_coverage']:.2%}; selected-context coverage: {coverage['wrong_selected_context_coverage']:.2%}.",
        f"Photo-bootstrap full-GoHC mAP delta 95% CI: {full_bootstrap['delta_mAP_ci95']}; p={full_bootstrap['two_sided_p']:.4f}.",
        f"Exact McNemar full-GoHC vs GoH: p={full_mcnemar['exact_two_sided_p']:.6f} ({full_mcnemar['gohc_only_correct']} vs {full_mcnemar['goh_only_correct']} discordant wins).",
        "",
        "The PISC result demonstrates a restricted GoH instantiation and GoHC structural transfer, not full four-family album-level GoH transfer.",
    ]
    (out / "pisc_goh_gohc_generalization.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
