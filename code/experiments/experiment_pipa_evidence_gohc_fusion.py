"""PIPA evidence-head plus candidate-closed GoHC residual."""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA, STR_TO_LABEL_PIPA
from models.gohc_evidence_fusion import bounded_residual, mask_relation_terms
import experiment_related_pair_consensus as related
import experiment_cycle_hyperedge_constraint as cycle_exp
from models import cycle_hyperedge_constraint as chc


LABELS = sorted(LABEL_TO_STR_PIPA)
POS = {label: i for i, label in enumerate(LABELS)}
CONF = {"High": 1.0, "Moderately High": .75, "Medium": .5,
        "Moderate": .5, "Moderately Low": .25, "Low": .1, "Very Low": .05, "": .1}
SEED = 42


def _load_edges():
    edges, albums = [], set()
    with Path(settings.PIPA_JSONL).open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            gt = item.get("ground_truth")
            cands = [x for x in (item.get("pseudo_labels") or [])[:3]
                     if x.get("relation") in STR_TO_LABEL_PIPA]
            if not cands or not isinstance(gt, int):
                continue
            album = str(item["album_id"])
            pair = tuple(sorted((str(item["person1_id"]), str(item["person2_id"]))))
            edges.append({"album": album, "pair": pair, "gt": int(gt),
                          "cands": cands, "bbox1": item.get("face1_bbox"),
                          "bbox2": item.get("face2_bbox")})
            albums.add(album)
    return edges, albums


def _split(albums):
    ids = sorted(albums)
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    return set(ids[:int(.60*n)]), set(ids[int(.60*n):int(.75*n)]), set(ids[int(.75*n):])


def _text(edge):
    parts = []
    for rank, item in enumerate(edge["cands"]):
        parts.append(f"rank{rank+1} {item.get('confidence','')} "
                     f"{mask_relation_terms(item.get('reason',''))}")
    return " ".join(parts)


def _bbox(a, b):
    if not a or not b:
        return [0., 0., 0.]
    c1, c2 = (a[0]+a[2]/2, a[1]+a[3]/2), (b[0]+b[2]/2, b[1]+b[3]/2)
    s1, s2 = max((a[2]*a[3])**.5, 1e-6), max((b[2]*b[3])**.5, 1e-6)
    scale = max((s1+s2)/2, 1e-6)
    return [((c1[0]-c2[0])**2+(c1[1]-c2[1])**2)**.5/scale,
            min(s1, s2)/max(s1, s2), abs(c1[1]-c2[1])/scale]


def _numeric(edges):
    out = []
    for edge in edges:
        row = []
        for label in LABELS:
            rank = confidence = 0.
            for index, item in enumerate(edge["cands"]):
                if STR_TO_LABEL_PIPA[item["relation"]] == label:
                    rank, confidence = 1./(index+1), CONF.get(item.get("confidence", ""), .1)
            row += [rank, confidence]
        row += _bbox(edge["bbox1"], edge["bbox2"])
        out.append(row)
    return np.asarray(out, dtype=np.float64)


def _fit(train, evaluation):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=14000,
                                 sublinear_tf=True, strip_accents="unicode")
    xt = vectorizer.fit_transform([_text(x) for x in train])
    xe = vectorizer.transform([_text(x) for x in evaluation])
    scaler = StandardScaler()
    nt = scaler.fit_transform(_numeric(train))
    ne = scaler.transform(_numeric(evaluation))
    model = LogisticRegression(C=3.0, class_weight="balanced", max_iter=1200,
                               solver="liblinear", random_state=SEED)
    model.fit(hstack([xt, csr_matrix(nt)], format="csr"), [x["gt"] for x in train])
    proba = model.predict_proba(hstack([xe, csr_matrix(ne)], format="csr"))
    scores = np.zeros((len(evaluation), len(LABELS)), dtype=float)
    scores[:, model.classes_.astype(int)] = proba
    return scores


def _pair_evidence(edges, scores):
    grouped = defaultdict(list)
    for edge, score in zip(edges, scores):
        grouped[(edge["album"], edge["pair"])].append(score)
    return {key: np.mean(value, axis=0) for key, value in grouped.items()}


def _rows(split_rows, evidence):
    out = {}
    for key, row in split_rows.items():
        candidates = sorted({int(x) for x in row.get("candidate_labels") or []})
        scores = np.asarray(evidence.get(key, np.zeros(len(LABELS))), dtype=float)
        scores = scores * np.asarray([int(i in candidates) for i in LABELS])
        if scores.sum() <= 0:
            scores = np.asarray([float(row.get("hyper_scores", {}).get(i, 0.0)) for i in LABELS])
        scores /= max(scores.sum(), 1e-12)
        out[key] = {**row, "evidence_scores": scores, "candidate_positions":
                    [POS[i] for i in candidates]}
    return out


def _metrics(rows, score_key):
    correct = fix = broken = 0
    for row in rows.values():
        gt = list(row.get("gt") or [])
        pred = int(np.argmax(row[score_key]))
        base_value = row.get("hyper_pred")
        base = int(base_value) if base_value is not None else None
        for label in gt:
            correct += int(pred == label)
            if base is not None:
                fix += int(base != label and pred == label)
                broken += int(base == label and pred != label)
    total = sum(len(row.get("gt") or []) for row in rows.values())
    return {"accuracy": 100*correct/total, "correct": correct, "total": total,
            "fix": fix, "break": broken, "delta_pt": 100*(fix-broken)/total}


def _structural(split_rows, train_rows):
    train_paths = chc.enumerate_cycle_paths(train_rows, max_hops=3)
    eval_paths = chc.enumerate_cycle_paths(split_rows, max_hops=3)
    rules, prior = chc.mine_composition_rules(train_rows, train_paths, smoothing=2.0)
    profiles = chc.build_cycle_profile(split_rows, eval_paths, rules, prior,
                                       min_support=3, min_album_support=2,
                                       min_confidence=.60, top_labels=2, max_branches=4)
    structural = {}
    for key, row in split_rows.items():
        labels = {int(x) for x in row.get("candidate_labels") or []}
        raw = {int(k): float(v) for k, v in (profiles.get(key, {}).get("scores") or {}).items()
               if int(k) in labels}
        total = sum(raw.values())
        structural[key] = np.asarray([raw.get(i, 0.0)/total if total else 0.0 for i in LABELS])
    return structural


def _apply(rows, structural, weight):
    out = {}
    for key, row in rows.items():
        fused = bounded_residual(row["evidence_scores"], structural.get(key),
                                 row["candidate_positions"], weight)
        out[key] = {**row, "fused_scores": fused}
    return out


def main():
    edges, albums = _load_edges()
    train_ids, val_ids, test_ids = _split(albums)
    train = [x for x in edges if x["album"] in train_ids]
    val = [x for x in edges if x["album"] in val_ids]
    test = [x for x in edges if x["album"] in test_ids]
    traced = related._setup()
    val_rows = _rows(traced["val"], _pair_evidence(val, _fit(train, val)))
    test_rows = _rows(traced["test"], _pair_evidence(test, _fit(train+val, test)))
    val_struct = _structural(traced["val"], traced["train"])
    test_struct = _structural(traced["test"], {**traced["train"], **traced["val"]})
    catalog = []
    for weight in (0., .03, .05, .10, .15, .20, .30):
        candidate = _apply(val_rows, val_struct, weight)
        m = _metrics(candidate, "fused_scores")
        catalog.append({"weight": weight, **m})
    selected = max(catalog, key=lambda x: (x["accuracy"], -x["break"]))
    output = _apply(test_rows, test_struct, selected["weight"])
    evidence_metric, fused_metric = _metrics(test_rows, "evidence_scores"), _metrics(output, "fused_scores")
    result = {"method": "PIPA masked evidence head + candidate-closed GoHC residual",
              "protocol": {"album_split": "60/15/25 seed=42", "selection": "validation only",
                           "relation_terms_masked": True, "candidate_closed": True,
                           "test_caveat": "test split previously inspected by legacy experiments"},
              "selected": selected, "validation_catalog": catalog,
              "test": {"evidence_head": evidence_metric, "evidence_plus_gohc": fused_metric,
                       "gohc_delta_vs_evidence_pt": fused_metric["accuracy"] - evidence_metric["accuracy"]}}
    out = settings.ensure_outputs("phase10")
    (out / "pipa_evidence_gohc_fusion.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "pipa_evidence_gohc_fusion.md").write_text(
        "# PIPA evidence-GoHC fusion\n\n"
        f"Evidence head: {evidence_metric['accuracy']:.4f}%.\n\n"
        f"Evidence + GoHC: {fused_metric['accuracy']:.4f}% "
        f"({fused_metric['delta_pt']:+.4f}pt vs GoH baseline; "
        f"{fused_metric['gohc_delta_vs_evidence_pt'] if 'gohc_delta_vs_evidence_pt' in fused_metric else result['test']['gohc_delta_vs_evidence_pt']:+.4f}pt vs evidence).\n",
        encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
