"""PISC evidence-head and GoHC residual fusion with photo-held-out selection.

This experiment explicitly audits raw reasoning text against a version with
relation names masked.  The held-out test split is evaluated after selecting
the evidence-head regularisation and GoHC residual weight on validation.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]

from config import settings
from config.label_maps import LABEL_TO_STR_PISC, STR_TO_LABEL_PISC
from experiments import experiment_pisc_extreme_goh as extreme
from models import cycle_hyperedge_constraint as chc
from models import gohc
from models.gohc_evidence_fusion import bounded_residual, mask_relation_terms
from models import pisc_extreme_goh as peg


LABELS = sorted(LABEL_TO_STR_PISC)
CLASSES = tuple(LABEL_TO_STR_PISC[i] for i in LABELS)
LABEL_POS = {label: index for index, label in enumerate(LABELS)}
CONF = {"High": 1.0, "Moderately High": .75, "Medium": .5,
        "Moderate": .5, "Moderately Low": .25, "Low": .1,
        "Very Low": .05, "": .1}
SEED = 42


def _load():
    edges, photos = [], set()
    with Path(settings.PISC_JSONL).open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            gt = item.get("ground_truth")
            candidates = [x for x in (item.get("pseudo_labels") or [])[:3]
                          if x.get("relation") in STR_TO_LABEL_PISC]
            if gt not in STR_TO_LABEL_PISC or not candidates:
                continue
            photo = str(item["photo_id"])
            pair = tuple(sorted((str(item["person1_id"]), str(item["person2_id"]))))
            edges.append({"photo": photo, "pair": pair,
                          "gt": LABEL_POS[STR_TO_LABEL_PISC[gt]], "candidates": candidates,
                          "bbox1": item.get("face1_bbox"), "bbox2": item.get("face2_bbox"),
                          "raw_text": item.get("raw_mllm_output") or ""})
            photos.add(photo)
    return edges, photos


def _split(photo_ids):
    ids = sorted(photo_ids)
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    return set(ids[:int(.60*n)]), set(ids[int(.60*n):int(.75*n)]), set(ids[int(.75*n):])


def _context(edges):
    by_photo = defaultdict(list)
    for edge in edges:
        by_photo[edge["photo"]].append(
            LABEL_POS[STR_TO_LABEL_PISC[edge["candidates"][0]["relation"]]])
    result = {}
    for photo, labels in by_photo.items():
        count = Counter(labels)
        result[photo] = [len(labels) / 10.0] + [count[i] / len(labels)
                                                   for i in range(len(LABELS))]
    return result


def _bbox(a, b):
    if not a or not b:
        return [0., 0., 0.]
    c1, c2 = (a[0]+a[2]/2, a[1]+a[3]/2), (b[0]+b[2]/2, b[1]+b[3]/2)
    s1, s2 = max((a[2]*a[3])**.5, 1e-6), max((b[2]*b[3])**.5, 1e-6)
    scale = max((s1+s2)/2, 1e-6)
    return [((c1[0]-c2[0])**2+(c1[1]-c2[1])**2)**.5/scale,
            min(s1, s2)/max(s1, s2), abs(c1[1]-c2[1])/scale]


def _document(edge, masked):
    # Reasons are retained separately by rank so their evidential role remains auditable.
    parts = [f"rank{rank+1} {x.get('confidence','')} {x.get('reason','')}"
             for rank, x in enumerate(edge["candidates"])]
    parts.append(edge["raw_text"])
    text = " ".join(parts)
    return mask_relation_terms(text) if masked else text


def _numeric(edges, ctx):
    matrix = []
    for edge in edges:
        row = []
        for label in LABELS:
            rank, confidence = 0., 0.
            for index, item in enumerate(edge["candidates"]):
                if STR_TO_LABEL_PISC[item["relation"]] == label:
                    rank = 1.0 / (index + 1)
                    confidence = CONF.get(item.get("confidence", ""), .1)
            row += [rank, confidence]
        row += _bbox(edge["bbox1"], edge["bbox2"])
        row += ctx[edge["photo"]]
        matrix.append(row)
    # Prediction-only GoH incidence summaries.  The context channel pools
    # candidate evidence from pairs sharing one endpoint; the triad channel
    # pools the two support pairs of a closed three-person configuration.
    # No ground-truth field is read here, so held-out structure is usable
    # without label leakage.
    by_photo = defaultdict(list)
    for edge in edges:
        by_photo[edge["photo"]].append(edge)
    incidence = []
    for edge in edges:
        photo, target = edge["photo"], set(edge["pair"])
        context_mass, context_count = Counter(), Counter()
        for other in by_photo[photo]:
            if other is edge or len(target & set(other["pair"])) != 1:
                continue
            for item in other["candidates"]:
                label = LABEL_POS[STR_TO_LABEL_PISC[item["relation"]]]
                context_mass[label] += CONF.get(item.get("confidence", ""), .1)
                context_count[label] += 1

        triad_mass, triad_count = Counter(), Counter()
        neighbours = [other for other in by_photo[photo]
                      if other is not edge and len(target & set(other["pair"])) == 1]
        for index, first in enumerate(neighbours):
            for second in neighbours[index + 1:]:
                if len(set(first["pair"]) | set(second["pair"])) != 3:
                    continue
                if set(first["pair"]) == set(second["pair"]):
                    continue
                for other in (first, second):
                    for item in other["candidates"]:
                        label = LABEL_POS[STR_TO_LABEL_PISC[item["relation"]]]
                        triad_mass[label] += CONF.get(item.get("confidence", ""), .1)
                        triad_count[label] += 1
        incidence.append([
            value
            for label in LABELS
            for value in (context_mass[label], context_count[label],
                          triad_mass[label], triad_count[label])
        ])
    return np.hstack([np.asarray(matrix, dtype=np.float64),
                      np.asarray(incidence, dtype=np.float64)])


def _fit(train, evaluation, context, *, masked, c_value):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=.98,
                                 max_features=12000, sublinear_tf=True,
                                 strip_accents="unicode")
    train_text = vectorizer.fit_transform([_document(x, masked) for x in train])
    eval_text = vectorizer.transform([_document(x, masked) for x in evaluation])
    scaler = StandardScaler()
    train_num = scaler.fit_transform(_numeric(train, context))
    eval_num = scaler.transform(_numeric(evaluation, context))
    x_train = hstack([train_text, csr_matrix(train_num)], format="csr")
    x_eval = hstack([eval_text, csr_matrix(eval_num)], format="csr")
    y = np.asarray([x["gt"] for x in train])
    model = LogisticRegression(C=float(c_value), class_weight="balanced", max_iter=1500,
                               solver="liblinear", random_state=SEED)
    model.fit(x_train, y)
    scores = np.zeros((len(evaluation), len(LABELS)), dtype=float)
    scores[:, model.classes_.astype(int)] = model.predict_proba(x_eval)
    return scores


def _metrics(edges, scores):
    y = np.asarray([edge["gt"] for edge in edges])
    ap = {name: 100*float(average_precision_score((y == i).astype(int), scores[:, i]))
          for i, name in enumerate(CLASSES)}
    return {"accuracy": 100*float(np.mean(scores.argmax(1) == y)),
            "mAP": float(np.mean(list(ap.values()))), "AP": ap}


def _profiles(fit_edges, eval_edges):
    rows, _ = extreme._load_rows()
    fit_ids, eval_ids = {x["photo"] for x in fit_edges}, {x["photo"] for x in eval_edges}
    fit, evaluation = extreme._subset(rows, fit_ids), extreme._subset(rows, eval_ids)
    fit_paths = chc.enumerate_cycle_paths(fit, max_hops=3)
    eval_paths = chc.enumerate_cycle_paths(evaluation, max_hops=3)
    rules, prior = chc.mine_composition_rules(fit, fit_paths, smoothing=2.0)
    profiles = gohc.generate(evaluation, eval_paths, rules, prior, min_support=3,
                             min_album_support=2, min_confidence=.60,
                             top_labels=2, max_branches=4)
    return evaluation, profiles


def _structural_matrix(edges, rows, profiles):
    matrix = np.zeros((len(edges), len(LABELS)), dtype=float)
    candidates = []
    for index, edge in enumerate(edges):
        key = (edge["photo"], edge["pair"])
        row, profile = rows[key], profiles.get(key) or {}
        labels = sorted({int(x) for x in row["candidate_labels"]})
        raw = {int(k): float(v) for k, v in (profile.get("scores") or {}).items()
               if int(k) in labels}
        dist = peg.normalise(raw)
        for label, value in dist.items():
            matrix[index, LABEL_POS[label]] = value
        candidates.append([LABEL_POS[label] for label in labels])
    return matrix, candidates


def _fuse(evidence, structural, candidates, weight):
    return np.asarray([bounded_residual(p, q, c, weight)
                       for p, q, c in zip(evidence, structural, candidates)])


def _bootstrap(edges, base, fused, repeats=2000):
    by_photo = defaultdict(list)
    for i, edge in enumerate(edges):
        by_photo[edge["photo"]].append(i)
    photos, rng, delta = sorted(by_photo), random.Random(SEED + 211), []
    for _ in range(repeats):
        indices = []
        for _ in photos:
            indices += by_photo[photos[rng.randrange(len(photos))]]
        sample_edges = [edges[i] for i in indices]
        delta.append(_metrics(sample_edges, fused[indices])["mAP"]
                     - _metrics(sample_edges, base[indices])["mAP"])
    ordered = sorted(delta)
    return {"ci95": [ordered[int(.025*repeats)], ordered[int(.975*repeats)]],
            "two_sided_p": min(1., 2*min(sum(x <= 0 for x in delta)/repeats,
                                          sum(x >= 0 for x in delta)/repeats)),
            "unit": "source photo", "repeats": repeats}


def main():
    edges, photos = _load()
    train_ids, val_ids, test_ids = _split(photos)
    train = [x for x in edges if x["photo"] in train_ids]
    val = [x for x in edges if x["photo"] in val_ids]
    test = [x for x in edges if x["photo"] in test_ids]
    context = _context(edges)
    val_rows, val_profiles = _profiles(train, val)
    val_struct, val_candidates = _structural_matrix(val, val_rows, val_profiles)

    catalog = []
    for masked in (True, False):
        for c_value in (.1, .3, 1.0, 3.0):
            evidence = _fit(train, val, context, masked=masked, c_value=c_value)
            for weight in (0., .05, .10, .20, .30):
                fused = _fuse(evidence, val_struct, val_candidates, weight)
                metric = _metrics(val, fused)
                catalog.append({"masked": masked, "C": c_value, "weight": weight,
                                **metric})
    # The deployable branch must be masked. Raw text is retained only as a leakage audit.
    selected = max((x for x in catalog if x["masked"]),
                   key=lambda x: (x["mAP"], x["accuracy"], -x["weight"]))
    raw_best = max((x for x in catalog if not x["masked"]),
                   key=lambda x: (x["mAP"], x["accuracy"]))

    dev = train + val
    evidence = _fit(dev, test, context, masked=True, c_value=selected["C"])
    test_rows, test_profiles = _profiles(dev, test)
    structural, candidates = _structural_matrix(test, test_rows, test_profiles)
    fused = _fuse(evidence, structural, candidates, selected["weight"])
    evidence_metric, fused_metric = _metrics(test, evidence), _metrics(test, fused)
    result = {
        "method": "masked MLLM evidence head with GoH incidence + candidate-closed GoHC residual",
        "protocol": {"split_unit": "photo", "pseudo_album": "one source photo is one local album graph",
                     "selection": "validation only; test frozen",
                     "relation_terms_masked": True, "candidate_closed_gohc_delta": True,
                     "test_edges": len(test)},
        "selected": {k: selected[k] for k in ("masked", "C", "weight")},
        "validation": {"selected": selected, "raw_text_audit_best": raw_best,
                       "n_configs": len(catalog)},
        "test": {"evidence_head": evidence_metric, "evidence_plus_gohc": fused_metric,
                 "gohc_delta_mAP_pt": fused_metric["mAP"] - evidence_metric["mAP"],
                 "gohc_delta_accuracy_pt": fused_metric["accuracy"] - evidence_metric["accuracy"]},
        "bootstrap": _bootstrap(test, evidence, fused),
    }
    out = settings.ensure_outputs("phase10")
    (out / "pisc_evidence_gohc_fusion.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# PISC GoH--GoHC fusion", "",
             "The deployable evidence branch masks explicit relation names and appends prediction-only shared-person and triad GoH incidence features.", "",
             "| method | accuracy | mAP |", "|---|---:|---:|",
             f"| GoH incidence evidence scorer | {evidence_metric['accuracy']:.2f}% | {evidence_metric['mAP']:.2f}% |",
             f"| + candidate-closed GoHC residual | {fused_metric['accuracy']:.2f}% | {fused_metric['mAP']:.2f}% |",
             "", "## Six-class AP", "", "| class | evidence | +GoHC | delta |",
             "|---|---:|---:|---:|"]
    for name in CLASSES:
        a, b = evidence_metric["AP"][name], fused_metric["AP"][name]
        lines.append(f"| {name} | {a:.2f}% | {b:.2f}% | {b-a:+.2f}pt |")
    lines += ["", f"Validation-selected configuration: `{result['selected']}`.",
              f"Photo bootstrap GoHC mAP delta 95% CI: `{result['bootstrap']['ci95']}`; "
              f"p={result['bootstrap']['two_sided_p']:.4f}."]
    (out / "pisc_evidence_gohc_fusion.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
