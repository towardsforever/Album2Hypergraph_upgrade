"""Phase 7-B: PISC calibrated reranker.

The reusable feature-engineering helpers live in `relation_features.py`.
This file keeps the experiment orchestration, tuning, and result export.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from relation_features import *  # re-export helper API for downstream scripts

OUT = ROOT / "outputs" / "phase7"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier

    edges = load()
    train_p, val_p, test_p = split_photos({e["photo"] for e in edges})
    train = [e for e in edges if e["photo"] in train_p]
    val = [e for e in edges if e["photo"] in val_p]
    test = [e for e in edges if e["photo"] in test_p]
    ctx = photo_context(edges)  # predictions only, no GT -> no leakage
    vocab = select_keywords(train)
    print(f"keywords ({len(vocab)}): {vocab}")

    Xtr, ytr, _ = build_features(train, vocab, ctx)
    Xva, yva, _ = build_features(val, vocab, ctx)
    Xte, yte, _ = build_features(test, vocab, ctx)
    print(f"features dim {Xtr.shape[1]}; train {len(ytr)} val {len(yva)} test {len(yte)}")

    # baseline on test
    base_pred = [CID[e["cands"][0][0]] for e in test
                 if e["gt"] in CID and e["cands"]]
    bmicro, bmacro, bper = evaluate(yte, base_pred)
    print(f"\nbaseline test: micro {bmicro:.4f} macro {bmacro:.4f}")

    # model selection on val
    grid = []
    for lr in (0.05, 0.1):
        for depth in (3, 5, None):
            for cw in (None, "balanced"):
                grid.append((lr, depth, cw))
    best = None
    rows = []
    for lr, depth, cw in grid:
        sw = None
        if cw == "balanced":
            cnt = Counter(ytr)
            w = {c: len(ytr) / (6 * cnt[c]) for c in cnt}
            sw = np.array([w[t] for t in ytr])
        clf = HistGradientBoostingClassifier(
            learning_rate=lr, max_depth=depth, max_iter=300,
            early_stopping=True, validation_fraction=0.15, random_state=SEED)
        clf.fit(Xtr, ytr, sample_weight=sw)
        vm, vma, _ = evaluate(yva, clf.predict(Xva))
        rows.append({"lr": lr, "depth": depth, "cw": cw,
                     "val_micro": vm, "val_macro": vma})
        print(f"   val lr={lr} depth={depth} cw={cw}: micro {vm:.4f} macro {vma:.4f}")
        key = vm + vma
        if best is None or key > best[0]:
            best = (key, lr, depth, cw)
    _, blr, bdepth, bcw = best
    print(f"selected: lr={blr} depth={bdepth} cw={bcw}")

    # final model on train (same protocol), evaluate once on test
    sw = None
    if bcw == "balanced":
        cnt = Counter(ytr)
        w = {c: len(ytr) / (6 * cnt[c]) for c in cnt}
        sw = np.array([w[t] for t in ytr])
    clf = HistGradientBoostingClassifier(
        learning_rate=blr, max_depth=bdepth, max_iter=300,
        early_stopping=True, validation_fraction=0.15, random_state=SEED)
    clf.fit(Xtr, ytr, sample_weight=sw)
    pred = clf.predict(Xte)
    tmicro, tmacro, tper = evaluate(yte, pred)
    print(f"\n== reranker test == micro {tmicro:.4f} macro {tmacro:.4f} "
          f"(baseline {bmicro:.4f}/{bmacro:.4f})")
    for c in CLASSES:
        print(f"   {c:16s} n={tper[c]['n']:4d} acc {bper[c]['acc']:.4f} -> "
              f"{tper[c]['acc']:.4f}")

    nr = CID["no-relationship"]
    tp = int(np.sum((np.array(pred) == nr) & (np.array(yte) == nr)))
    prec = tp / max(int(np.sum(np.array(pred) == nr)), 1)
    rec = tp / max(int(np.sum(np.array(yte) == nr)), 1)
    print(f"   NR precision {prec:.4f} recall {rec:.4f}")

    # feature-group ablation (test, same selected hyperparams)
    n_cand, n_geo, n_ctx = 12, 3, 7
    groups = {"full": list(range(Xtr.shape[1])),
              "w/o text": list(range(n_cand + n_geo + n_ctx)),
              "w/o geometry": [i for i in range(Xtr.shape[1])
                               if not (n_cand <= i < n_cand + n_geo)],
              "w/o photo-ctx": [i for i in range(Xtr.shape[1])
                                if not (n_cand + n_geo <= i < n_cand + n_geo + n_ctx)],
              "candidates only": list(range(n_cand))}
    abl = {}
    for name, cols in groups.items():
        c2 = HistGradientBoostingClassifier(
            learning_rate=blr, max_depth=bdepth, max_iter=300,
            early_stopping=True, validation_fraction=0.15, random_state=SEED)
        c2.fit(Xtr[:, cols], ytr, sample_weight=sw)
        m, ma, per2 = evaluate(yte, c2.predict(Xte[:, cols]))
        nr_acc = per2["no-relationship"]["acc"]
        abl[name] = {"micro": m, "macro": ma, "nr_acc": nr_acc}
        print(f"   abl {name:16s}: micro {m:.4f} macro {ma:.4f} NR {nr_acc:.4f}")

    out = {"baseline": {"micro": bmicro, "macro": bmacro,
                        "per_class": {c: bper[c] for c in CLASSES}},
           "selection_grid": rows,
           "selected": {"lr": blr, "depth": bdepth, "cw": bcw},
           "reranker": {"micro": tmicro, "macro": tmacro,
                        "per_class": {c: tper[c] for c in CLASSES},
                        "nr_precision": prec, "nr_recall": rec},
           "feature_ablation": abl,
           "keywords": vocab}
    with open(OUT / "rerank_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=str)
    print(f"\nsaved -> {OUT / 'rerank_results.json'}")


if __name__ == "__main__":
    main()
