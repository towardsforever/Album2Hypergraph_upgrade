"""PISC reranker variants built as model changes, not feature tweaks.

This keeps the existing feature pipeline from ``relation_features.py`` and
compares three heads on the same train/val/test split:

1) cost-sensitive multinomial logistic regression;
2) calibrated linear SVM;
3) a simple calibrated stacking blend of the two.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from relation_features import *  # noqa: F401,F403

OUT = ROOT / "outputs" / "phase7"
OUT.mkdir(parents=True, exist_ok=True)


def _class_weights(y):
    cnt = Counter(y)
    return {c: len(y) / (len(CLASSES) * cnt[c]) for c in cnt}


def _fit_lr(Xtr, ytr, Xva, yva):
    from sklearn.linear_model import LogisticRegression

    best = None
    rows = []
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        for cw in (None, "balanced"):
            sw = None if cw is None else np.array([_class_weights(ytr)[t] for t in ytr])
            clf = LogisticRegression(
                C=C,
                solver="lbfgs",
                max_iter=4000,
                class_weight=cw,
                random_state=SEED,
            )
            clf.fit(Xtr, ytr, sample_weight=sw)
            vm, vma, _ = evaluate(yva, clf.predict(Xva))
            rows.append({"model": "lr", "C": C, "cw": cw, "val_micro": vm, "val_macro": vma})
            key = vm + vma
            if best is None or key > best[0]:
                best = (key, C, cw)
    return best, rows


def _fit_calibrated_svm(Xtr, ytr, Xva, yva):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVC

    best = None
    rows = []
    for C in (0.1, 0.3, 1.0, 3.0):
        for cw in (None, "balanced"):
            base = LinearSVC(C=C, class_weight=cw, dual=False, max_iter=8000, random_state=SEED)
            clf = CalibratedClassifierCV(base, cv=3, method="sigmoid")
            clf.fit(Xtr, ytr)
            vm, vma, _ = evaluate(yva, clf.predict(Xva))
            rows.append({"model": "cal_svm", "C": C, "cw": cw, "val_micro": vm, "val_macro": vma})
            key = vm + vma
            if best is None or key > best[0]:
                best = (key, C, cw)
    return best, rows


def _fit_stack(Xtr, ytr, Xva, yva, best_lr, best_svm):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    _, C_lr, cw_lr = best_lr
    _, C_svm, cw_svm = best_svm

    sw = None if cw_lr is None else np.array([_class_weights(ytr)[t] for t in ytr])
    lr = LogisticRegression(
        C=C_lr,
        solver="lbfgs",
        max_iter=4000,
        class_weight=cw_lr,
        random_state=SEED,
    )
    lr.fit(Xtr, ytr, sample_weight=sw)

    svm = CalibratedClassifierCV(
        LinearSVC(C=C_svm, class_weight=cw_svm, dual=False, max_iter=8000, random_state=SEED),
        cv=3,
        method="sigmoid",
    )
    svm.fit(Xtr, ytr)

    p_lr = full_proba(lr, Xva)
    p_svm = full_proba(svm, Xva)

    best = None
    rows = []
    for a in (0.25, 0.5, 0.75):
        p = a * p_lr + (1.0 - a) * p_svm
        pred = np.array(CLASSES)[np.argmax(p, axis=1)]
        vm, vma, _ = evaluate(yva, [CID[x] for x in pred])
        rows.append({"model": "stack", "alpha_lr": a, "val_micro": vm, "val_macro": vma})
        key = vm + vma
        if best is None or key > best[0]:
            best = (key, a)
    return best, rows


def main():
    edges = load()
    train_p, val_p, test_p = split_photos({e["photo"] for e in edges})
    train = [e for e in edges if e["photo"] in train_p]
    val = [e for e in edges if e["photo"] in val_p]
    test = [e for e in edges if e["photo"] in test_p]
    ctx = photo_context(edges)
    vocab = select_keywords(train)

    Xtr, ytr, _ = build_features(train, vocab, ctx)
    Xva, yva, _ = build_features(val, vocab, ctx)
    Xte, yte, _ = build_features(test, vocab, ctx)

    base_pred = [CID[e["cands"][0][0]] for e in test if e["gt"] in CID and e["cands"]]
    bmicro, bmacro, _ = evaluate(yte, base_pred)

    lr_best, lr_rows = _fit_lr(Xtr, ytr, Xva, yva)
    svm_best, svm_rows = _fit_calibrated_svm(Xtr, ytr, Xva, yva)
    stack_best, stack_rows = _fit_stack(Xtr, ytr, Xva, yva, lr_best, svm_best)

    # Refit the chosen family on train only, matching the current protocol.
    _, lr_C, lr_cw = lr_best
    from sklearn.linear_model import LogisticRegression
    sw = None if lr_cw is None else np.array([_class_weights(ytr)[t] for t in ytr])
    lr = LogisticRegression(
        C=lr_C, solver="lbfgs", multi_class="multinomial", max_iter=4000,
        class_weight=lr_cw, random_state=SEED,
    )
    lr.fit(Xtr, ytr, sample_weight=sw)
    lr_pred = lr.predict(Xte)
    lr_micro, lr_macro, _ = evaluate(yte, lr_pred)

    _, svm_C, svm_cw = svm_best
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVC
    svm = CalibratedClassifierCV(
        LinearSVC(C=svm_C, class_weight=svm_cw, dual=False, max_iter=8000, random_state=SEED),
        cv=3,
        method="sigmoid",
    )
    svm.fit(Xtr, ytr)
    svm_pred = svm.predict(Xte)
    svm_micro, svm_macro, _ = evaluate(yte, svm_pred)

    _, alpha = stack_best
    p_lr = full_proba(lr, Xte)
    p_svm = full_proba(svm, Xte)
    p = alpha * p_lr + (1.0 - alpha) * p_svm
    stack_pred = np.argmax(p, axis=1)
    stack_micro, stack_macro, _ = evaluate(yte, stack_pred)

    out = {
        "baseline": {"micro": bmicro, "macro": bmacro},
        "lr": {"micro": lr_micro, "macro": lr_macro, "best": {"C": lr_C, "cw": lr_cw}},
        "cal_svm": {"micro": svm_micro, "macro": svm_macro, "best": {"C": svm_C, "cw": svm_cw}},
        "stack": {"micro": stack_micro, "macro": stack_macro, "alpha_lr": alpha},
        "selection": {"lr": lr_rows, "cal_svm": svm_rows, "stack": stack_rows},
    }
    with open(OUT / "rerank_linear_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    def delta(x):
        return {"micro": x["micro"] - bmicro, "macro": x["macro"] - bmacro}

    print(json.dumps({
        "baseline": out["baseline"],
        "best": {
            "lr": {"micro": lr_micro, "macro": lr_macro, "delta": delta(out["lr"])},
            "cal_svm": {"micro": svm_micro, "macro": svm_macro, "delta": delta(out["cal_svm"])},
            "stack": {"micro": stack_micro, "macro": stack_macro, "delta": delta(out["stack"])},
        },
        "best_overall": max(
            [("lr", lr_micro + lr_macro), ("cal_svm", svm_micro + svm_macro), ("stack", stack_micro + stack_macro)],
            key=lambda x: x[1]
        )[0]
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
