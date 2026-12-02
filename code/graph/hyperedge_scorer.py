"""Phase 3：可学习超边评分器（替代固定 τ=0.16）。

- photo_pair_features()：φ(Gi,Gj) 7 维相似度特征
- 自监督标签：共享 ≥2 人且共享 pair GT 一致率 >0.7 → 正；
              无共享人 或 共享 pair GT 一致率 <0.3 → 负；中间态弃用
- sklearn MLP，按 config/splits.json 相册切分训练/验证，报告 AUC
"""
import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from graph.evidence_filter import conf_weight

FEATURE_NAMES = ["s_node", "s_edge", "n_shared_persons", "n_shared_pairs",
                 "n_conflict_pairs", "mean_conf", "size_imbalance"]


def photo_pair_features(Gi, Gj):
    persons_i, persons_j = Gi["persons"], Gj["persons"]
    pairs_i, pairs_j = set(Gi["pairs"]), set(Gj["pairs"])
    shared_persons = persons_i & persons_j
    shared_pairs = pairs_i & pairs_j
    conflict = [pk for pk in shared_pairs if Gi["pairs"][pk]["rel"] != Gj["pairs"][pk]["rel"]]
    denom_v = len(persons_i) + len(persons_j)
    denom_e = len(pairs_i) + len(pairs_j)
    confs = [conf_weight(r["conf"]) for r in list(Gi["pairs"].values()) + list(Gj["pairs"].values())]
    feats = {
        "s_node": len(shared_persons) / denom_v if denom_v else 0.0,
        "s_edge": len(conflict) / denom_e if denom_e else 0.0,
        "n_shared_persons": len(shared_persons),
        "n_shared_pairs": len(shared_pairs),
        "n_conflict_pairs": len(conflict),
        "mean_conf": sum(confs) / len(confs) if confs else 0.0,
        "size_imbalance": abs(len(pairs_i) - len(pairs_j)) / (denom_e or 1),
    }
    return feats, shared_persons, shared_pairs, conflict


def gt_consistency(Gi, Gj, shared_pairs):
    vals = [(Gi["pairs"][pk]["gt"], Gj["pairs"][pk]["gt"]) for pk in shared_pairs
            if isinstance(Gi["pairs"][pk]["gt"], int) and isinstance(Gj["pairs"][pk]["gt"], int)]
    if not vals:
        return None
    return sum(1 for a, b in vals if a == b) / len(vals)


def self_supervised_label(Gi, Gj, shared_persons, shared_pairs):
    cons = gt_consistency(Gi, Gj, shared_pairs)
    if len(shared_persons) >= 2 and cons is not None and cons > 0.7:
        return 1
    if len(shared_persons) == 0 or (cons is not None and cons < 0.3):
        return 0
    return None


def collect(albums, album_ids):
    X, y = [], []
    stats = {"pos": 0, "neg": 0, "skip": 0}
    for aid in album_ids:
        photos = albums.get(aid)
        if not photos:
            continue
        for pi, pj in combinations(sorted(photos.keys()), 2):
            feats, sp, sk, _ = photo_pair_features(photos[pi], photos[pj])
            label = self_supervised_label(photos[pi], photos[pj], sp, sk)
            if label is None:
                stats["skip"] += 1
                continue
            X.append([feats[k] for k in FEATURE_NAMES])
            y.append(label)
            stats["pos" if label == 1 else "neg"] += 1
    return X, y, stats


def train_and_eval(albums, splits, out_dir):
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import roc_auc_score

    Xtr, ytr, st_tr = collect(albums, splits["train"])
    Xva, yva, st_va = collect(albums, splits["val"])
    model = MLPClassifier(hidden_layer_sizes=(64,), activation="relu",
                          max_iter=300, random_state=settings.SEED)
    model.fit(Xtr, ytr)
    auc = roc_auc_score(yva, model.predict_proba(Xva)[:, 1]) if len(set(yva)) > 1 else 0.0
    acc_va = model.score(Xva, yva)
    with open(out_dir / "scorer_model.pkl", "wb") as f:
        pickle.dump(model, f)
    report = {"auc_val": auc, "acc_val": acc_va,
              "train_stats": st_tr, "val_stats": st_va, "features": FEATURE_NAMES}
    with open(out_dir / "scorer_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"评分器: train pos/neg={st_tr['pos']}/{st_tr['neg']}  "
          f"val pos/neg={st_va['pos']}/{st_va['neg']}  AUC={auc:.3f}  val acc={acc_va:.3f}")
    return model, report


def score_fn(model):
    def fn(feats):
        return float(model.predict_proba([[feats[k] for k in FEATURE_NAMES]])[0, 1])
    return fn
