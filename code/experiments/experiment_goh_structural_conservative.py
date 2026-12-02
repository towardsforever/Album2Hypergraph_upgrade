"""Conservative oracle-free GoH structural correction trial."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from l0_pipeline import build_pipeline, edge_acc, load_test_edges, predict_pairs


def shift(preds, base, pairs):
    fix = broken = changed = 0
    for key, rec in pairs.items():
        before = base.get(key, {}).get("pred")
        after = preds.get(key, {}).get("pred")
        changed += int(before != after)
        for gt in rec.get("edges", []):
            if not isinstance(gt, int):
                continue
            fix += int(before != gt and after == gt)
            broken += int(before == gt and after != gt)
    return {"fix_edges": fix, "break_edges": broken,
            "net_edges": fix - broken, "changed_pairs": changed,
            "precision": fix / (fix + broken) if fix + broken else 0.0}


def run(split_name, album_ids):
    pairs = load_test_edges(set(album_ids))
    retriever, agents, consensus = build_pipeline()
    base = predict_pairs(retriever, agents, consensus, pairs.keys())
    corrected = predict_pairs(
        retriever, agents, consensus, pairs.keys(),
        pkg_transform=lambda p: {
            **p,
            "goh_structural_mode": "stability_constraint",
            "goh_structural_weight": 0.06,
            "goh_structural_margin_gate": 0.15,
            "goh_structural_max_support": 6,
        },
    )
    return {"split": split_name, "base": edge_acc(base, pairs),
            "corrected": edge_acc(corrected, pairs),
            "shift": shift(corrected, base, pairs)}


def main():
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    result = {
        "protocol": "fixed conservative oracle-free GoH stability constraint",
        "config": {"weight": 0.06, "margin_gate": 0.15, "max_support": 6},
        "validation": run("val", splits["val"]),
        "test": run("test", splits["test"]),
    }
    out = settings.ensure_outputs("phase10")
    (out / "goh_structural_conservative.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
