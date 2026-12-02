"""Audit every final prediction changed by the robustness tail-drop probe."""
from __future__ import annotations

import json
import platform
import sys
from collections import Counter

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]

from config import settings
from graph.evidence_filter import load_photo_graphs
import experiment_mainline_robustness as rob
import experiment_related_pair_consensus as rpc


def main():
    data = rob._load_data()
    frozen = rob._frozen()
    clean_rows = rob._copy_rows(data["test"])
    clean_final, _, _, _ = rob._predict(clean_rows, data["train"], frozen)
    tail_rows = rob._tail_drop(data["test"], 1)
    tail_final, _, _, _ = rob._predict(tail_rows, data["train"], frozen)

    graphs = rpc.selective.ch.load_photo_graphs()
    pair_records = rpc.selective.ch._records_by_pair(graphs)
    details = []
    for key, old_row in data["test"].items():
        before, after = clean_final.get(key), tail_final.get(key)
        if before == after:
            continue
        tail_row = tail_rows[key]
        removed = sorted(set(old_row.get("candidate_labels") or []) -
                         set(tail_row.get("candidate_labels") or []))
        raw = pair_records.get((str(key[0]), tuple(key[1])), [])
        rank_info = []
        for label in removed:
            ranks = []
            for rec in raw:
                for rank, item in enumerate(rec.get("cands") or []):
                    if item[0] in rpc.selective.ch.STR_TO_LABEL_PIPA and rpc.selective.ch.STR_TO_LABEL_PIPA[item[0]] == int(label):
                        ranks.append(rank + 1)
            rank_info.append({"label": int(label), "observed_ranks": ranks})
        gts = [gt for gt in old_row.get("gt") or [] if isinstance(gt, int)]
        clean_ok = [before == gt for gt in gts]
        tail_ok = [after == gt for gt in gts]
        if any((not x) and y for x, y in zip(clean_ok, tail_ok)):
            change_type = "fix"
        elif any(x and (not y) for x, y in zip(clean_ok, tail_ok)):
            change_type = "break"
        else:
            change_type = "prediction_change_without_edge_outcome_change"
        details.append({
            "album": str(key[0]), "pair": [str(x) for x in key[1]],
            "gt": gts, "change_type": change_type,
            "clean_final": before, "tail_drop_final": after,
            "goh_prediction": old_row.get("hyper_pred"),
            "goh_margin": old_row.get("hyper_margin"),
            "removed_candidate": rank_info,
            "original_candidate_labels": old_row.get("candidate_labels"),
            "original_hyper_scores": old_row.get("hyper_scores"),
            "tail_candidate_labels": tail_row.get("candidate_labels"),
            "tail_hyper_scores": tail_row.get("hyper_scores"),
        })
    counts = Counter(x["change_type"] for x in details)
    rank_counts = Counter()
    for item in details:
        for removed in item["removed_candidate"]:
            for rank in removed["observed_ranks"]:
                rank_counts[rank] += 1
    output = {"protocol": {"dataset": "PIPA", "split": "album-level seed=42",
                           "perturbation": "remove the lowest GoH score candidate before GoHC",
                           "python": platform.python_version()},
              "n_final_flips": len(details), "change_type_counts": dict(counts),
              "removed_label_observed_rank_counts": dict(rank_counts),
              "details": details}
    out = settings.ensure_outputs("phase10")
    (out / "tail_drop_flip_audit.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Tail-drop flip audit", "", f"Final flips: {len(details)}; counts: {dict(counts)}.",
             f"Removed-label observed raw candidate ranks: {dict(rank_counts)}.", "",
             "| Album | Pair | GT | GoH | Clean final | Tail-drop final | Removed label/rank | Type |", "|---|---|---:|---:|---:|---:|---|---|"]
    for x in details:
        removed = "; ".join(f"{r['label']}@{r['observed_ranks']}" for r in x["removed_candidate"])
        lines.append(f"| {x['album']} | {','.join(x['pair'])} | {x['gt']} | {x['goh_prediction']} | {x['clean_final']} | {x['tail_drop_final']} | {removed} | {x['change_type']} |")
    (out / "tail_drop_flip_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("protocol", "n_final_flips", "change_type_counts", "removed_label_observed_rank_counts")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
