"""Paired significance and margin diagnostics for the frozen union rerun."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2")]
from config import settings

RESULTS = settings.OUTPUTS_DIR / "phase10"
SOURCE = RESULTS / "cycle_related_union_test.json"
OUT_JSON = RESULTS / "rerun_significance_margin_analysis.json"
OUT_MD = RESULTS / "rerun_significance_margin_analysis.md"
PREDICTIONS = ("album_top3_pooling", "goh", "path_gohc", "full_gohc_union")


def main():
    report = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = report["instance_predictions"]
    results = {}
    for name in PREDICTIONS:
        correct = [r[name] == r["gt"] for r in rows]
        results[name] = {"correct": sum(correct), "total": len(rows),
                         "accuracy": 100 * sum(correct) / len(rows)}

    comparisons = []
    pairs = (("album_top3_pooling", "goh"), ("goh", "path_gohc"),
             ("goh", "full_gohc_union"),
             ("album_top3_pooling", "full_gohc_union"))
    for a, b in pairs:
        wins = losses = 0
        by_album = defaultdict(list)
        for r in rows:
            ca, cb = r[a] == r["gt"], r[b] == r["gt"]
            wins += int(not ca and cb)
            losses += int(ca and not cb)
            by_album[r["album"]].append(int(cb) - int(ca))
        discordant = wins + losses
        p = float(binomtest(min(wins, losses), discordant, 0.5,
                            alternative="two-sided").pvalue) if discordant else 1.0
        comparisons.append({"a": a, "b": b, "b_only_correct": wins,
                            "a_only_correct": losses, "mcnemar_exact_p": p})

    # Paired album-cluster bootstrap preserves within-album dependence.
    albums = sorted({r["album"] for r in rows})
    rng = np.random.default_rng(42)
    sampled = rng.integers(0, len(albums), size=(10000, len(albums)))
    sizes = np.array([sum(r["album"] == album for r in rows) for album in albums])
    denominator = sizes[sampled].sum(axis=1)
    bootstrap = {}
    for a, b in pairs:
        album_delta = np.array([
            sum(int(r[b] == r["gt"]) - int(r[a] == r["gt"])
                for r in rows if r["album"] == album)
            for album in albums
        ])
        numer = album_delta[sampled].sum(axis=1)
        values = 100 * numer / denominator
        bootstrap[f"{a}->{b}"] = {
            "ci95": [float(np.quantile(values, .025)),
                     float(np.quantile(values, .975))],
            "repeats": 10000, "unit": "album"}

    bins = [(0.0, .1, "[0, 0.1)"), (.1, .2, "[0.1, 0.2)"),
            (.2, .5, "[0.2, 0.5)"), (.5, 1.0000001, "[0.5, 1.0]")]
    margin_rows = []
    for low, high, label in bins:
        subset = [r for r in rows if r.get("goh_margin") is not None and
                  low <= float(r["goh_margin"]) < high]
        fix = sum(r["goh"] != r["gt"] and r["full_gohc_union"] == r["gt"] for r in subset)
        broken = sum(r["goh"] == r["gt"] and r["full_gohc_union"] != r["gt"] for r in subset)
        margin_rows.append({"goh_margin_bin": label, "n": len(subset),
                            "fix": fix, "break": broken, "net": fix - broken,
                            "precision": fix / (fix + broken) if fix + broken else None})

    output = {"source": str(SOURCE), "protocol": report.get("protocol"),
              "n_instances": len(rows), "accuracy": results,
              "paired_tests": comparisons, "paired_album_bootstrap": bootstrap,
              "margin_bins": margin_rows}
    OUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Rerun significance and margin analysis", "",
             "Source: frozen current rerun; paired test records, with album-cluster bootstrap.", "",
             "| Method | Correct / total | Accuracy (%) |", "|---|---:|---:|"]
    for name, value in results.items():
        lines.append(f"| {name} | {value['correct']} / {value['total']} | {value['accuracy']:.4f} |")
    lines += ["", "| Paired comparison (B vs A) | B-only correct | A-only correct | Exact McNemar p | Album bootstrap 95% CI (pt) |",
              "|---|---:|---:|---:|---:|"]
    for item in comparisons:
        key = f"{item['a']}->{item['b']}"
        ci = bootstrap[key]["ci95"]
        lines.append(f"| {item['b']} vs. {item['a']} | {item['b_only_correct']} | {item['a_only_correct']} | {item['mcnemar_exact_p']:.6g} | [{ci[0]:.4f}, {ci[1]:.4f}] |")
    lines += ["", "| GoH margin bin | n | Fix | Break | Net | Precision |", "|---|---:|---:|---:|---:|---:|"]
    for item in margin_rows:
        precision = "N/A" if item["precision"] is None else f"{100*item['precision']:.2f}%"
        lines.append(f"| {item['goh_margin_bin']} | {item['n']} | {item['fix']} | {item['break']} | {item['net']} | {precision} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
