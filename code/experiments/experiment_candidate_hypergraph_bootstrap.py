"""Cluster bootstrap for the candidate-hypergraph accuracy comparison.

The resampling unit is the album, not the raw edge.  This preserves the
dependence induced by repeated observations of the same album-pair and gives
confidence intervals for both accuracy and paired method differences.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "Album2Hypergraph_v2" / "experiments"
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import experiment_candidate_hypergraph_metric_audit as audit
from config import settings

METHODS = {
    "album_pooling": "base_pred",
    "candidate_hypergraph": "hyper_pred",
    "hypergraph_rule_correction": "corrected_pred",
}


def _majority(labels):
    labels = [x for x in labels if isinstance(x, int)]
    if not labels:
        return None
    counts = Counter(labels)
    return max(counts.items(), key=lambda item: (item[1], -item[0]))[0]


def _album_units(rows):
    """Return sufficient statistics for each album under two accuracy units."""
    albums = defaultdict(lambda: defaultdict(lambda: {
        "correct": 0,
        "total": 0,
    }))
    for key, row in rows.items():
        album = str(key[0])
        labels = [gt for gt in row["gt"] if isinstance(gt, int)]
        majority = _majority(labels)
        for method, pred_key in METHODS.items():
            pred = row.get(pred_key)
            for gt in labels:
                albums[album][f"{method}:raw"]["correct"] += int(pred == gt)
                albums[album][f"{method}:raw"]["total"] += 1
            if majority is not None:
                albums[album][f"{method}:pair"]["correct"] += int(
                    pred == majority
                )
                albums[album][f"{method}:pair"]["total"] += 1
    return albums


def _pooled(units, sampled_albums):
    totals = defaultdict(lambda: {"correct": 0, "total": 0})
    for album in sampled_albums:
        for key, stats in units[album].items():
            totals[key]["correct"] += stats["correct"]
            totals[key]["total"] += stats["total"]
    result = {}
    for method in METHODS:
        result[method] = {}
        for unit in ("raw", "pair"):
            stats = totals[f"{method}:{unit}"]
            result[method][unit] = (
                100.0 * stats["correct"] / stats["total"]
                if stats["total"] else 0.0
            )
    return result


def _percentile_interval(values, alpha=0.05):
    values = np.asarray(values, dtype=float)
    return [
        float(np.percentile(values, 100.0 * alpha / 2.0)),
        float(np.percentile(values, 100.0 * (1.0 - alpha / 2.0))),
    ]


def _summarise(samples, point):
    arr = np.asarray(samples, dtype=float)
    return {
        "estimate": float(point),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "ci95": _percentile_interval(arr),
        "probability_gt_zero": float(np.mean(arr > 0)),
    }


def main(n_boot=5000, seed=42):
    t0 = time.monotonic()
    out = settings.ensure_outputs("phase10")
    prepared = audit._prepare()
    rows = prepared["test_rows"]
    units = _album_units(rows)
    albums = sorted(units)
    rng = np.random.default_rng(seed)

    point = _pooled(units, albums)
    accuracy_samples = {
        method: {"raw": [], "pair": []}
        for method in METHODS
    }
    delta_samples = {
        method: {"raw": [], "pair": []}
        for method in METHODS
        if method != "album_pooling"
    }
    for _ in range(int(n_boot)):
        sampled = rng.choice(albums, size=len(albums), replace=True)
        pooled = _pooled(units, sampled)
        for method in METHODS:
            for unit in ("raw", "pair"):
                accuracy_samples[method][unit].append(
                    pooled[method][unit]
                )
        for method in delta_samples:
            for unit in ("raw", "pair"):
                delta_samples[method][unit].append(
                    pooled[method][unit] - pooled["album_pooling"][unit]
                )

    report = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42",
            "resampling_unit": "album",
            "bootstrap_replicates": int(n_boot),
            "seed": int(seed),
            "interval": "percentile 95% bootstrap CI",
            "comparison": "paired within each resampled album",
            "selected_correction_config": prepared["selected_config"],
        },
        "n_albums": len(albums),
        "point_estimates": point,
        "accuracy": {},
        "delta_vs_album_pooling": {},
        "runtime_sec": round(time.monotonic() - t0, 1),
    }
    for method in METHODS:
        report["accuracy"][method] = {}
        for unit in ("raw", "pair"):
            report["accuracy"][method][unit] = _summarise(
                accuracy_samples[method][unit],
                point[method][unit],
            )
    for method in delta_samples:
        report["delta_vs_album_pooling"][method] = {}
        for unit in ("raw", "pair"):
            report["delta_vs_album_pooling"][method][unit] = _summarise(
                delta_samples[method][unit],
                point[method][unit] - point["album_pooling"][unit],
            )

    json_path = out / "candidate_hypergraph_bootstrap.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Candidate hypergraph album bootstrap",
        "",
        f"- albums: {len(albums)}",
        f"- replicates: {n_boot}",
        "- unit: album-level paired resampling",
        "",
        "## Accuracy",
        "",
        "| method | raw-edge estimate | raw-edge 95% CI | pair-majority estimate | pair-majority 95% CI |",
        "|---|---:|---|---:|---|",
    ]
    for method in METHODS:
        raw = report["accuracy"][method]["raw"]
        pair = report["accuracy"][method]["pair"]
        lines.append(
            f"| {method} | {raw['estimate']:.2f}% | "
            f"[{raw['ci95'][0]:.2f}, {raw['ci95'][1]:.2f}] | "
            f"{pair['estimate']:.2f}% | "
            f"[{pair['ci95'][0]:.2f}, {pair['ci95'][1]:.2f}] |"
        )
    lines.extend([
        "",
        "## Paired delta versus album pooling",
        "",
        "| method | raw-edge delta | raw-edge 95% CI | pair-majority delta | pair-majority 95% CI | P(delta > 0) |",
        "|---|---:|---|---:|---|---:|",
    ])
    for method in delta_samples:
        raw = report["delta_vs_album_pooling"][method]["raw"]
        pair = report["delta_vs_album_pooling"][method]["pair"]
        lines.append(
            f"| {method} | {raw['estimate']:+.2f}pt | "
            f"[{raw['ci95'][0]:+.2f}, {raw['ci95'][1]:+.2f}] | "
            f"{pair['estimate']:+.2f}pt | "
            f"[{pair['ci95'][0]:+.2f}, {pair['ci95'][1]:+.2f}] | "
            f"raw {raw['probability_gt_zero']:.3f}; "
            f"pair {pair['probability_gt_zero']:.3f} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "The interval is cluster-aware because albums, rather than raw records, "
        "are resampled. The bootstrap probability is descriptive and does not "
        "replace a pre-specified hypothesis test.",
    ])
    md_path = out / "candidate_hypergraph_bootstrap.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    for method in METHODS:
        raw = report["accuracy"][method]["raw"]
        pair = report["accuracy"][method]["pair"]
        print(
            f"{method}: raw={raw['estimate']:.2f}% "
            f"CI=[{raw['ci95'][0]:.2f},{raw['ci95'][1]:.2f}] "
            f"pair={pair['estimate']:.2f}% "
            f"CI=[{pair['ci95'][0]:.2f},{pair['ci95'][1]:.2f}]"
        )
    for method in delta_samples:
        raw = report["delta_vs_album_pooling"][method]["raw"]
        pair = report["delta_vs_album_pooling"][method]["pair"]
        print(
            f"delta {method}: raw={raw['estimate']:+.2f}pt "
            f"CI=[{raw['ci95'][0]:+.2f},{raw['ci95'][1]:+.2f}] "
            f"pair={pair['estimate']:+.2f}pt "
            f"CI=[{pair['ci95'][0]:+.2f},{pair['ci95'][1]:+.2f}]"
        )
    return report


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
