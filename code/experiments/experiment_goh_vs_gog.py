"""Matched GoH--GoG representation audit.

This is a representation-level comparison, not a second headline result.  It
keeps the candidate file, K=3, album split, target labels, classifier family
and validation grid fixed. GoH uses set-valued group statistics; GoG uses
view-specific pairwise-neighbour statistics, equivalent to lazy clique
expansion of the same incidence sets. The model computes neighbour summaries
from the incidence index without materializing a global adjacency matrix; a
separate audit counts the exact clique-expanded structure size.

Run with the pinned reproduction environment (Python 3.10.6,
scikit-learn 1.7.2):

    py -3.10 experiment_goh_vs_gog.py
"""

from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from l0_pipeline import load_test_edges

from experiments import experiment_candidate_hypergraph_reliability as core


SEED = 42


def _pair_key(key):
    return (str(key[0]), tuple(key[1]))


def _clique_stats(data):
    """Count GoH incidence and the GoG clique expansion exactly."""
    hyperedges = data["_index"]["hyperedges"]
    incidence = 0
    raw_pairs = 0
    gog_edges = set()
    for edge in hyperedges:
        ids = sorted(set(int(i) for i in edge["nodes"]))
        incidence += len(ids)
        raw_pairs += len(ids) * (len(ids) - 1) // 2
        for pos, left in enumerate(ids):
            for right in ids[pos + 1 :]:
                gog_edges.add((left, right))
    return {
        "candidate_nodes": len(data["nodes"]),
        "goh_hyperedges": len(hyperedges),
        "goh_node_hyperedge_incidences": incidence,
        "gog_raw_clique_pairs": raw_pairs,
        "gog_unique_pair_edges": len(gog_edges),
        "gog_endpoint_incidences": 2 * len(gog_edges),
        "clique_duplicate_factor": (
            raw_pairs / len(gog_edges) if gog_edges else 0.0
        ),
        "hyperedge_order_min": min((e["order"] for e in hyperedges), default=0),
        "hyperedge_order_max": max((e["order"] for e in hyperedges), default=0),
    }


def _coverage(data, split_pairs):
    """Report an explicit, query-level cross-photo evidence definition.

    A target query is covered when its pair has a pair-view hyperedge with at
    least three candidate observations from at least two photos.  This is the
    same incidence support for both representations; GoG loses the fact that
    those neighbours came from one shared set, but not their endpoints.
    """
    covered = set()
    for edge in data["_index"]["hyperedges"]:
        if edge["type"] != "pair":
            continue
        if edge["order"] >= 3 and len(edge.get("photos", [])) >= 2:
            covered.add(_pair_key(edge["key"]))
    queries = {_pair_key(k) for k in split_pairs}
    n = len(queries)
    n_covered = len(queries & covered)
    return {
        "target_queries": n,
        "pair_view_evidence_available_queries": n_covered,
        "pair_view_evidence_availability_pct": 100.0 * n_covered / n if n else 0.0,
        "definition": "pair-view hyperedge order >=3 and >=2 source photos",
    }


def _query_change(base, current, split_pairs):
    changed = 0
    for key in split_pairs:
        q = _pair_key(key)
        if base["preds"].get(q) != current["preds"].get(q):
            changed += 1
    n = len(split_pairs)
    return {
        "changed_queries": changed,
        "query_change_coverage_pct": 100.0 * changed / n if n else 0.0,
    }


def _representation_metrics(name, current, album, data, split_pairs, timings, feature_dim):
    delta = core._delta_against(album, current, split_pairs)
    coverage = _coverage(data, split_pairs)
    coverage.update(_query_change(album, current, split_pairs))
    fix = delta["fix_edges"]
    break_ = delta["break_edges"]
    coverage.update(
        {
            "accuracy_pct": current["accuracy"],
            "correct": current["correct"],
            "total": current["total"],
            "fix_edges_vs_top3_pooling": fix,
            "break_edges_vs_top3_pooling": break_,
            "net_edges_vs_top3_pooling": delta["net_edges"],
            "correction_precision_pct": (
                100.0 * fix / (fix + break_) if fix + break_ else 0.0
            ),
            "feature_dimension": feature_dim,
            "timing_sec": timings,
            "complexity": {
                "index_or_graph_build": (
                    "O(N + I) indexed incidence" if name == "GoH" else
                    "O(N + sum_h |H_h|^2) clique expansion"
                ),
                "representation_space": (
                    "O(N + I) nodes plus node--hyperedge incidences" if name == "GoH" else
                    "O(N + E_G) nodes plus unique pair edges"
                ),
                "feature_extraction": "O(sum_h |H_h|^2) for current per-candidate leave-one-out group aggregation",
            },
        }
    )
    return coverage


def main():
    total_start = time.perf_counter()
    graphs = core.load_photo_graphs()
    data = core._build_nodes(graphs, mode="top3")
    goh_build_start = time.perf_counter()
    data["_index"] = core._prepare_index(data)
    goh_build_sec = time.perf_counter() - goh_build_start
    structure_start = time.perf_counter()
    structure = _clique_stats(data)
    gog_build_sec = time.perf_counter() - structure_start
    structure["goh_index_build_sec"] = round(goh_build_sec, 4)
    structure["gog_clique_expansion_sec"] = round(gog_build_sec, 4)
    structure["goh_estimated_incidence_index_bytes"] = structure["goh_node_hyperedge_incidences"] * 8
    structure["gog_estimated_endpoint_index_bytes"] = structure["gog_endpoint_incidences"] * 8

    splits = core._load_splits()
    train_ids = set(splits["train"])
    val_ids = set(splits["val"])
    test_ids = set(splits["test"])
    val_pairs = load_test_edges(val_ids)
    test_pairs = load_test_edges(test_ids)

    album_start = time.perf_counter()
    pair_records = core._records_by_pair(graphs)
    album_val = core._predict_album_aggregate(pair_records, val_pairs, mode="top3")
    album_test = core._predict_album_aggregate(pair_records, test_pairs, mode="top3")
    album_sec = time.perf_counter() - album_start

    result = {
        "protocol": {
            "dataset": "PIPA",
            "candidate_mode": "top3 (K=3)",
            "split": "same album-level seed=42 split as registered GoH",
            "classifier": "HistGradientBoostingClassifier; same grid and seed for GoH and GoG",
            "representation_only_change": True,
            "GoH": "set-valued evidence incidence",
            "GoG": "view-specific pairwise-neighbour statistics (lazy clique expansion of the same incidence sets)",
            "GoG_adjacency_materialized_for_model": False,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "structure": structure,
        "coverage_definition": _coverage(data, test_pairs),
        "top3_pooling": {
            "accuracy_pct": album_test["accuracy"],
            "correct": album_test["correct"],
            "total": album_test["total"],
            "timing_sec": {"prediction": round(album_sec, 4)},
        },
        "representations": {},
    }
    try:
        import sklearn
        result["environment"]["scikit_learn"] = sklearn.__version__
    except Exception:
        result["environment"]["scikit_learn"] = "unavailable"

    test_predictions = {}
    for feature_set, name in (("hypergraph", "GoH"), ("graph", "GoG")):
        t_feature = time.perf_counter()
        Xtr, ytr, _ = core._feature_matrix(data, feature_set, train_ids)
        Xva, yva, _ = core._feature_matrix(data, feature_set, val_ids)
        feature_sec = time.perf_counter() - t_feature

        t_fit = time.perf_counter()
        clf, selected, grid = core._fit_reliability(Xtr, ytr, Xva, yva, seed=SEED)
        fit_sec = time.perf_counter() - t_fit

        t_infer = time.perf_counter()
        val_rho = core._node_reliability_map(clf, data, feature_set, val_ids)
        test_rho = core._node_reliability_map(clf, data, feature_set, test_ids)
        val_pred = core._infer_from_hypergraph(data, val_rho, val_pairs)
        test_pred = core._infer_from_hypergraph(data, test_rho, test_pairs)
        infer_sec = time.perf_counter() - t_infer
        test_predictions[name] = test_pred

        result["representations"][name] = {
            "validation": {
                "accuracy_pct": val_pred["accuracy"],
                "correct": val_pred["correct"],
                "total": val_pred["total"],
                "selected": selected,
                "grid": grid,
            },
            "test": _representation_metrics(
                name,
                test_pred,
                album_test,
                data,
                test_pairs,
                {
                    "representation_build": round(
                        goh_build_sec if name == "GoH" else gog_build_sec, 4
                    ),
                    "feature_build": round(feature_sec, 4),
                    "classifier_fit": round(fit_sec, 4),
                    "inference": round(infer_sec, 4),
                    "representation_plus_model": round(
                        (goh_build_sec if name == "GoH" else gog_build_sec)
                        + feature_sec + fit_sec + infer_sec,
                        4,
                    ),
                },
                int(Xtr.shape[1]) if Xtr.ndim == 2 else 0,
            ),
        }

    from scipy.stats import binomtest
    goh_only_correct = gog_only_correct = 0
    for key, split_rec in test_pairs.items():
        q = _pair_key(key)
        goh_pred = test_predictions["GoH"]["preds"].get(q)
        gog_pred = test_predictions["GoG"]["preds"].get(q)
        for gt in split_rec["edges"]:
            if not isinstance(gt, int):
                continue
            h_ok = goh_pred == gt
            g_ok = gog_pred == gt
            goh_only_correct += int(h_ok and not g_ok)
            gog_only_correct += int(g_ok and not h_ok)
    discordant = goh_only_correct + gog_only_correct
    result["paired_goh_vs_gog"] = {
        "GoH_only_correct_edges": goh_only_correct,
        "GoG_only_correct_edges": gog_only_correct,
        "discordant_edges": discordant,
        "net_correct_edges_in_favor_of_GoH": goh_only_correct - gog_only_correct,
        "mcnemar_exact_two_sided_p": (
            float(binomtest(min(goh_only_correct, gog_only_correct), discordant, 0.5).pvalue)
            if discordant else 1.0
        ),
    }

    result["runtime_sec"] = round(time.perf_counter() - total_start, 2)
    out_dir = settings.ensure_outputs("phase10")
    out_path = out_dir / "goh_vs_gog_audit.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# GoH versus GoG: matched representation audit",
        "",
        "This audit fixes the PIPA candidate file, K=3, album split, classifier family,",
        "validation grid and seed. Only the evidence representation changes.",
        "",
        "## Results",
        "",
        "| Representation | Accuracy | Correct / total | Pair-view evidence availability | Changed queries | Fix / Break / Net vs pooling | Precision | Build / feature / fit / inference (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("GoH", "GoG"):
        m = result["representations"][name]["test"]
        t = m["timing_sec"]
        lines.append(
            f"| {name} | {m['accuracy_pct']:.4f}% | {m['correct']} / {m['total']} | "
            f"{m['pair_view_evidence_available_queries']} / {m['target_queries']} "
            f"({m['pair_view_evidence_availability_pct']:.2f}%) | "
            f"{m['changed_queries']} / {m['target_queries']} ({m['query_change_coverage_pct']:.2f}%) | "
            f"{m['fix_edges_vs_top3_pooling']} / {m['break_edges_vs_top3_pooling']} / {m['net_edges_vs_top3_pooling']} | "
            f"{m['correction_precision_pct']:.2f}% | "
            f"{t['representation_build']:.3f} / {t['feature_build']:.3f} / "
            f"{t['classifier_fit']:.3f} / {t['inference']:.3f} |"
        )
    lines += [
        "",
        "## Structure and asymptotic cost",
        "",
        f"- Candidate nodes: **{structure['candidate_nodes']:,}**.",
        f"- GoH: **{structure['goh_hyperedges']:,}** hyperedges and **{structure['goh_node_hyperedge_incidences']:,}** node--hyperedge incidences.",
        f"- GoG clique expansion: **{structure['gog_unique_pair_edges']:,}** unique pair edges from **{structure['gog_raw_clique_pairs']:,}** raw clique pairs (duplicate factor {structure['clique_duplicate_factor']:.2f}x).",
        "- GoH incidence-index construction and storage scale as O(N + I), where I is the node--hyperedge incidence count. GoG clique construction scales as O(N + sum_h |H_h|^2), with O(N + E_G) storage for E_G unique pair edges.",
        "- In the current implementation, both representations compute per-candidate leave-one-out group/neighbour summaries, so feature extraction is O(sum_h |H_h|^2) in the worst case. GoH's linear incidence-index storage does not imply linear total feature-computation time.",
        "",
        "Pair-view evidence availability counts queries with a pair-view hyperedge of order at least three spanning at least two photos. GoH and GoG have the same numerator because they start from the same incidence; the distinction is whether shared set membership is retained. GoG neighbour features are computed lazily from the incidence index; the separately timed clique audit constructs the unique-edge set only to count its size. Fix/Break/Net are edge-level changes relative to top-3 pooling, whereas changed-query coverage is pair-level.",
        "",
        f"Paired GoH-versus-GoG correctness: GoH alone is correct on {goh_only_correct} edges and GoG alone on {gog_only_correct}; exact two-sided McNemar p={result['paired_goh_vs_gog']['mcnemar_exact_two_sided_p']:.4g}.",
        "",
        f"Full JSON: `{out_path}`",
    ]
    md_path = out_dir / "goh_vs_gog_audit.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "markdown": str(md_path), "result": result}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
