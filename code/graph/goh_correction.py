"""Single boundary for GoH candidate correction strategies.

The GoH agent owns orchestration; this module owns correction policy.  Every
strategy is opt-in and candidate-closed.  The default path returns the input
distribution unchanged, which keeps the headline baseline stable.
"""
from __future__ import annotations


def apply_correction(pkg, base_scores):
    """Return ``(scores, trace)`` for one explicitly selected correction mode."""
    scores = {int(k): float(v) for k, v in (base_scores or {}).items()}
    if not scores:
        return scores, None
    mode = pkg.get("goh_correction_mode")
    if mode in (None, "none"):
        return scores, None

    if mode == "balanced_profile":
        from graph.goh_evidence_profile import build_evidence_profile
        view = pkg.get("hypergraph_view") or {}
        profile = build_evidence_profile(
            scores.keys(), scores,
            view.get("selected_hyperedges") or pkg.get("hyperedges") or [],
            pair_key=pkg.get("pair"), max_support=int(pkg.get("goh_max_support", 8)),
            conflict_penalty=float(pkg.get("goh_conflict_penalty", 0.30)),
        )
        mix = max(0.0, min(0.35, float(pkg.get("goh_profile_mix", 0.15))))
        if profile.get("scores") and mix:
            structural = profile["scores"]
            scores = {k: (1 - mix) * scores.get(k, 0.0) + mix * structural.get(k, 0.0)
                      for k in scores}
        return scores, {"mode": mode, "mix": mix, "profile": profile,
                        "candidate_closed": True}

    if mode in ("stability_constraint", "top1_consensus"):
        from graph.goh_structural_constraint import (
            rerank, structural_profile, top1_consensus_profile,
        )
        view = pkg.get("hypergraph_view") or {}
        edges = view.get("selected_hyperedges") or pkg.get("hyperedges") or []
        if mode == "stability_constraint":
            profile = structural_profile(
                scores.keys(), edges, pair_key=pkg.get("pair"),
                max_support=int(pkg.get("goh_structural_max_support", 8)),
                incidence_threshold=float(pkg.get("goh_incidence_threshold", 0.15)),
            )
        else:
            profile = top1_consensus_profile(
                scores.keys(), edges, pair_key=pkg.get("pair"),
                max_support=int(pkg.get("goh_structural_max_support", 8)),
                min_top1_mass=float(pkg.get("goh_top1_min_mass", 0.25)),
            )
        _, corrected, trace = rerank(
            scores, scores.keys(), profile,
            weight=float(pkg.get("goh_structural_weight", 0.12)),
            margin_gate=float(pkg.get("goh_structural_margin_gate", 0.10)),
        )
        trace["mode"] = mode
        return corrected, trace

    if mode == "typed_motif":
        from models.typed_motif_constraint import collect_consensus, rerank
        labels = list(scores)
        support, consensus = collect_consensus(
            pkg.get("typed_motif_branches") or [], labels,
            min_independent=int(pkg.get("motif_min_independent", 2)),
            max_branches=int(pkg.get("motif_max_branches", 3)),
            target_family_by_label=pkg.get("motif_target_families"),
        )
        _, corrected, trace = rerank(
            scores, labels, support,
            weight=max(0.0, min(0.25, float(pkg.get("motif_weight", 0.15)))),
            conflict_scores=pkg.get("motif_conflict_scores"),
            conflict_weight=max(0.0, min(0.10, float(pkg.get("motif_conflict_weight", 0.05)))),
            margin=pkg.get("motif_margin"), margin_limit=pkg.get("motif_margin_limit"),
        )
        trace.update({"mode": mode, "consensus": consensus})
        return corrected, trace

    if mode == "gpcc":
        from graph.gpcc import build_profile, rerank
        view = pkg.get("hypergraph_view") or {}
        profile = build_profile(
            scores.keys(), view.get("selected_hyperedges") or pkg.get("hyperedges") or [],
            pair_key=pkg.get("pair"), max_support=int(pkg.get("gpcc_max_support", 8)),
            top_k=int(pkg.get("gpcc_top_k", 2)), min_mass=float(pkg.get("gpcc_min_mass", 0.20)),
            conflict_ratio_floor=float(pkg.get("gpcc_conflict_floor", 0.0)),
        )
        _, corrected, trace = rerank(
            scores, scores.keys(), profile,
            weight=float(pkg.get("gpcc_weight", 0.10)),
            margin_gate=float(pkg.get("gpcc_margin_gate", 0.03)),
            min_channels=int(pkg.get("gpcc_min_channels", 2)),
            ratio_gate=float(pkg.get("gpcc_ratio_gate", 0.60)),
            base_margin_gate=float(pkg.get("gpcc_base_margin_gate", 1.0)),
        )
        trace["mode"] = mode
        return corrected, trace

    if mode in ("source_calibrated", "gohc"):
        from graph.source_calibrated import build_source_profile, rerank
        view = pkg.get("hypergraph_view") or {}
        profile = build_source_profile(
            scores.keys(), view.get("selected_hyperedges") or pkg.get("hyperedges") or [],
            pair_key=pkg.get("pair"), max_groups=int(pkg.get("source_max_groups", 8)),
            min_mass=float(pkg.get("source_min_mass", 0.20)),
            photo_overlap_gate=float(pkg.get("source_photo_overlap_gate", 0.50)),
            person_overlap_gate=float(pkg.get("source_person_overlap_gate", 0.60)),
            context_evidence=((pkg.get("evidence_context") or {}).get("context_evidence")
                              if (mode == "gohc" or pkg.get("source_include_context"))
                              else None),
        )
        _, corrected, trace = rerank(
            scores, scores.keys(), profile,
            weight=float(pkg.get("source_weight", 0.10)),
            base_margin_gate=float(pkg.get("source_base_margin_gate", 0.15)),
            min_groups=int(pkg.get("source_min_groups", 2)),
            stability_gate=float(pkg.get("source_stability_gate", 0.70)),
            min_context_support=int(pkg.get("source_min_context_support", 2)),
            context_only=(mode == "gohc"),
        )
        trace["mode"] = mode
        return corrected, trace

    raise ValueError(f"Unknown GoH correction mode: {mode}")
