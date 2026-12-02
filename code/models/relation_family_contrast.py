"""Candidate-closed relation-family contrast over leave-one-edge-out GoH context.

The implementation is label-id agnostic: callers provide a label-to-name map,
so the same constraint can run on PIPA and PISC without sharing numeric ids.
Evidence is collapsed by third person to prevent path multiplicity from being
mistaken for independent support.
"""
from __future__ import annotations

from collections import defaultdict
from math import log


FAMILIES = (
    "family", "social", "intimate", "group", "hierarchical",
    "professional", "commercial", "none", "other",
)

NAME_TO_FAMILY = {
    "father-child": "family",
    "mother-child": "family",
    "grandpa-grandchild": "family",
    "grandma-grandchild": "family",
    "siblings": "family",
    "family-members": "family",
    "friends": "social",
    "lovers/spouses": "intimate",
    "couple": "intimate",
    "classmates": "group",
    "band members": "group",
    "dance team members": "group",
    "sport team members": "group",
    "presenter-audience": "hierarchical",
    "teacher-student": "hierarchical",
    "trainer-trainee": "hierarchical",
    "leader-subordinate": "hierarchical",
    "colleagues": "professional",
    "professional": "professional",
    "commercial": "commercial",
    "no-relationship": "none",
}


def relation_family(name):
    return NAME_TO_FAMILY.get(str(name).strip().lower(), "other")


def _normalise(values):
    total = sum(max(0.0, float(v)) for v in values.values())
    if total <= 0:
        return {}
    return {k: max(0.0, float(v)) / total for k, v in values.items()}


def _third_person(target, neighbour):
    shared = set(target) & set(neighbour)
    if not shared:
        return None
    extra = [x for x in neighbour if x not in set(target)]
    # A repeated target pair is not an independent context channel.
    return str(extra[0]) if extra else None


def context_by_third_person(rows, label_to_name):
    """Return a family distribution and independent channel count per pair."""
    by_group = defaultdict(dict)
    for (group, pair), row in rows.items():
        by_group[str(group)][tuple(pair)] = row

    contexts = {}
    for group, pairs in by_group.items():
        for target, _ in pairs.items():
            channels = defaultdict(lambda: defaultdict(float))
            channel_sources = defaultdict(list)
            for neighbour, other in pairs.items():
                if neighbour == target:
                    continue
                third = _third_person(target, neighbour)
                if third is None:
                    continue
                scores = _normalise(other.get("hyper_scores") or other.get("scores") or {})
                for label, value in scores.items():
                    family = relation_family(label_to_name.get(label, str(label)))
                    channels[third][family] += value
                channel_sources[third].append(list(neighbour))

            combined = defaultdict(float)
            channel_trace = []
            for third, values in sorted(channels.items()):
                dist = _normalise(values)
                if not dist:
                    continue
                for family, value in dist.items():
                    combined[family] += value
                channel_trace.append({
                    "third_person": third,
                    "family_distribution": dist,
                    "source_pairs": channel_sources[third],
                })
            n_channels = len(channel_trace)
            context = {family: value / n_channels for family, value in combined.items()} \
                if n_channels else {}
            contexts[(group, target)] = {
                "distribution": context,
                "n_independent_channels": n_channels,
                "channels": channel_trace,
                "target_excluded": True,
            }
    return contexts


def fit_profiles(rows, label_to_name, *, alpha=1.0):
    """Estimate P(context family | target family) from training rows only."""
    contexts = context_by_third_person(rows, label_to_name)
    counts = {target: {source: float(alpha) for source in FAMILIES}
              for target in FAMILIES}
    samples = defaultdict(int)
    global_counts = {source: float(alpha) for source in FAMILIES}
    for key, row in rows.items():
        context = contexts.get(key, {}).get("distribution") or {}
        if not context:
            continue
        target_families = {
            relation_family(label_to_name.get(label, str(label)))
            for label in row.get("gt", [])
        }
        for target in target_families:
            samples[target] += 1
            for source, value in context.items():
                counts[target][source] += float(value)
        for source, value in context.items():
            global_counts[source] += float(value)
    profiles = {target: _normalise(values) for target, values in counts.items()}
    return {
        "profiles": profiles,
        "global_profile": _normalise(global_counts),
        "samples_per_family": dict(samples),
        "alpha": float(alpha),
        "training_only": True,
    }


def contrast_scores(row, context, profile_model, label_to_name, *, min_channels=2):
    """Return bounded, candidate-specific contrasts in [-0.5, 0.5]."""
    candidates = list(dict.fromkeys(row.get("candidate_labels") or []))
    if context.get("n_independent_channels", 0) < int(min_channels) or len(candidates) < 2:
        return {}, {"applied": False, "reason": "insufficient_independent_context"}
    distribution = context.get("distribution") or {}
    if not distribution:
        return {}, {"applied": False, "reason": "empty_context"}

    raw = {}
    candidate_families = {}
    for label in candidates:
        family = relation_family(label_to_name.get(label, str(label)))
        candidate_families[label] = family
        profile = profile_model["profiles"].get(family) or profile_model["global_profile"]
        raw[label] = sum(float(value) * log(max(float(profile.get(source, 0.0)), 1e-9))
                         for source, value in distribution.items())
    lo, hi = min(raw.values()), max(raw.values())
    if hi - lo <= 1e-12:
        return {label: 0.0 for label in candidates}, {
            "applied": False, "reason": "same_family_or_equal_profile",
            "candidate_families": candidate_families,
        }
    contrast = {label: (value - lo) / (hi - lo) - 0.5 for label, value in raw.items()}
    return contrast, {
        "applied": True,
        "candidate_closed": True,
        "candidate_families": candidate_families,
        "raw_log_likelihood": raw,
        "contrast": contrast,
        "n_independent_channels": context["n_independent_channels"],
        "target_excluded": bool(context.get("target_excluded")),
    }


def rerank(row, context, profile_model, label_to_name, *, weight=0.1,
           min_channels=2, margin_limit=None):
    candidates = set(row.get("candidate_labels") or [])
    base = {label: value for label, value in
            _normalise(row.get("hyper_scores") or row.get("scores") or {}).items()
            if not candidates or label in candidates}
    if margin_limit is not None and float(row.get("hyper_margin", 0.0)) > float(margin_limit):
        pred = max(base, key=lambda x: (base[x], str(x))) if base else None
        return pred, base, {"applied": False, "reason": "margin_limit", "candidate_closed": True}
    contrast, trace = contrast_scores(
        row, context, profile_model, label_to_name, min_channels=min_channels)
    scores = dict(base)
    for label, value in contrast.items():
        if not candidates or label in candidates:
            scores[label] = scores.get(label, 0.0) + float(weight) * float(value)
    pred = max(scores, key=lambda x: (scores[x], str(x))) if scores else None
    trace.update({"weight": float(weight), "candidate_closed": True})
    return pred, scores, trace
