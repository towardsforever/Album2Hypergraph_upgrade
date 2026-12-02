"""Candidate-closed soft cycle factors over the GoH pair graph.

Triangles and quadrilaterals are represented as alternate paths that close
with a masked target edge. Composition rules are learned from train labels;
inference consumes only GoH candidate distributions on the support edges.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
from math import exp, log


RELATION_FAMILIES = {
    0: "family", 1: "family", 2: "family", 3: "family", 5: "family",
    4: "affiliative", 7: "affiliative", 6: "group", 12: "group",
    13: "group", 14: "group", 8: "role", 9: "hierarchical",
    10: "hierarchical", 11: "hierarchical", 15: "professional",
}


def relation_family(label):
    return RELATION_FAMILIES.get(int(label), "other")


def _source_signature(row):
    """Stable proxy for a GoH evidence source when raw hyperedge ids are absent."""
    hyperedges = row.get("selected_hyperedges") or row.get("hyperedges") or []
    ids = tuple(sorted(str(h.get("hyperedge_id")) for h in hyperedges
                       if h.get("hyperedge_id") is not None))
    if ids:
        return ("hyperedge", ids)
    return (
        int(row.get("n_photos", 0) or 0),
        int(row.get("n_nodes", 0) or 0),
        int(row.get("used_nodes", 0) or 0),
        int(row.get("n_triads", 0) or 0),
        int(row.get("n_top1_labels", 0) or 0),
    )


def _norm(values):
    clean = {int(k): max(0.0, float(v)) for k, v in (values or {}).items()}
    total = sum(clean.values())
    return {k: v / total for k, v in clean.items()} if total else {}


def _majority(values):
    counts = Counter(int(x) for x in (values or []))
    return max(counts, key=lambda x: (counts[x], -x)) if counts else None


def enumerate_cycle_paths(rows, max_hops=3, max_paths_per_target=128):
    """Find target-excluded simple paths whose closure forms a cycle."""
    by_album = defaultdict(dict)
    for key, row in rows.items():
        album, pair = key
        by_album[str(album)][tuple(pair)] = (key, row)

    result = defaultdict(list)
    for album, graph in by_album.items():
        adjacency = defaultdict(set)
        for a, b in graph:
            adjacency[a].add(b)
            adjacency[b].add(a)
        for target, (target_key, _) in graph.items():
            source, destination = target
            found = []

            def walk(node, seen, edge_keys, nodes):
                if len(edge_keys) >= int(max_hops):
                    return
                for nxt in sorted(adjacency[node]):
                    edge = tuple(sorted((node, nxt)))
                    if edge == target or nxt in seen:
                        continue
                    support_key, _ = graph[edge]
                    next_edges = edge_keys + [support_key]
                    next_nodes = nodes + [nxt]
                    if nxt == destination:
                        if len(next_edges) >= 2:
                            found.append({
                                "support_keys": tuple(next_edges),
                                "intermediate_nodes": tuple(next_nodes[1:-1]),
                                "order": len(next_edges) + 1,
                                "album": album,
                            })
                        continue
                    walk(nxt, seen | {nxt}, next_edges, next_nodes)

            walk(source, {source}, [], [source])
            unique = {}
            for path in found:
                identity = (path["support_keys"], path["intermediate_nodes"])
                unique.setdefault(identity, path)
            result[target_key] = sorted(
                unique.values(),
                key=lambda x: (len(x["support_keys"]), x["intermediate_nodes"]),
            )[:max(0, int(max_paths_per_target))]
    return dict(result)


def mine_composition_rules(train_rows, paths, smoothing=2.0):
    """Learn P(target relation | typed alternate path) from train GT only."""
    target_counts = Counter()
    pattern_counts = defaultdict(Counter)
    body_albums = defaultdict(set)
    for key, row in train_rows.items():
        head = _majority(row.get("gt"))
        if head is None:
            continue
        target_counts[head] += 1
        # One observation per target/body prevents duplicate paths from
        # masquerading as independent training examples.
        seen_bodies = set()
        for path in paths.get(key, []):
            body = tuple(_majority(train_rows[s].get("gt"))
                         for s in path["support_keys"])
            if None in body or body in seen_bodies:
                continue
            seen_bodies.add(body)
            pattern_counts[body][head] += 1
            body_albums[body].add(str(key[0]))

    total_targets = sum(target_counts.values()) or 1
    labels = sorted(target_counts)
    prior = {label: target_counts[label] / total_targets for label in labels}
    rules = {}
    for body, counts in pattern_counts.items():
        support = sum(counts.values())
        posterior = {
            label: (counts[label] + float(smoothing) * prior[label])
            / (support + float(smoothing))
            for label in labels
        }
        ranked = sorted(posterior.items(), key=lambda x: (-x[1], x[0]))
        rules[body] = {
            "body": body,
            "support": support,
            "album_support": len(body_albums[body]),
            "posterior": posterior,
            "peak_confidence": ranked[0][1],
            "peak_head": ranked[0][0],
        }
    return rules, prior


def _top_labels(row, limit=2):
    dist = _norm(row.get("hyper_scores"))
    return sorted(dist.items(), key=lambda x: (-x[1], x[0]))[:max(1, int(limit))]


def _branch_agreement(branches, candidates):
    """Return whether retained path channels agree on one candidate."""
    labels = sorted({int(x) for x in (candidates or [])})
    preds = []
    for branch in branches or []:
        scores = {label: float((branch.get("scores") or {}).get(label, 0.0))
                  for label in labels}
        if scores and any(value != 0.0 for value in scores.values()):
            preds.append(max(scores, key=lambda label: (scores[label], -label)))
    return len(preds) >= 2 and len(set(preds)) == 1


def _edge_disjoint_count(branches):
    """Greedily count path channels with disjoint support-edge identities."""
    chosen = []
    used = set()
    for branch in sorted(branches or [], key=lambda item: -float(item.get("strength", 0.0))):
        support = set(tuple(key) for key in branch.get("support_keys") or [])
        if support and support.isdisjoint(used):
            chosen.append(branch)
            used.update(support)
    return len(chosen)


def build_cycle_profile(rows, paths, rules, prior, *, min_support=5,
                        min_album_support=2, min_confidence=0.45,
                        top_labels=2, max_branches=4):
    """Create contrastive soft evidence from independent closing paths."""
    profiles = {}
    for key, row in rows.items():
        candidates = sorted({int(x) for x in (row.get("candidate_labels") or [])})
        branches = []
        supported_heads = set()
        for path in paths.get(key, []):
            choices = [_top_labels(rows[s], top_labels) for s in path["support_keys"]]
            if any(not x for x in choices):
                continue
            vector = Counter()
            matched_mass = 0.0
            for combination in product(*choices):
                body = tuple(label for label, _ in combination)
                rule = rules.get(body)
                if (rule is None or rule["support"] < int(min_support)
                        or rule["album_support"] < int(min_album_support)
                        or rule["peak_confidence"] < float(min_confidence)):
                    continue
                supported_heads.add(int(rule["peak_head"]))
                probability = 1.0
                for _, mass in combination:
                    probability *= mass
                probability = probability ** (1.0 / len(combination))
                probability *= 0.90 ** max(0, len(combination) - 2)
                matched_mass += probability
                for label in candidates:
                    post = rule["posterior"].get(label, 0.0)
                    base = prior.get(label, 0.0)
                    vector[label] += probability * log((post + 1e-3) / (base + 1e-3))
            if matched_mass:
                scale = max(1.0, matched_mass)
                branches.append({
                    "scores": {label: vector[label] / scale for label in candidates},
                    "strength": max((abs(v) for v in vector.values()), default=0.0) / scale,
                    # Retain the masked support-edge identity for downstream
                    # dependency auditing.  It is never used as target evidence.
                    "support_keys": tuple(path["support_keys"]),
                    "intermediate_nodes": path["intermediate_nodes"],
                    "order": path["order"],
                    "matched_mass": matched_mass,
                    "source_channels": tuple(sorted(
                        {_source_signature(rows[s]) for s in path["support_keys"]},
                        key=repr)),
                })
        # A repeated intermediate-person route or the same GoH source signature
        # is one evidence channel, never multiple votes.
        channels = {}
        for branch in sorted(branches, key=lambda x: -x["strength"]):
            channel = (tuple(branch["intermediate_nodes"]),
                       tuple(branch["source_channels"]))
            channels.setdefault(channel, branch)
        selected = sorted(channels.values(), key=lambda x: -x["strength"])[
            :max(1, int(max_branches))]
        scores = {
            label: (sum(b["scores"].get(label, 0.0) for b in selected) / len(selected)
                    if selected else 0.0)
            for label in candidates
        }
        consistency = {}
        for label in candidates:
            positive = sum(b["scores"].get(label, 0.0) > 0 for b in selected)
            negative = sum(b["scores"].get(label, 0.0) < 0 for b in selected)
            consistency[label] = ((positive - negative) / len(selected)
                                   if selected else 0.0)
            scores[label] *= 0.5 + 0.5 * consistency[label]
        profiles[key] = {
            "scores": scores,
            "branches": selected,
            "n_independent": len(selected),
            "candidate_closed": True,
            "target_excluded": True,
            "supported_heads": sorted(supported_heads & set(candidates)),
            "n_source_channels": len(selected),
            "source_consistency": consistency,
        }
    return profiles


def rerank(rows, profiles, *, alpha=0.4, replacement_alpha=None,
           confirmation_alpha=None, min_independent=1,
           structural_margin=0.05, family_weights=None,
           replacement_min_independent=None,
           replacement_max_base_margin=None,
           replacement_min_edge_disjoint=0,
           replacement_require_branch_agreement=False,
           defer_triangle_only=False):
    """Convexly blend GoH scores with the cycle-factor distribution."""
    output = {}
    for key, row in rows.items():
        candidates = sorted({int(x) for x in (row.get("candidate_labels") or [])})
        base = {k: v for k, v in _norm(row.get("hyper_scores")).items()
                if k in candidates}
        profile = profiles.get(key) or {}
        logits = {label: float((profile.get("scores") or {}).get(label, 0.0))
                  for label in candidates}
        if logits:
            peak = max(logits.values())
            values = {label: exp(min(30.0, value - peak)) for label, value in logits.items()}
            z = sum(values.values()) or 1.0
            structural = {label: value / z for label, value in values.items()}
            ranked = sorted(structural.values(), reverse=True)
            margin = ranked[0] - ranked[1] if len(ranked) > 1 else ranked[0]
        else:
            structural, margin = {}, 0.0
        base_pred = max(base, key=lambda x: (base[x], -x)) if base else None
        structural_pred = max(structural, key=lambda x: (structural[x], -x)) if structural else None
        is_replacement = (structural_pred is not None and structural_pred != base_pred)
        alpha_value = (replacement_alpha if is_replacement and replacement_alpha is not None
                       else confirmation_alpha if not is_replacement and confirmation_alpha is not None
                       else alpha)
        family_weight = 1.0
        if family_weights and structural_pred is not None:
            family_weight = float(family_weights.get(
                relation_family(structural_pred), 1.0))
        applied = (profile.get("n_independent", 0) >= int(min_independent)
                   and margin >= float(structural_margin) and bool(base))
        replacement_gate = {
            "base_margin": (max(base.values(), default=0.0)
                            - sorted(base.values(), reverse=True)[1]
                            if len(base) > 1 else max(base.values(), default=0.0)),
            "edge_disjoint": _edge_disjoint_count(profile.get("branches") or []),
            "branch_agreement": _branch_agreement(profile.get("branches") or [], candidates),
            "triangle_only": bool(profile.get("branches")) and all(
                int(branch.get("order", 0)) == 3
                for branch in profile.get("branches") or []
            ),
        }
        if applied and is_replacement:
            if (replacement_min_independent is not None
                    and int(profile.get("n_independent", 0))
                    < int(replacement_min_independent)):
                applied = False
            if (replacement_max_base_margin is not None
                    and replacement_gate["base_margin"] > float(replacement_max_base_margin)):
                applied = False
            if replacement_gate["edge_disjoint"] < int(replacement_min_edge_disjoint):
                applied = False
            if (replacement_require_branch_agreement
                    and not replacement_gate["branch_agreement"]):
                applied = False
            if defer_triangle_only and replacement_gate["triangle_only"]:
                applied = False
        scores = dict(base)
        if applied:
            mix = max(0.0, min(1.0, float(alpha_value) * family_weight))
            scores = {label: ((1.0 - mix) * base.get(label, 0.0)
                              + mix * structural.get(label, 0.0))
                      for label in candidates}
        pred = max(scores, key=lambda x: (scores[x], -x)) if scores else None
        output[key] = {
            **row,
            "cycle_pred": pred,
            "cycle_scores": scores,
            "cycle_applied": applied,
            "cycle_trace": {
                "candidate_closed": True,
                "target_excluded": True,
                "n_independent": profile.get("n_independent", 0),
                "structural_margin": margin,
                "base_pred": base_pred,
                "structural_pred": structural_pred,
                "replacement_direction": is_replacement,
                "family_weight": family_weight,
                "n_source_channels": profile.get("n_source_channels", 0),
                "branches": profile.get("branches", []),
                "replacement_gate": replacement_gate,
                "replacement_min_independent": replacement_min_independent,
            },
        }
    return output
