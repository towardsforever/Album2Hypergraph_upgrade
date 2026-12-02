from collections import Counter, defaultdict
from itertools import combinations
from math import log1p
from graph.similarity import combined_similarity, AdaptiveThreshold


def build_candidate_hypergraph_index(nodes, by_album_pair, by_photo_pair,
                                     by_record, strict_admission=False,
                                     include_families=None):
    """Build the candidate-coupled hypergraph used by direct inference.

    Each top-k candidate is a node.  A hyperedge is a set of candidate nodes
    that share one evidence context: the same person pair across photos, the
    same proposed relation across photos, a shared person in one photo, or a
    closed person triad.  The returned incidence lists are the single source
    of truth for candidate-level hypergraph features.

    ``include_families`` restricts construction to a subset of
    ``{"pair", "same_relation", "context", "triad"}``; this is used by the
    structural ablation and is not a feature masking operation.
    """
    same_pair_label = defaultdict(list)
    same_photo_person = defaultdict(list)
    triad_edges = defaultdict(list)
    hyperedges = []
    node_to_hyperedges = defaultdict(list)

    def add_hyperedge(kind, key, ids):
        if include_families is not None and kind not in include_families:
            return
        ids = sorted(set(ids))
        if len(ids) < 3:
            return
        photos = {str(nodes[i].photo) for i in ids}
        # Same-photo context and triad edges are useful even without multiple
        # photos; pair/relation edges must represent cross-image evidence.
        if kind in {"pair", "same_relation"} and len(photos) < 2:
            return
        # In strict audit mode a context edge must contain evidence from at
        # least two distinct person-pair records.  Otherwise the top-k
        # candidates of one record would masquerade as independent support.
        if strict_admission and kind == "context":
            pair_keys = {tuple(nodes[i].pair) for i in ids}
            record_keys = {
                (str(nodes[i].photo), tuple(nodes[i].pair)) for i in ids
            }
            if len(pair_keys) < 2 or len(record_keys) < 2:
                return
        # A triad is a genuine closed context only when all three pair
        # records are represented.  The construction below already checks
        # closure, but this guard keeps the invariant explicit at admission.
        if strict_admission and kind == "triad":
            if len({tuple(nodes[i].pair) for i in ids}) < 3:
                return
        hid = len(hyperedges)
        item = {
            "hyperedge_id": hid,
            "type": kind,
            "key": list(key) if isinstance(key, tuple) else key,
            "nodes": ids,
            "order": len(ids),
            "photos": sorted(photos),
        }
        hyperedges.append(item)
        for node_id in ids:
            node_to_hyperedges[node_id].append(hid)

    for key, ids in by_album_pair.items():
        add_hyperedge("pair", key, ids)

    for node in nodes:
        key = (node.album, node.pair, node.label)
        same_pair_label[key].append(node.node_id)
        p1, p2 = node.pair
        same_photo_person[(node.album, node.photo, p1)].append(node.node_id)
        same_photo_person[(node.album, node.photo, p2)].append(node.node_id)

    for key, ids in same_pair_label.items():
        add_hyperedge("same_relation", key, ids)

    for key, ids in same_photo_person.items():
        add_hyperedge("context", key, ids)

    for (aid, photo), pair_keys in by_photo_pair.items():
        persons = sorted({p for pair in pair_keys for p in pair})
        for tri in combinations(persons, 3):
            tri_pairs = [
                tuple(sorted((tri[0], tri[1]))),
                tuple(sorted((tri[0], tri[2]))),
                tuple(sorted((tri[1], tri[2]))),
            ]
            if not all(pair in pair_keys for pair in tri_pairs):
                continue
            ids = []
            for pair in tri_pairs:
                ids.extend(by_record.get((aid, photo, pair), []))
            if len(ids) < 3:
                continue
            for pair in tri_pairs:
                triad_edges[(aid, photo, pair)].append(ids)
            add_hyperedge("triad", (aid, photo, tri), ids)

    return {
        "same_pair_label": same_pair_label,
        "same_photo_person": same_photo_person,
        "triad_edges": triad_edges,
        "hyperedges": hyperedges,
        "node_to_hyperedges": node_to_hyperedges,
    }

class Hyperedge:
    def __init__(self, edge_id, photo_ids, shared_persons, similarity):
        self.id = edge_id
        self.photo_ids = list(photo_ids) if not isinstance(photo_ids, list) else photo_ids
        self.shared_persons = shared_persons
        self.similarity = similarity
        self.aggregated_predictions = {}

    def add_aggregation(self, pair, relation, weight):
        if pair not in self.aggregated_predictions:
            self.aggregated_predictions[pair] = {}
        self.aggregated_predictions[pair][relation] = self.aggregated_predictions[pair].get(relation, 0) + weight

    def get_best_relation(self, pair):
        votes = self.aggregated_predictions.get(pair, {})
        if not votes:
            return None, 0
        total = sum(votes.values())
        if total == 0:
            return None, 0
        best = max(votes.items(), key=lambda x: x[1])
        return best[0], best[1] / total

class GoH:
    def __init__(self, album_id, graphs, hyperedges):
        self.album_id = album_id
        self.graphs = graphs
        self.hyperedges = hyperedges
        self.all_persons = set()
        for g in graphs.values():
            self.all_persons.update(g.persons)

    def find_triangles(self, hyperedge_id):
        he = self.hyperedges[hyperedge_id]
        persons = list(he.shared_persons)
        triangles = []
        for a, b, c in combinations(persons, 3):
            rels = {}
            valid = True
            for p1, p2 in [(a, b), (b, c), (a, c)]:
                rel, conf = he.get_best_relation((p1, p2))
                if rel is None:
                    rel, conf = he.get_best_relation((p2, p1))
                if rel is None:
                    valid = False
                    break
                rels[(p1, p2)] = (rel, conf)
            if valid:
                triangles.append({'persons': (a, b, c), 'relations': rels})
        return triangles

class GoHBuilder:
    def __init__(self, similarity_threshold=0.16, adaptive=True, percentile=0.4):
        self.similarity_threshold = similarity_threshold
        self.adaptive = adaptive
        self.percentile = percentile

    def build(self, album_id, graphs, edges_list):
        photo_ids = list(graphs.keys())
        if len(photo_ids) <= 1:
            return GoH(album_id, graphs, [])

        similarities = []
        n = len(photo_ids)
        for i in range(n):
            for j in range(i + 1, n):
                pid_i, pid_j = photo_ids[i], photo_ids[j]
                g1, g2 = graphs[pid_i], graphs[pid_j]
                sim = combined_similarity(g1.persons, g2.persons, g1.get_edge_set(), g2.get_edge_set())
                similarities.append((i, j, sim))

        if self.adaptive and similarities:
            sim_values = [s[2] for s in similarities]
            threshold = AdaptiveThreshold(percentile=self.percentile).fit(sim_values)
        else:
            threshold = self.similarity_threshold

        hyperedges = []
        photo_to_hyperedge = {}
        hid = 0
        for i, j, sim in similarities:
            if sim >= threshold:
                pid_i, pid_j = photo_ids[i], photo_ids[j]
                shared = graphs[pid_i].persons & graphs[pid_j].persons
                he = Hyperedge(hid, {pid_i, pid_j}, shared, sim)
                hyperedges.append(he)
                photo_to_hyperedge.setdefault(pid_i, []).append(he)
                photo_to_hyperedge.setdefault(pid_j, []).append(he)
                hid += 1

        goh = GoH(album_id, graphs, hyperedges)
        goh._threshold = threshold
        goh.photo_to_hyperedge = photo_to_hyperedge
        return goh

def aggregate_hyperedge_predictions(goh, edges_list, weight_fn):
    from config.label_maps import STR_TO_LABEL_PIPA, CONFIDENCE_WEIGHTS
    for he in goh.hyperedges:
        for pid in he.photo_ids:
            for e in edges_list:
                if e.photo_id == pid and e.top_relation in STR_TO_LABEL_PIPA:
                    pair = (str(e.person1_id), str(e.person2_id))
                    inv = (str(e.person2_id), str(e.person1_id))
                    w = CONFIDENCE_WEIGHTS.get(e.top_confidence, 1)
                    he.add_aggregation(pair, e.top_relation, w)
                    he.add_aggregation(inv, e.top_relation, w)
    return goh


# ---------------- v4：真正的高阶双层超边 ----------------
def _normalize_distribution(dist):
    total = sum(float(v) for v in dist.values())
    if total <= 0:
        return {}
    return {int(k): float(v) / total for k, v in dist.items()}


def _cosine_similarity(left, right):
    keys = set(left) | set(right)
    if not keys:
        return 0.0
    dot = sum(left.get(k, 0.0) * right.get(k, 0.0) for k in keys)
    nl = sum(v * v for v in left.values()) ** 0.5
    nr = sum(v * v for v in right.values()) ** 0.5
    return dot / (nl * nr) if nl and nr else 0.0


def _record_distribution(record, mode="top3"):
    from graph.evidence_filter import soft_distribution
    return _normalize_distribution(
        soft_distribution(record.get("cands") or [], mode=mode)
    )


def _pair_distribution_coherence(Gi, Gj, shared_pairs, mode="top3"):
    vals = []
    for pk in shared_pairs:
        vals.append(_cosine_similarity(
            _record_distribution(Gi["pairs"][pk], mode=mode),
            _record_distribution(Gj["pairs"][pk], mode=mode),
        ))
    return sum(vals) / len(vals) if vals else 0.0


def _pair_affinity(Gi, Gj, scorer=None, fallback_threshold=0.16,
                   evidence_mode="top3"):
    """Compatibility used to propose a hyperedge candidate.

    This is only a proposal signal. A final hyperedge must contain at least
    three photo nodes sharing a common person core and pass group closure.
    """
    from graph.hyperedge_scorer import photo_pair_features

    feats, shared_persons, shared_pairs, conflict_pairs = photo_pair_features(Gi, Gj)
    if not shared_persons:
        return None
    if scorer is not None:
        scorer_weight = float(scorer(feats))
    else:
        # The old fallback used conflict as positive similarity. For grouping,
        # agreement is the meaningful direction.
        scorer_weight = 0.5 * feats["s_node"] + 0.5 * (1.0 - feats["s_edge"])
        scorer_weight = max(scorer_weight, fallback_threshold)
    evidence_coh = _pair_distribution_coherence(
        Gi, Gj, shared_pairs, mode=evidence_mode
    )
    affinity = 0.65 * scorer_weight + 0.35 * evidence_coh
    return {
        "weight": round(affinity, 4),
        "scorer_weight": round(scorer_weight, 4),
        "evidence_coherence": round(evidence_coh, 4),
        "shared_persons": sorted(shared_persons),
        "shared_pairs": sorted(shared_pairs),
        "conflict_pairs": sorted(conflict_pairs),
    }


def _candidate_cores(photos, min_order=3, max_core_size=4):
    """Mine recurring person cores without turning album components into edges."""
    by_core = defaultdict(set)
    for pid, graph in photos.items():
        persons = sorted(graph.get("persons") or [])
        for size in range(2, min(max_core_size, len(persons)) + 1):
            for core in combinations(persons, size):
                by_core[core].add(pid)

    # If several cores induce exactly the same photo set, keep the largest
    # core: it carries more explicit group semantics and avoids duplicates.
    canonical = {}
    for core, members in by_core.items():
        if len(members) < min_order:
            continue
        key = frozenset(members)
        old = canonical.get(key)
        if old is None or (len(core), core) > (len(old[0]), old[0]):
            canonical[key] = (core, members)
    return [(core, sorted(members)) for core, members in canonical.values()]


def _coherent_groups(members, affinities, min_order=3, max_order=12,
                     min_affinity=0.40):
    """Extract clique-like groups; connectivity alone is intentionally rejected."""
    remaining = set(members)
    groups = []
    while len(remaining) >= min_order:
        candidates = sorted(remaining)

        def mean_to(pool, pid):
            vals = [affinities.get(tuple(sorted((pid, q))), 0.0)
                    for q in pool if q != pid]
            return sum(vals) / len(vals) if vals else 0.0

        seeds = sorted(candidates, key=lambda pid: (-mean_to(candidates, pid), pid))
        best = []
        for seed in seeds:
            group = [seed]
            pool = [x for x in candidates if x != seed]
            pool.sort(key=lambda pid: (-mean_to(group, pid), pid))
            for pid in pool:
                if len(group) >= max_order:
                    break
                vals = [affinities.get(tuple(sorted((pid, q))), 0.0) for q in group]
                if vals and min(vals) >= min_affinity:
                    group.append(pid)
            if len(group) > len(best):
                best = group

        if len(best) < min_order:
            break
        groups.append(sorted(best))
        remaining.difference_update(best)
    return groups


def _group_summary(group, core, photos, affinities, mode="top3"):
    shared_persons = set.intersection(*(set(photos[pid]["persons"]) for pid in group))
    shared_pairs = set.intersection(*(set(photos[pid]["pairs"]) for pid in group))
    pairwise = [
        affinities.get(tuple(sorted((pi, pj))), 0.0)
        for pi, pj in combinations(group, 2)
    ]
    mean_affinity = sum(pairwise) / len(pairwise) if pairwise else 0.0
    min_affinity = min(pairwise) if pairwise else 0.0

    pair_evidence = []
    conflict_pairs = []
    relation_mass = Counter()
    for pk in sorted(shared_pairs):
        records = [photos[pid]["pairs"][pk] for pid in group]
        distributions = [_record_distribution(rec, mode=mode) for rec in records]
        mass = Counter()
        top1 = []
        for rec, dist in zip(records, distributions):
            mass.update({k: v for k, v in dist.items()})
            if rec.get("mappable"):
                top1.append(rec.get("rel"))
        pred = max(mass.items(), key=lambda kv: (kv[1], -kv[0]))[0] if mass else None
        total = sum(mass.values())
        consistency = 0.0
        if pred is not None:
            # `pred` is a label id; top1 is kept as strings in raw records.
            from config.label_maps import LABEL_TO_STR_PIPA
            pred_name = LABEL_TO_STR_PIPA.get(pred)
            consistency = (sum(1 for rel in top1 if rel == pred_name) / len(top1)
                           if top1 else 0.0)
        relation_mass.update(mass)
        if len(set(top1)) > 1:
            conflict_pairs.append(list(pk))
        pair_evidence.append({
            "pair": list(pk),
            "pred": pred,
            "distribution": {str(k): round(v, 4) for k, v in
                             _normalize_distribution(mass).items()},
            "consistency": round(consistency, 4),
            "n_photos": len(records),
        })

    pair_coherence = []
    for pk in sorted(shared_pairs):
        for pi, pj in combinations(group, 2):
            pair_coherence.append(_cosine_similarity(
                _record_distribution(photos[pi]["pairs"][pk], mode=mode),
                _record_distribution(photos[pj]["pairs"][pk], mode=mode),
            ))
    evidence_coherence = sum(pair_coherence) / len(pair_coherence) if pair_coherence else 0.0
    group_score = 0.50 * mean_affinity + 0.30 * min_affinity + 0.20 * evidence_coherence
    return {
        "photos": list(group),
        "order": len(group),
        "core_persons": list(core),
        "shared_persons": sorted(shared_persons),
        "shared_pairs": [list(pk) for pk in sorted(shared_pairs)],
        "conflict_pairs": conflict_pairs,
        "pair_evidence": pair_evidence,
        "relation_distribution": {
            str(k): round(v, 4) for k, v in _normalize_distribution(relation_mass).items()
        },
        "mean_affinity": round(mean_affinity, 4),
        "min_affinity": round(min_affinity, 4),
        "evidence_coherence": round(evidence_coherence, 4),
        "group_score": round(group_score, 4),
        "conflict_rate": round(
            len(conflict_pairs) / max(1, len(shared_pairs)), 4
        ),
    }


def _admit_hyperedge(summary, *, policy="legacy", group_threshold=0.5,
                     coherence_threshold=None, conflict_threshold=None,
                     min_order=3):
    """Decide whether a photo group enters the positive evidence channel.

    ``legacy`` preserves the registered 84.77 construction.  ``strict`` is
    an opt-in audit policy: a group must be a closed multi-photo object with
    shared pair evidence, coherent candidate distributions, and bounded
    conflict.  Conflict groups are kept in the separate negative channel and
    are never admitted as positive support by this function.
    """
    if policy not in {"legacy", "strict"}:
        raise ValueError(f"unknown hyperedge admission policy: {policy}")
    if int(summary.get("order", 0)) < int(min_order):
        return False
    if not summary.get("shared_pairs"):
        return False
    if float(summary.get("group_score", 0.0)) < float(group_threshold):
        return False
    if policy == "legacy":
        return True
    tau = (float(coherence_threshold)
           if coherence_threshold is not None
           else float(group_threshold))
    if float(summary.get("evidence_coherence", 0.0)) < tau:
        return False
    conflict_limit = (0.50 if conflict_threshold is None
                      else float(conflict_threshold))
    if float(summary.get("conflict_rate", 0.0)) > conflict_limit:
        return False
    return True


def build_higher_order_hyperedges(photos, scorer=None, tau=0.16, threshold=0.5,
                                  prune_weight=0.2, min_order=3, max_order=12,
                                  max_core_size=4, group_threshold=0.5,
                                  evidence_mode="top3", admission_policy="legacy",
                                  coherence_threshold=None,
                                  conflict_threshold=None):
    """Build overlapping, multi-photo evidence and conflict hyperedges.

    A hyperedge is induced by a recurring person core C:
        H_C = {G_i : C is contained in V_i}
    It is admitted only after clique-like closure over photo compatibility.
    Pairwise links are returned separately as proposal diagnostics/baselines.
    """
    pair_links = []
    affinities = {}
    for pi, pj in combinations(sorted(photos.keys()), 2):
        info = _pair_affinity(
            photos[pi], photos[pj], scorer, tau, evidence_mode=evidence_mode
        )
        if info is None:
            continue
        key = tuple(sorted((pi, pj)))
        affinities[key] = info["weight"]
        pair_links.append({
            "photos": [pi, pj],
            "weight": info["weight"],
            "scorer_weight": info["scorer_weight"],
            "evidence_coherence": info["evidence_coherence"],
            "shared_persons": info["shared_persons"],
            "shared_pairs": [list(pk) for pk in info["shared_pairs"]],
            "conflict_pairs": [list(pk) for pk in info["conflict_pairs"]],
            "type": "pair_link",
        })

    evidence, conflict = [], []
    n_group_candidates = 0
    seen = set()
    for core, members in _candidate_cores(photos, min_order, max_core_size):
        groups = _coherent_groups(
            members, affinities, min_order=min_order, max_order=max_order,
            min_affinity=max(0.40, threshold * 0.80 if scorer is not None else tau),
        )
        for group in groups:
            summary = _group_summary(group, core, photos, affinities,
                                     mode=evidence_mode)
            if not summary["shared_pairs"]:
                continue
            key = (tuple(summary["photos"]), tuple(summary["shared_persons"]))
            if key in seen:
                continue
            seen.add(key)
            n_group_candidates += 1
            summary["weight"] = summary["group_score"]
            summary["type"] = "evidence"
            admitted = _admit_hyperedge(
                summary,
                policy=admission_policy,
                group_threshold=max(group_threshold, prune_weight),
                coherence_threshold=coherence_threshold,
                conflict_threshold=conflict_threshold,
                min_order=min_order,
            )
            summary["admission_policy"] = admission_policy
            summary["admitted"] = bool(admitted)
            if admitted:
                evidence.append(summary)

            if summary["conflict_pairs"]:
                conflict_doc = dict(summary)
                conflict_doc["type"] = "conflict"
                conflict_doc["weight"] = summary["conflict_rate"]
                conflict.append(conflict_doc)

    evidence.sort(key=lambda he: (-he["order"], -he["weight"], he["photos"]))
    conflict.sort(key=lambda he: (-he["order"], -he["weight"], he["photos"]))
    return {
        "evidence": evidence,
        "conflict": conflict,
        "pair_links": pair_links,
            "stats": {
                "evidence_order_hist": dict(Counter(he["order"] for he in evidence)),
                "conflict_order_hist": dict(Counter(he["order"] for he in conflict)),
                "max_evidence_order": max((he["order"] for he in evidence), default=0),
                "min_evidence_order": min((he["order"] for he in evidence), default=0),
                "n_pair_links": len(pair_links),
            "n_group_candidates": n_group_candidates,
            "n_admitted_evidence": len(evidence),
            "admission_policy": admission_policy,
            },
    }


def _canonical_pair(pair):
    return tuple(sorted(str(x) for x in pair))


def build_pair_hyperedge_index(dual, min_order=3, edge_type="evidence"):
    """Index genuine multi-photo hyperedges by the person pair they support."""
    index = defaultdict(list)
    for he in dual.get(edge_type, []):
        if int(he.get("order", len(he.get("photos", [])))) < min_order:
            continue
        for pair in he.get("shared_pairs", []):
            index[_canonical_pair(pair)].append(he)
    return index


def _is_conflict_pair(structure, pair_key):
    pair_key = _canonical_pair(pair_key)
    return pair_key in {_canonical_pair(pair) for pair in structure.get("conflict_pairs", [])}


def _bounded_gain(value, min_gain, max_gain):
    return max(min_gain, min(max_gain, value))


def _structure_weight(structure, order=2, conflict_gamma=0.25,
                      order_weight="log"):
    weight = max(float(structure.get("weight", structure.get("group_score", 0.0))), 0.0)
    if order_weight == "log":
        weight *= log1p(max(int(order), 1))
    coherence = float(structure.get("evidence_coherence", 0.0))
    weight *= 0.5 + 0.5 * max(0.0, coherence)
    conflict_rate = max(float(structure.get("conflict_rate", 0.0)), 0.0)
    return weight * max(0.0, 1.0 - conflict_gamma * conflict_rate)


def _gains_from_support(candidate_labels, support, conflict, topology_beta,
                        conflict_gamma, min_gain, max_gain):
    if not candidate_labels:
        return {}
    max_support = max(support.values(), default=0.0) or 1.0
    max_conflict = max(conflict.values(), default=0.0) or 1.0
    gains = {}
    for label in candidate_labels:
        pos = support.get(label, 0.0) / max_support
        neg = conflict.get(label, 0.0) / max_conflict
        value = 1.0 + topology_beta * pos - topology_beta * conflict_gamma * neg
        gains[label] = _bounded_gain(value, min_gain, max_gain)
    return gains


def hypergraph_candidate_gains(records, pair_key, incident_hyperedges,
                               mode="top3", topology_beta=0.5,
                               conflict_gamma=0.25, min_gain=0.5,
                               max_gain=2.0, leave_one_out=True,
                               order_weight="log"):
    """Estimate candidate-relation reliability from incident multi-photo hyperedges."""
    from graph.evidence_filter import soft_distribution

    gains = []
    used = 0
    pair_key = _canonical_pair(pair_key)
    incident = [
        he for he in incident_hyperedges
        if he.get("type", "evidence") == "evidence"
        and int(he.get("order", len(he.get("photos", [])))) >= 3
    ]
    photo_to_record = {str(rec.get("photo")): rec for rec in records}
    for rec in records:
        rec_photo = str(rec.get("photo"))
        candidate_labels = set(soft_distribution(rec.get("cands") or [], mode=mode))
        support = Counter()
        conflict = Counter()
        for he in incident:
            photos = {str(pid) for pid in he.get("photos", [])}
            if rec_photo not in photos:
                continue
            peers = []
            for photo in photos:
                if leave_one_out and photo == rec_photo:
                    continue
                peer = photo_to_record.get(photo)
                if peer is not None:
                    peers.append(peer)
            if not peers:
                continue
            mass = Counter()
            for peer in peers:
                mass.update(soft_distribution(peer.get("cands") or [], mode=mode))
            prior = _normalize_distribution(mass)
            if not prior:
                continue
            used += 1
            weight = _structure_weight(
                he,
                order=he.get("order", len(photos)),
                conflict_gamma=conflict_gamma,
                order_weight=order_weight,
            )
            conflict_pair = _is_conflict_pair(he, pair_key)
            for label in candidate_labels:
                p_label = prior.get(label, 0.0)
                support[label] += weight * p_label
                if conflict_pair:
                    conflict[label] += weight * (1.0 - p_label)
        gains.append(_gains_from_support(
            candidate_labels, support, conflict, topology_beta,
            conflict_gamma, min_gain, max_gain,
        ))
    return gains, used


def aggregate_pair_with_hypergraph(records, pair_key, incident_hyperedges,
                                   mode="top3", topology_beta=0.5,
                                   conflict_gamma=0.25, min_gain=0.5,
                                   max_gain=2.0, leave_one_out=True):
    """Aggregate top-k evidence after candidate-coupled hypergraph calibration."""
    from graph.evidence_filter import aggregate_pair_weighted

    candidate_gains, used = hypergraph_candidate_gains(
        records, pair_key, incident_hyperedges, mode=mode,
        topology_beta=topology_beta, conflict_gamma=conflict_gamma,
        min_gain=min_gain, max_gain=max_gain, leave_one_out=leave_one_out,
    )
    return aggregate_pair_weighted(
        records, mode=mode, candidate_gains=candidate_gains,
        source="hypergraph_candidate",
        topology_beta=topology_beta,
        n_topology_structures=used,
    )


def build_dual_hyperedges(photos, scorer=None, tau=0.16, threshold=0.5,
                          prune_weight=0.2, min_order=3, max_order=12,
                          evidence_mode="top3", admission_policy="legacy",
                          coherence_threshold=None,
                          conflict_threshold=None):
    """Compatibility wrapper for the v4 pipeline.

    The `evidence` and `conflict` lists now contain only genuine hyperedges
    with at least `min_order` photo nodes. Binary photo links live in
    `pair_links` and are never reported as hyperedges.
    """
    return build_higher_order_hyperedges(
        photos, scorer=scorer, tau=tau, threshold=threshold,
        prune_weight=prune_weight, min_order=min_order, max_order=max_order,
        evidence_mode=evidence_mode, admission_policy=admission_policy,
        coherence_threshold=coherence_threshold,
        conflict_threshold=conflict_threshold,
    )
