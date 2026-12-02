"""v4 Retrieval 层：按边从超图记忆库装配证据包，分发给四个专家 Agent。

证据包结构：
  pair:      人物对证据记录（相册分布/一致性/场景多样性/flags）
  conflict:  该 pair 的跨图冲突记录（可为 None）
  triangles: 含该 pair 的三角链列表
  rule_hits: 触发的传递规则候选 [{head, weight, rule, triangle}]
  neg_hits:  命中的负约束 [{pattern, support}]
"""
import json
import sys
from collections import Counter
from math import log1p
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config.label_maps import STR_TO_LABEL_PIPA, LABEL_TO_STR_PIPA


class Retriever:
    def __init__(self, memory_root, max_hyperedges=8,
                 max_conflict_hyperedges=2, candidate_pool_size=20):
        from graph.memory_store import MemoryStore
        self.store = MemoryStore(memory_root)
        self.max_hyperedges = max_hyperedges
        self.max_conflict_hyperedges = max_conflict_hyperedges
        self.candidate_pool_size = candidate_pool_size
        rules = self.store.get_rules()
        self.rules = rules
        self._conflicts = None
        # 规则索引：(body_r1_id, body_r2_id) -> rule
        self.rule_index = {}
        for r in rules.get("transitivity_rules", []):
            b = r["body"]
            key = tuple(sorted((STR_TO_LABEL_PIPA[b[0]], STR_TO_LABEL_PIPA[b[1]])))
            self.rule_index[key] = r
        self.neg_patterns = []
        for n in rules.get("negative_rules", []):
            pat = [STR_TO_LABEL_PIPA[x] for x in n["pattern"]]
            self.neg_patterns.append((pat, n["support"]))
        self._tri_cache = {}
        self._hyperedge_cache = {}

    def _conflict_doc(self):
        if self._conflicts is None:
            self._conflicts = self.store.get_conflicts()
        return self._conflicts

    def _triangles_of(self, album):
        if album not in self._tri_cache:
            self._tri_cache[album] = self.store.get_triangles(album)
        return self._tri_cache[album]

    def _album_pairs(self, album):
        return list(self.store.iter_album_evidence(album))

    def _hyperedges_of(self, album):
        album = str(album)
        if album not in self._hyperedge_cache:
            self._hyperedge_cache[album] = self.store.get_hyperedges(album)
        return self._hyperedge_cache[album]

    @staticmethod
    def _hyperedge_matches(he, pair_key):
        pair = list(pair_key)
        shared_pairs = {tuple(sorted(x)) for x in he.get("shared_pairs", [])}
        if tuple(pair_key) in shared_pairs:
            return True
        return set(pair).issubset(set(he.get("shared_persons", [])))

    @staticmethod
    def _canon_pair(pair):
        return tuple(sorted(str(x) for x in pair))

    @staticmethod
    def _safe_float(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _float_distribution(dist):
        out = {}
        for key, value in (dist or {}).items():
            try:
                out[int(key)] = float(value)
            except (TypeError, ValueError):
                continue
        return out

    @staticmethod
    def _margin(dist):
        vals = sorted(dist.values(), reverse=True)
        if not vals:
            return 0.0
        if len(vals) == 1:
            return vals[0]
        return vals[0] - vals[1]

    @staticmethod
    def _cosine(left, right):
        keys = set(left) | set(right)
        if not keys:
            return 0.0
        dot = sum(left.get(k, 0.0) * right.get(k, 0.0) for k in keys)
        nl = sum(v * v for v in left.values()) ** 0.5
        nr = sum(v * v for v in right.values()) ** 0.5
        return dot / (nl * nr) if nl and nr else 0.0

    @staticmethod
    def _jaccard(left, right):
        left, right = set(left), set(right)
        if not left and not right:
            return 0.0
        return len(left & right) / len(left | right)

    def _hyperedge_similarity(self, left, right):
        """Near-duplicate score used by diversity-aware view extraction."""
        photo_sim = self._jaccard(left.get("photos", []), right.get("photos", []))
        person_sim = self._jaccard(
            left.get("shared_persons", []), right.get("shared_persons", [])
        )
        left_dist = self._float_distribution(
            (left.get("target_evidence") or {}).get("distribution")
            or left.get("relation_distribution")
        )
        right_dist = self._float_distribution(
            (right.get("target_evidence") or {}).get("distribution")
            or right.get("relation_distribution")
        )
        rel_sim = self._cosine(left_dist, right_dist)
        return 0.4 * photo_sim + 0.3 * person_sim + 0.3 * rel_sim

    @staticmethod
    def _source_signature(he):
        """Stable provenance key for downstream correction modules."""
        photos = tuple(sorted(str(x) for x in he.get("photos", [])))
        persons = tuple(sorted(str(x) for x in he.get("shared_persons", [])))
        pairs = tuple(sorted(tuple(sorted(str(y) for y in x))
                            for x in he.get("shared_pairs", [])))
        return {"photos": photos, "persons": persons, "pairs": pairs}

    def _score_hyperedge_for_pair(self, he, pair_key, evidence):
        """Score one hyperedge for the queried pair.

        The score is deterministic and query-aware: direct pair evidence is
        preferred, coherent higher-order support is rewarded, and query-related
        conflicts are retained but capped rather than allowed to dominate.
        """
        pair_key = self._canon_pair(pair_key)
        shared_pairs = {self._canon_pair(x) for x in he.get("shared_pairs", [])}
        shared_persons = {str(x) for x in he.get("shared_persons", [])}
        conflict_pairs = {self._canon_pair(x) for x in he.get("conflict_pairs", [])}

        direct = 1.0 if pair_key in shared_pairs else 0.0
        person_overlap = len(set(pair_key) & shared_persons) / max(1, len(pair_key))
        target_conflict = 1.0 if pair_key in conflict_pairs else 0.0

        target = he.get("target_evidence") or {}
        target_dist = self._float_distribution(target.get("distribution"))
        if not target_dist and direct:
            target_dist = self._float_distribution((evidence or {}).get("distribution"))
        target_support = max(target_dist.values(), default=0.0)
        target_margin = self._margin(target_dist)

        order = int(he.get("order", len(he.get("photos", [])) or 1))
        order_score = min(log1p(max(order, 1)) / log1p(12), 1.0)
        reliability = self._safe_float(he.get("group_score", he.get("weight", 0.0)))
        coherence = self._safe_float(he.get("evidence_coherence"))
        conflict_rate = self._safe_float(he.get("conflict_rate"))
        conflict = min(1.0, 0.65 * target_conflict + 0.35 * conflict_rate)

        query_score = (
            0.35 * direct
            + 0.10 * person_overlap
            + 0.20 * reliability
            + 0.15 * coherence
            + 0.12 * target_support
            + 0.08 * target_margin
            + 0.05 * order_score
            - 0.15 * conflict
        )
        if he.get("type") == "conflict" and not target_conflict:
            query_score -= 0.08

        # Preserve provenance quality separately from retrieval relevance.  A
        # high query score can still come from a conflicted or incoherent
        # hyperedge; downstream constraints should not treat those signals as
        # independent votes.
        evidence_quality = max(0.0, min(1.0,
            query_score
            * (0.5 + 0.5 * max(0.0, min(1.0, coherence)))
            * (1.0 - 0.5 * max(0.0, min(1.0, conflict_rate)))
            * (1.0 if direct else 0.75)
        ))

        return {
            "query_score": round(query_score, 4),
            "score_parts": {
                "direct": round(direct, 4),
                "person_overlap": round(person_overlap, 4),
                "reliability": round(reliability, 4),
                "coherence": round(coherence, 4),
                "target_support": round(target_support, 4),
                "target_margin": round(target_margin, 4),
                "order_score": round(order_score, 4),
                "conflict": round(conflict, 4),
            },
            "direct_match": bool(direct),
            "target_conflict": bool(target_conflict),
            "evidence_quality": round(evidence_quality, 4),
        }

    def _select_diverse(self, candidates, limit, eta=0.75):
        def selection_score(h):
            # Query relevance finds pair-specific evidence; provenance quality
            # downweights coherent-looking but conflicted sources.  Keep the
            # relevance term dominant to avoid changing the retrieval regime.
            relevance = h.get("query_score", 0.0)
            quality = h.get("evidence_quality", relevance)
            return 0.75 * relevance + 0.25 * quality

        selected = []
        pool = list(candidates)
        while pool and len(selected) < limit:
            if not selected:
                best = max(pool, key=selection_score)
            else:
                best = max(
                    pool,
                    key=lambda h: eta * selection_score(h)
                    - (1.0 - eta) * max(
                        self._hyperedge_similarity(h, old) for old in selected
                    ),
                )
            selected.append(best)
            pool.remove(best)
        return selected

    def _build_hypergraph_view(self, hyperedges, pair_key, evidence):
        scored = []
        for he in hyperedges:
            score_doc = self._score_hyperedge_for_pair(he, pair_key, evidence)
            scored.append({**he, **score_doc})
        scored.sort(key=lambda h: (
            -h.get("query_score", 0.0),
            h.get("type") != "evidence",
            -h.get("order", 0),
            h.get("hyperedge_id") or "",
        ))

        pool = scored[:self.candidate_pool_size]
        candidate_payload_chars = sum(
            len(json.dumps(h, ensure_ascii=False)) for h in pool
        )
        conflict_pool = [
            h for h in pool
            if h.get("target_conflict") or h.get("type") == "conflict"
        ]
        support_pool = [h for h in pool if h not in conflict_pool]
        support_limit = max(self.max_hyperedges - self.max_conflict_hyperedges, 0)
        selected = self._select_diverse(support_pool, support_limit)

        selected_ids = {h.get("hyperedge_id") for h in selected}
        direct_conflicts = [h for h in conflict_pool if h.get("target_conflict")]
        other_conflicts = [h for h in conflict_pool if not h.get("target_conflict")]
        conflicts = [
            h for h in direct_conflicts + other_conflicts
            if h.get("hyperedge_id") not in selected_ids
        ][:self.max_conflict_hyperedges]
        selected.extend(conflicts)
        selected_ids = {h.get("hyperedge_id") for h in selected}

        if len(selected) < self.max_hyperedges:
            rest = [h for h in pool if h.get("hyperedge_id") not in selected_ids]
            selected.extend(
                self._select_diverse(rest, self.max_hyperedges - len(selected))
            )

        selected.sort(key=lambda h: (
            h.get("type") != "evidence",
            -(0.75 * h.get("query_score", 0.0) +
              0.25 * h.get("evidence_quality", h.get("query_score", 0.0))),
            -h.get("order", 0),
            h.get("hyperedge_id") or "",
        ))
        selected_payload_chars = sum(
            len(json.dumps(h, ensure_ascii=False)) for h in selected
        )
        view_counts = Counter()
        for edge in selected:
            if edge.get("direct_match"):
                view_counts["direct_pair"] += 1
            elif edge.get("shared_persons"):
                view_counts["shared_person_context"] += 1
            if edge.get("order", 0) >= 3:
                view_counts["higher_order"] += 1
            if edge.get("type") == "conflict" or edge.get("target_conflict"):
                view_counts["conflict"] += 1
        return {
            "mode": "pair_centric_sparse_view",
            "candidate_count": len(scored),
            "pool_size": len(pool),
            "selected_count": len(selected),
            "candidate_payload_chars": candidate_payload_chars,
            "selected_payload_chars": selected_payload_chars,
            "payload_compression_ratio": round(
                selected_payload_chars / candidate_payload_chars, 4
            ) if candidate_payload_chars else 0.0,
            "max_hyperedges": self.max_hyperedges,
            "max_conflict_hyperedges": self.max_conflict_hyperedges,
            "selection": (
                "query score + diversity-aware support selection "
                "+ capped conflict evidence"
            ),
            "selected_hyperedge_ids": [
                h.get("hyperedge_id") for h in selected
            ],
            "selected_hyperedges": selected,
            "independent_views": dict(view_counts),
            "view_coverage": {
                "has_direct_pair": bool(view_counts["direct_pair"]),
                "has_context": bool(view_counts["shared_person_context"]),
                "has_higher_order": bool(view_counts["higher_order"]),
                "has_conflict": bool(view_counts["conflict"]),
            },
        }

    def fetch(self, album, p1, p2):
        album, p1, p2 = str(album), str(p1), str(p2)
        pair_key = tuple(sorted((p1, p2)))
        evidence = self.store.get_pair_evidence(album, p1, p2)
        album_pairs = self._album_pairs(album)
        hyperedges = []
        for he in self._hyperedges_of(album):
            if not self._hyperedge_matches(he, pair_key):
                continue
            pair_ev = next(
                (x for x in he.get("pair_evidence", [])
                 if tuple(sorted(x.get("pair", []))) == pair_key),
                None,
            )
            direct_match = tuple(pair_key) in {
                tuple(sorted(str(y) for y in x)) for x in he.get("shared_pairs", [])
            }
            view_type = ("direct_pair" if direct_match else
                         ("higher_order_context" if int(he.get("order", 0)) >= 3 else "shared_person_context"))
            hyperedges.append({
                "hyperedge_id": he.get("hyperedge_id"),
                "type": he.get("type"),
                "photos": he.get("photos", []),
                "order": he.get("order", len(he.get("photos", []))),
                "core_persons": he.get("core_persons", []),
                "shared_persons": he.get("shared_persons", []),
                "weight": he.get("weight", he.get("group_score", 0.0)),
                "group_score": he.get("group_score", 0.0),
                "evidence_coherence": he.get("evidence_coherence", 0.0),
                "conflict_rate": he.get("conflict_rate", 0.0),
                "conflict_pairs": he.get("conflict_pairs", []),
                "shared_pairs": he.get("shared_pairs", []),
                "target_evidence": pair_ev,
                "view_type": view_type,
            })
            hyperedges[-1]["source_signature"] = self._source_signature(hyperedges[-1])
        hyperedges.sort(key=lambda h: (
            h["type"] != "evidence", -h["order"], -h["group_score"]
        ))
        hypergraph_view = self._build_hypergraph_view(hyperedges, pair_key, evidence)
        hyperedges = hypergraph_view["selected_hyperedges"]
        triangles = []
        rule_hits = []
        neg_hits = []
        for t in self._triangles_of(album):
            persons = t["persons"]
            if p1 not in persons or p2 not in persons:
                continue
            triangles.append(t)
            third = [x for x in persons if x not in (p1, p2)][0]
            # 链上两条邻边关系：third-p1 与 third-p2
            r = t["relations"]
            edges = {tuple(sorted((persons[i], persons[j]))): v
                     for (i, j), v in zip(((0, 1), (1, 2), (0, 2)),
                                          (r["ab"], r["bc"], r["ac"]))}
            confs = {tuple(sorted((persons[i], persons[j]))): v
                     for (i, j), v in zip(((0, 1), (1, 2), (0, 2)),
                                          (t["confs"]["ab"], t["confs"]["bc"], t["confs"]["ac"]))}
            e1 = edges.get(tuple(sorted((third, p1))))
            e2 = edges.get(tuple(sorted((third, p2))))
            if e1 is None or e2 is None:
                continue
            key = tuple(sorted((e1, e2)))
            rule = self.rule_index.get(key)
            if rule:
                w = rule["confidence"] * confs.get(tuple(sorted((third, p1))), 0.5) \
                    * confs.get(tuple(sorted((third, p2))), 0.5)
                rule_hits.append({"head": STR_TO_LABEL_PIPA[rule["head"]],
                                  "head_name": rule["head"], "weight": round(w, 4),
                                  "rule_conf": rule["confidence"],
                                  "support": rule["support"], "third": third})
            # 负约束：链上三边关系组合是否命中异常模式
            trio = [r["ab"], r["bc"], r["ac"]]
            for pat, sup in self.neg_patterns:
                for rot in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                    if [trio[rot[0]], trio[rot[1]], trio[rot[2]]] == pat:
                        neg_hits.append({"pattern": [LABEL_TO_STR_PIPA[x] for x in pat],
                                         "support": sup, "third": third})

        related_pairs = []
        background_pairs = []
        for other_pk, other_ev in album_pairs:
            if other_pk == pair_key:
                continue
            shared = [x for x in pair_key if x in other_pk]
            rec = {
                "pair": list(other_pk),
                "pred": other_ev.get("pred"),
                "pred_name": LABEL_TO_STR_PIPA.get(other_ev.get("pred"), str(other_ev.get("pred"))),
                "cross_conf": other_ev.get("cross_conf", 0.0),
                "consistency": other_ev.get("consistency", 0.0),
                "n_photos": other_ev.get("n_photos", 0),
                "flags": other_ev.get("flags", []),
                "shared_persons": shared,
            }
            if shared:
                related_pairs.append(rec)
            else:
                background_pairs.append(rec)
        related_pairs.sort(key=lambda d: (-d["cross_conf"], -d["consistency"], d["pair"]))
        background_pairs.sort(key=lambda d: (-d["cross_conf"], -d["consistency"], d["pair"]))

        # Supplemental context view for low-GoH-coverage pairs.  It is kept
        # separate from the base distribution and only uses already observed
        # candidate labels; strict confidence gates limit leakage and noise.
        candidate_labels = set(int(x) for x in ((evidence or {}).get("distribution") or {}))
        context_evidence = []
        seen_context = set()
        for rec in related_pairs:
            pred = rec.get("pred")
            if pred is None or int(pred) not in candidate_labels:
                continue
            if float(rec.get("cross_conf", 0.0)) < 0.25 or float(rec.get("consistency", 0.0)) < 0.50:
                continue
            person = tuple(sorted(str(x) for x in rec.get("shared_persons", [])))
            if not person or person in seen_context:
                continue
            seen_context.add(person)
            context_evidence.append({
                "source_pair": rec["pair"], "shared_persons": list(person),
                "distribution": {str(int(pred)): 1.0},
                "quality": round(min(1.0, float(rec["cross_conf"]) * float(rec["consistency"])), 4),
                "view_type": "shared_person_context",
            })
            if len(context_evidence) >= 3:
                break

        conflicts = self._conflict_doc()
        pair_inconsistent = [x for x in conflicts.get("inconsistent_pairs", [])
                             if x.get("album") == album
                             and tuple(sorted(x.get("pair", []))) == pair_key]
        pair_negative = [x for x in conflicts.get("negative_violations", [])
                         if x.get("album") == album
                         and set(x.get("persons", [])) >= set(pair_key)]
        return {"album": album, "pair": pair_key, "evidence": evidence,
                "triangles": triangles, "rule_hits": rule_hits, "neg_hits": neg_hits,
                "hyperedges": hyperedges, "hypergraph_view": hypergraph_view,
                "evidence_context": {
                    "related_pairs": related_pairs[:4],
                    "background_pairs": background_pairs[:2],
                    "context_evidence": context_evidence,
                    "context_coverage": bool(context_evidence),
                    "pair_conflicts": pair_inconsistent,
                    "pair_negative_violations": pair_negative,
                }}
