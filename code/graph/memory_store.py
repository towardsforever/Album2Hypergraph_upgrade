"""Phase 3：超图结构记忆（v4 S2 层）。

落库四类记录（outputs/phase3/memory/）：
  edge_evidence.jsonl   每 pair 的跨照片聚合证据（分布/一致性/标记）
  triangle_index.json   相册内闭包三角链（供 Logic Agent）
  conflict_index.json   跨图不一致 pair + 负约束违反（供 Consistency/Logic Agent）
  rules_snapshot.yaml   规则库快照（config/logic_rules.yaml 的随产线副本）
查询接口供 Phase 4 Retrieval 层使用。
"""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from graph.evidence_filter import aggregate_pair


class MemoryStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._evidence = {}

    # ---------- 构建 ----------
    def build(self, graphs, dual_by_album, rules_doc, evidence_mode="top3",
              aggregation_source="album", topology_beta=0.0):
        pair_records = defaultdict(list)          # (album, pk) -> [photo record]
        for aid, photos in graphs.items():
            for pid, pdata in photos.items():
                for pk, rec in pdata["pairs"].items():
                    pair_records[(aid, pk)].append(dict(rec, photo=pid))

        hyperedge_index = {}
        if aggregation_source == "hypergraph":
            from graph.hypergraph_builder import build_pair_hyperedge_index
            hyperedge_index = {
                aid: build_pair_hyperedge_index(dual)
                for aid, dual in dual_by_album.items()
            }

        n_ev = 0
        n_topology_pairs = 0
        n_topology_uses = 0
        pair_pred = {}                            # (album, pk) -> (pred_label, cross_conf)
        with open(self.root / "edge_evidence.jsonl", "w", encoding="utf-8") as f:
            for (aid, pk), recs in sorted(pair_records.items()):
                if aggregation_source == "hypergraph":
                    from graph.hypergraph_builder import aggregate_pair_with_hypergraph
                    incident = hyperedge_index.get(aid, {}).get(pk, [])
                    agg = aggregate_pair_with_hypergraph(
                        recs, pk, incident, mode=evidence_mode,
                        topology_beta=topology_beta,
                    )
                else:
                    agg = aggregate_pair(recs, mode=evidence_mode)
                if agg is None:
                    continue
                if agg.get("n_topology_structures", 0) > 0:
                    n_topology_pairs += 1
                    n_topology_uses += int(agg.get("n_topology_structures", 0))
                text_reasons = []
                for r in recs:
                    for reason in r.get("reasons") or []:
                        reason = (reason or "").strip()
                        if reason and reason not in text_reasons:
                            text_reasons.append(reason)
                        if len(text_reasons) >= 3:
                            break
                    if len(text_reasons) >= 3:
                        break
                pair_pred[(aid, pk)] = (agg["pred"], agg["cross_conf"])
                f.write(json.dumps({
                    "album": aid, "pair": list(pk),
                    "photos": [r["photo"] for r in recs], **agg,
                    "text_reasons": text_reasons,
                }, ensure_ascii=False) + "\n")
                n_ev += 1

        triangles = self._build_triangles(graphs, pair_pred)
        conflicts = self._build_conflicts(pair_records, pair_pred, rules_doc, triangles)

        with open(self.root / "triangle_index.json", "w", encoding="utf-8") as f:
            json.dump(triangles, f, ensure_ascii=False)
        with open(self.root / "conflict_index.json", "w", encoding="utf-8") as f:
            json.dump(conflicts, f, ensure_ascii=False)
        with open(self.root / "rules_snapshot.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(rules_doc, f, allow_unicode=True, sort_keys=False)

        # Persist the actual multi-node hyperedges separately from pair-level
        # evidence. This makes the higher-order incidence queryable downstream.
        hyperedges = {}
        evidence_orders = Counter()
        conflict_orders = Counter()
        for aid, dual in sorted(dual_by_album.items()):
            evidence = []
            for idx, he in enumerate(dual.get("evidence", [])):
                item = dict(he)
                item["album"] = str(aid)
                item["hyperedge_id"] = f"{aid}:e:{idx}"
                evidence.append(item)
                evidence_orders[item.get("order", len(item.get("photos", [])))] += 1
            conflict_docs = []
            for idx, he in enumerate(dual.get("conflict", [])):
                item = dict(he)
                item["album"] = str(aid)
                item["hyperedge_id"] = f"{aid}:c:{idx}"
                conflict_docs.append(item)
                conflict_orders[item.get("order", len(item.get("photos", [])))] += 1
            hyperedges[str(aid)] = {"evidence": evidence, "conflict": conflict_docs}
        with open(self.root / "hyperedge_index.json", "w", encoding="utf-8") as f:
            json.dump(hyperedges, f, ensure_ascii=False)

        n_dual_e = sum(evidence_orders.values())
        n_dual_c = sum(conflict_orders.values())
        meta = {"edge_evidence": n_ev, "triangles": sum(len(v) for v in triangles.values()),
                "conflict_pairs": len(conflicts["inconsistent_pairs"]),
                "negative_violations": len(conflicts["negative_violations"]),
                "dual_evidence_hyperedges": n_dual_e, "dual_conflict_hyperedges": n_dual_c,
                "evidence_mode": evidence_mode,
                "aggregation_source": aggregation_source,
                "topology_beta": round(float(topology_beta), 4),
                "pairs_with_topology": n_topology_pairs,
                "topology_structure_uses": n_topology_uses,
                "higher_order_evidence_hyperedges": sum(
                    v for k, v in evidence_orders.items() if int(k) >= 3
                ),
                "higher_order_conflict_hyperedges": sum(
                    v for k, v in conflict_orders.items() if int(k) >= 3
                ),
                "evidence_order_hist": {str(k): v for k, v in sorted(evidence_orders.items())},
                "conflict_order_hist": {str(k): v for k, v in sorted(conflict_orders.items())},
                "max_evidence_order": max(evidence_orders, default=0),
                "min_evidence_order": min(evidence_orders, default=0),
                "rules": len(rules_doc.get("transitivity_rules", []))}
        with open(self.root / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return meta

    def _build_triangles(self, graphs, pair_pred):
        index = {}
        for aid in graphs.keys():
            # 本相册内的 pair 邻接
            adj = defaultdict(set)
            for (al, pk) in pair_pred.keys():
                if al != aid:
                    continue
                adj[pk[0]].add(pk[1])
                adj[pk[1]].add(pk[0])
            tris = []
            for a, b, c in combinations(sorted(adj.keys()), 3):
                if b in adj[a] and c in adj[a] and c in adj[b]:
                    def rel(x, y):
                        return pair_pred[(aid, tuple(sorted((x, y))))]
                    r_ab, r_bc, r_ac = rel(a, b), rel(b, c), rel(a, c)
                    tris.append({"persons": [a, b, c],
                                 "relations": {"ab": r_ab[0], "bc": r_bc[0], "ac": r_ac[0]},
                                 "confs": {"ab": r_ab[1], "bc": r_bc[1], "ac": r_ac[1]}})
            if tris:
                index[aid] = tris
        return index

    def _build_conflicts(self, pair_records, pair_pred, rules_doc, triangles):
        inconsistent = []
        for (aid, pk), recs in sorted(pair_records.items()):
            if len(recs) < 2:
                continue
            top1 = {r["rel"] for r in recs if r.get("mappable")}
            if len(top1) > 1:
                inconsistent.append({"album": aid, "pair": list(pk),
                                     "relations": sorted(top1),
                                     "n_photos": len(recs)})
        # 负约束违反：三角链关系组合命中 negative_rules 任一旋转
        neg_patterns = []
        for rule in rules_doc.get("negative_rules", []):
            from config.label_maps import STR_TO_LABEL_PIPA
            pat = [STR_TO_LABEL_PIPA.get(x) for x in rule["pattern"]]
            if None not in pat:
                neg_patterns.append((pat, rule["support"]))
        violations = []
        for aid, tris in triangles.items():
            for t in tris:
                r = t["relations"]
                for (p1, p2, p3), sup in neg_patterns:
                    for rot in ((r["ab"], r["bc"], r["ac"]), (r["bc"], r["ac"], r["ab"]),
                                (r["ac"], r["ab"], r["bc"])):
                        if list(rot) == [p1, p2, p3]:
                            violations.append({"album": aid, "persons": t["persons"],
                                               "pattern": [p1, p2, p3], "support": sup})
        return {"inconsistent_pairs": inconsistent, "negative_violations": violations}

    # ---------- 查询 ----------
    def _lazy_load(self):
        if not self._evidence:
            with open(self.root / "edge_evidence.jsonl", encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    self._evidence[(d["album"], tuple(d["pair"]))] = d

    def get_pair_evidence(self, album, p1, p2):
        self._lazy_load()
        return self._evidence.get((album, tuple(sorted((str(p1), str(p2))))))

    def iter_album_evidence(self, album):
        """Yield (pair_key, evidence_dict) for one album."""
        self._lazy_load()
        album = str(album)
        for (aid, pk), ev in self._evidence.items():
            if aid == album:
                yield pk, ev

    def get_triangles(self, album):
        with open(self.root / "triangle_index.json", encoding="utf-8") as f:
            return json.load(f).get(album, [])

    def get_conflicts(self):
        with open(self.root / "conflict_index.json", encoding="utf-8") as f:
            return json.load(f)

    def get_hyperedges(self, album, edge_type=None):
        """Return genuine multi-photo hyperedges for one album."""
        path = self.root / "hyperedge_index.json"
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        album_doc = doc.get(str(album), {})
        if edge_type is None:
            return list(album_doc.get("evidence", [])) + list(album_doc.get("conflict", []))
        return list(album_doc.get(edge_type, []))

    def get_rules(self):
        with open(self.root / "rules_snapshot.yaml", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def stats(self):
        with open(self.root / "meta.json", encoding="utf-8") as f:
            return json.load(f)
