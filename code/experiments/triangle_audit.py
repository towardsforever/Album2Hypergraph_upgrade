"""Audit triangle coverage, rule stability and directionality.

This is an analysis-only tool. It does not change the main MLLM -> GoH path.
It reports explicit denominators for triangle coverage and estimates rule
stability over album-level bootstrap splits. Directed relation labels are
flagged because the current pair canonicalization cannot recover their role
orientation from a sorted pair key.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "Album2Hypergraph_v2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA
from models.rule_miner import album_pair_relations, mine_triangles, build_rule_tables
from pipa_common import load_edges


# These labels encode roles, not merely an unordered relation.
DIRECTED = {
    0: "father-child", 1: "mother-child", 2: "grandpa-grandchild",
    3: "grandma-grandchild", 8: "presenter-audience",
    9: "teacher-student", 10: "trainer-trainee", 11: "leader-subordinate",
}


def _album_stats(rel):
    edges = set(rel)
    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    n_nodes = len(adj)
    n_wedges = sum(len(nbrs) * (len(nbrs) - 1) // 2 for nbrs in adj.values())
    tri_nodes = set()
    tri_edges = set()
    n_tri = 0
    directed_tri = 0
    for a, b, c in combinations(sorted(adj), 3):
        if b not in adj[a] or c not in adj[a] or c not in adj[b]:
            continue
        n_tri += 1
        tri_nodes.update((a, b, c))
        local_edges = {
            tuple(sorted((a, b))), tuple(sorted((a, c))), tuple(sorted((b, c)))
        }
        tri_edges.update(local_edges)
        if any(rel[e] in DIRECTED for e in local_edges if e in rel):
            directed_tri += 1
    return {
        "nodes": n_nodes,
        "edges": len(edges),
        "connected_wedges": n_wedges,
        "closed_triangles": n_tri,
        "triangle_edge_coverage": len(tri_edges) / len(edges) if edges else 0.0,
        "triangle_node_coverage": len(tri_nodes) / n_nodes if n_nodes else 0.0,
        "closure_rate": n_tri / n_wedges if n_wedges else 0.0,
        "directed_triangle_fraction": directed_tri / n_tri if n_tri else 0.0,
    }


def _selected_rule_keys(rel, min_support=20, min_confidence=0.5):
    pattern, _ = mine_triangles(rel)
    rules, body_total = build_rule_tables(pattern)
    keys = set()
    for body, candidates in rules.items():
        if not candidates:
            continue
        top = candidates[0]
        if top["support"] >= min_support and top["confidence"] >= min_confidence:
            keys.add((tuple(sorted(body)), top["head_id"]))
    return keys, pattern


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def audit(album_rels, seed=42, repeats=10):
    per_album = {str(a): _album_stats(r) for a, r in album_rels.items()}
    totals = Counter()
    for s in per_album.values():
        for k in ("nodes", "edges", "connected_wedges", "closed_triangles"):
            totals[k] += s[k]
    totals["closure_rate"] = totals["closed_triangles"] / totals["connected_wedges"] if totals["connected_wedges"] else 0.0
    totals["triangle_edge_coverage"] = sum(s["triangle_edge_coverage"] * s["edges"] for s in per_album.values()) / max(1, totals["edges"])
    totals["triangle_node_coverage"] = sum(s["triangle_node_coverage"] * s["nodes"] for s in per_album.values()) / max(1, totals["nodes"])
    totals["directed_triangle_fraction"] = (
        sum(s["directed_triangle_fraction"] * s["closed_triangles"] for s in per_album.values())
        / max(1, totals["closed_triangles"])
    )

    ids = sorted(album_rels)
    rng = random.Random(seed)
    rule_sets = []
    for i in range(repeats):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        rel = {aid: album_rels[aid] for aid in sample}
        keys, _ = _selected_rule_keys(rel)
        rule_sets.append(keys)
    pairwise = [_jaccard(rule_sets[i], rule_sets[j]) for i in range(len(rule_sets)) for j in range(i + 1, len(rule_sets))]
    freq = Counter(k for s in rule_sets for k in s)
    stable = [k for k, n in freq.items() if n / repeats >= 0.8]
    directed_rules = [k for k in stable if k[0][0] in DIRECTED or k[0][1] in DIRECTED or k[1] in DIRECTED]
    return {
        "n_albums": len(ids),
        "aggregate": dict(totals),
        "per_album": per_album,
        "rule_stability": {
            "repeats": repeats,
            "mean_pairwise_jaccard": sum(pairwise) / len(pairwise) if pairwise else 1.0,
            "min_pairwise_jaccard": min(pairwise) if pairwise else 1.0,
            "mean_rules_per_repeat": sum(map(len, rule_sets)) / repeats,
            "stable_rule_count_at_80pct": len(stable),
            "stable_directed_rule_count": len(directed_rules),
            "stable_directed_rules": [
                {"body": [LABEL_TO_STR_PIPA[x] for x in k[0]], "head": LABEL_TO_STR_PIPA[k[1]]}
                for k in directed_rules
            ],
        },
        "interpretation": {
            "coverage_denominators": {
                "closure_rate": "closed triangles / connected wedges",
                "triangle_edge_coverage": "edges in >=1 closed triangle / all relation edges",
                "triangle_node_coverage": "nodes in >=1 closed triangle / all graph nodes",
            },
            "directionality_warning": "sorted pair keys erase role orientation; directed labels are audit-only until person-role orientation is represented",
        },
    }


def main():
    out = settings.ensure_outputs("phase10")
    rels = album_pair_relations(load_edges())
    report = audit(rels)
    with open(out / "triangle_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    agg = report["aggregate"]
    stab = report["rule_stability"]
    md = [
        "# Triangle audit",
        "",
        f"- Albums: {report['n_albums']}",
        f"- Closed triangles: {agg['closed_triangles']} / connected wedges: {agg['connected_wedges']}",
        f"- Closure rate: {agg['closure_rate']:.4f}",
        f"- Triangle-edge coverage: {agg['triangle_edge_coverage']:.4f}",
        f"- Triangle-node coverage: {agg['triangle_node_coverage']:.4f}",
        f"- Directed-label triangle fraction: {agg['directed_triangle_fraction']:.4f}",
        f"- Bootstrap rule-set Jaccard: mean {stab['mean_pairwise_jaccard']:.4f}, min {stab['min_pairwise_jaccard']:.4f}",
        f"- Stable rules (>=80% repeats): {stab['stable_rule_count_at_80pct']}; directed among them: {stab['stable_directed_rule_count']}",
        "",
        "The audit is analysis-only. It does not change the main inference path.",
    ]
    (out / "triangle_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return report


if __name__ == "__main__":
    main()
