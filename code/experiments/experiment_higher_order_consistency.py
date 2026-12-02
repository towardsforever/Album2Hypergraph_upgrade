"""Initial higher-order evidence correction probe.

Extends the existing closed-triangle correction with query-centred 3-hop
paths (four distinct people). Rules are mined from training albums only,
selected on validation albums and applied only when the predicted head is in
the target candidate set and the hypergraph margin is small. The main path is
unchanged; this script writes an isolated phase10 artifact.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
for p in (ROOT, ROOT / "Album2Hypergraph_v2", EXP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import settings
from l0_pipeline import load_test_edges
import experiment_candidate_hypergraph_selective as selective
import experiment_candidate_hypergraph_rule_correction as correction

# Relation labels retain their original semantic direction in this experiment,
# following the paper's task definition. Directionality is therefore not used
# as a filtering criterion in the constraint probe.


def _index(rows):
    by_album = defaultdict(dict)
    for (album, pair), row in rows.items():
        by_album[album][tuple(pair)] = row
    return by_album


def _path_key(seq):
    seq = tuple(int(x) for x in seq)
    # Preserve traversal order. The pair graph is undirected for discovery,
    # but relation composition is ordered; reversing the typed body would
    # merge distinct rules and hide a directionality assumption.
    return seq


def _paths_for_target(graph, target, max_len=3):
    """Yield (body relation sequence, intermediate nodes) for simple paths."""
    u, v = target
    adj = defaultdict(list)
    for a, b in graph:
        adj[a].append(b)
        adj[b].append(a)
    paths = []

    def walk(node, seen, rels, nodes):
        if len(rels) >= max_len:
            return
        for nxt in adj[node]:
            if nxt in seen or nxt == v and len(rels) + 1 < 2:
                continue
            edge = tuple(sorted((node, nxt)))
            row = graph_rows.get(edge)
            if row is None or row.get("hyper_pred") is None:
                continue
            new_rels = rels + [row["hyper_pred"]]
            new_nodes = nodes + [nxt]
            if nxt == v and len(new_rels) in (2, 3):
                paths.append((_path_key(new_rels), tuple(new_nodes[1:-1])))
            elif len(new_rels) < max_len:
                walk(nxt, seen | {nxt}, new_rels, new_nodes)

    # graph_rows is injected by _collect_paths to avoid copying the index.
    walk(u, {u}, [], [u])
    return paths


def _collect_paths(rows, max_len=3):
    global graph_rows
    out = defaultdict(list)
    by_album = _index(rows)
    for album, pairs in by_album.items():
        graph_rows = pairs
        graph = list(pairs)
        for target in graph:
            for body, mids in _paths_for_target(graph, target, max_len=max_len):
                out[(album, target)].append((body, mids))
    return out


def _mine_rules(rows, max_len=3, min_support=10, min_conf=0.55):
    paths = _collect_paths(rows, max_len=max_len)
    pattern = Counter()
    body_total = Counter()
    head_total = Counter()
    for (album, target), instances in paths.items():
        target_pred = rows[(album, target)].get("hyper_pred")
        if target_pred is None:
            continue
        for body, _ in instances:
            pattern[(body, int(target_pred))] += 1
            body_total[body] += 1
            head_total[int(target_pred)] += 1
    grand = sum(head_total.values()) or 1
    rules = {}
    for (body, head), support in pattern.items():
        conf = support / body_total[body]
        if support < min_support or conf < min_conf:
            continue
        old = rules.get(body)
        if old is None or (conf, support) > (old["confidence"], old["support"]):
            rules[body] = {
                "body": list(body), "head": head, "support": support,
                "confidence": round(conf, 4),
                "lift": round(conf / (head_total[head] / grand), 4),
            }
    return rules, paths


def _bootstrap_filter(rows, repeats=20, min_frequency=0.8, seed=42):
    """Retain rules that recur in >= min_frequency album bootstraps."""
    by_album = defaultdict(dict)
    for key, row in rows.items():
        by_album[key[0]][key] = row
    albums = sorted(by_album)
    rng = __import__("random").Random(seed)
    counts = Counter()
    for _ in range(repeats):
        sample = [albums[rng.randrange(len(albums))] for _ in albums]
        sampled = {}
        for aid in sample:
            sampled.update(by_album[aid])
        rules, _ = _mine_rules(sampled, max_len=3)
        counts.update(rules.keys())
    stable = {k for k, n in counts.items() if n / repeats >= min_frequency}
    return stable, {str(k): counts[k] / repeats for k in counts}


def _rule_hits(rows, rules, max_len=3):
    paths = _collect_paths(rows, max_len=max_len)
    hits = {}
    for key, row in rows.items():
        candidates = set(row.get("candidate_labels") or [])
        found = []
        seen_branches = set()
        for body, mids in paths.get(key, []):
            rule = rules.get(body)
            if rule is None or rule["head"] not in candidates:
                continue
            # The first probe deliberately uses a conservative path prior.
            # Edge-level confidence is not reconstructed from sorted pair keys
            # here because that would be invalid for directed relations.
            path_reliability = 0.5 ** max(0, len(body) - 1)
            weight = float(rule["confidence"]) * path_reliability
            # A branch is identified by its intermediate nodes and typed body;
            # duplicate traversals must not be counted as independent evidence.
            branch_id = (tuple(mids), tuple(body), int(rule["head"]))
            if branch_id in seen_branches:
                continue
            seen_branches.add(branch_id)
            found.append({"body": rule["body"], "head": rule["head"],
                          "support": rule["support"], "rule_confidence": rule["confidence"],
                          "weight": round(weight, 6), "order": len(body) + 1,
                          "branch_nodes": list(mids)})
        hits[key] = found
    return hits


def _attach(rows, hits):
    return {k: {**r, "rule_hits": hits.get(k, []),
                "rule_strength": sum(float(h["weight"]) for h in hits.get(k, []))}
            for k, r in rows.items()}


def _add_evidence_sources(rows, gamma):
    """Blend the unweighted album distribution into the GoH distribution."""
    out = {}
    for key, row in rows.items():
        scores = {int(k): float(v) for k, v in (row.get("hyper_scores") or {}).items()}
        for label, value in (row.get("base_scores") or {}).items():
            label = int(label)
            scores[label] = scores.get(label, 0.0) + gamma * float(value)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else (ranked[0][1] if ranked else 0.0)
        out[key] = {**row, "hyper_scores": scores, "hyper_margin": margin,
                    "hyper_pred": ranked[0][0] if ranked else None}
    return out


def main():
    graphs = selective.ch.load_photo_graphs()
    data = selective.ch._build_nodes(graphs, mode="top3")
    data["_index"] = selective.ch._prepare_index(data)
    pair_records = selective.ch._records_by_pair(graphs)
    splits = selective.ch._load_splits()
    sets = {k: set(splits[k]) for k in ("train", "val", "test")}
    raw_pairs = {k: load_test_edges(v) for k, v in sets.items()}
    rows = {}
    for name in ("train", "val", "test"):
        rho = selective.ch._node_reliability_map(None, data, "hypergraph", sets[name]) if False else {}
        # Refit the same reliability model used by the existing correction probe.
    x_train, y_train, _ = selective.ch._feature_matrix(data, "hypergraph", sets["train"])
    x_val, y_val, _ = selective.ch._feature_matrix(data, "hypergraph", sets["val"])
    clf, _, _ = selective.ch._fit_reliability(x_train, y_train, x_val, y_val)
    for name in ("train", "val", "test"):
        rho = selective.ch._node_reliability_map(clf, data, "hypergraph", sets[name])
        rows.update({(name, k): v for k, v in []})
        traced = selective._pair_trace(data, rho, pair_records, raw_pairs[name], mode="top3")
        if name == "train": train_rows = traced
        elif name == "val": val_rows = traced
        else: test_rows = traced

    raw_rules, train_paths = _mine_rules(train_rows, max_len=3)
    stable_keys, stability = _bootstrap_filter(train_rows, repeats=20, min_frequency=0.8)
    rules = {k: v for k, v in raw_rules.items() if k in stable_keys}
    val_ho = _attach(val_rows, _rule_hits(val_rows, rules, max_len=3))
    test_ho = _attach(test_rows, _rule_hits(test_rows, rules, max_len=3))
    catalog = []
    for gamma in (0.0, 0.03, 0.06, 0.10, 0.20, 0.40):
        val_source = _add_evidence_sources(val_ho, gamma)
        for beta in (0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.00):
            for margin in (0.05, 0.10, 0.20, 0.30, 0.50, 1.00):
                for min_hits in (1, 2, 3):
                    for min_strength in (0.05, 0.10, 0.20, 0.40):
                        cfg = {"beta": beta, "margin_limit": margin,
                               "min_hits": min_hits, "min_strength": min_strength,
                               "gamma": gamma}
                        ev = correction._evaluate_config(val_source, {k: v for k, v in cfg.items() if k != "gamma"})
                        catalog.append({"config": cfg, "accuracy": ev["accuracy"], "coverage": ev["coverage"], "shift": ev["shift"]})
    selected = max(catalog, key=lambda x: (x["accuracy"], x["shift"]["attempt_precision"]))
    test_source = _add_evidence_sources(test_ho, selected["config"].get("gamma", 0.0))
    test_eval = correction._evaluate_config(test_source, {k: v for k, v in selected["config"].items() if k != "gamma"})
    # Error-coverage audit: an optimistic upper bound if an oracle could pick
    # the correct label from any fired higher-order rule.
    base_wrong = rule_hit_wrong = oracle_fixable = 0
    for row in test_source.values():
        gt_values = row.get("gt") or []
        if not gt_values:
            continue
        gt = gt_values[0]
        wrong = row.get("hyper_pred") != gt
        if wrong:
            base_wrong += 1
            if row.get("rule_hits"):
                rule_hit_wrong += 1
                if any(int(h.get("head")) == int(gt) for h in row.get("rule_hits", [])):
                    oracle_fixable += 1
    train_order_counts = Counter(len(p["body"]) for p in rules.values())
    test_base = correction._accuracy(test_source, "hyper_pred")
    test_paths = _collect_paths(test_rows, max_len=3)
    path_targets = sum(bool(v) for v in test_paths.values())
    rule_hit_targets = sum(bool(r.get("rule_hits")) for r in test_ho.values())
    order_counts = Counter()
    for vals in test_paths.values():
        for body, _ in vals:
            order_counts[len(body)] += 1
    summary = {
        "protocol": "train-album mined, validation selected, test frozen",
        "structure_name": "GoH (Graph-of-Hypergraph) evidence memory",
        "rules": {"n_raw_rules": len(raw_rules), "n_rules": len(rules),
                  "order_hist": dict(train_order_counts), "rules": list(rules.values()),
                  "bootstrap_repeats": 20, "min_frequency": 0.8,
                  "stable_rule_frequency": {str(k): stability.get(str(k), 0.0) for k in stable_keys},
                  "direction_policy": "relation labels are used as defined by the paper; no direction filter"},
        "selected_config": selected,
        "evidence_sources": {
            "path_rules": True,
            "album_distribution": True,
            "goh_reliability_distribution": True,
            "album_blend_gamma_grid": [0.0, 0.03, 0.06, 0.10, 0.20, 0.40],
            "selected_gamma": selected["config"].get("gamma", 0.0),
        },
        "test": {k: v for k, v in test_eval.items() if k != "rows"},
        "test_base_hypergraph": test_base,
        "test_path_coverage": {
            "target_pairs": len(test_rows),
            "pairs_with_any_path": path_targets,
            "pair_rate": path_targets / len(test_rows) if test_rows else 0.0,
            "pairs_with_mined_rule_hit": rule_hit_targets,
            "rule_hit_pair_rate": rule_hit_targets / len(test_rows) if test_rows else 0.0,
            "path_order_hist": dict(order_counts),
        },
        "error_coverage_audit": {
            "base_wrong_edges": base_wrong,
            "wrong_edges_with_rule_hit": rule_hit_wrong,
            "oracle_fixable_wrong_edges": oracle_fixable,
            "oracle_upper_bound_accuracy": (
                100.0 * (test_base["correct"] + oracle_fixable) / test_base["total"]
                if test_base["total"] else 0.0
            ),
            "oracle_max_delta_pt": (
                100.0 * oracle_fixable / test_base["total"]
                if test_base["total"] else 0.0
            ),
        },
        "path_instances_train": sum(len(v) for v in train_paths.values()),
    }
    out = settings.ensure_outputs("phase10")
    (out / "higher_order_consistency.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
