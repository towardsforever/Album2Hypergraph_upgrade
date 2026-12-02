"""Diagnose train-to-test transfer of GoH cycle composition rules."""
from __future__ import annotations
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]
from config import settings
from models import cycle_hyperedge_constraint as chc
import experiment_related_pair_consensus as rpc


def _body_observations(rows, paths):
    counts = Counter(); targets = defaultdict(Counter); albums = defaultdict(set)
    for key, row in rows.items():
        head = chc._majority(row.get("gt"))
        seen = set()
        for path in paths.get(key, []):
            body = tuple(chc._majority(rows[s].get("gt")) for s in path["support_keys"])
            if None in body or body in seen: continue
            seen.add(body); counts[body] += 1; albums[body].add(str(key[0]))
            if head is not None: targets[body][head] += 1
    return counts, targets, albums


def _js(p, q):
    keys = set(p) | set(q); pp = sum(p.values()) or 1; qq = sum(q.values()) or 1
    a = {k: p.get(k, 0) / pp for k in keys}; b = {k: q.get(k, 0) / qq for k in keys}
    return 0.5 * sum(a[k] * math.log((a[k] + 1e-12) / ((a[k] + b[k]) / 2 + 1e-12)) for k in keys) + 0.5 * sum(b[k] * math.log((b[k] + 1e-12) / ((a[k] + b[k]) / 2 + 1e-12)) for k in keys)


def _transfer(rows, paths, rules):
    fired = known = peak_correct = target_in_rule = total = 0
    order = Counter(); family = Counter(); per_rule = defaultdict(lambda: [0, 0])
    for key, row in rows.items():
        gt = chc._majority(row.get("gt")); total += sum(1 for _ in (row.get("gt") or []))
        seen = set()
        for path in paths.get(key, []):
            body = tuple(chc._majority(rows[s].get("gt")) for s in path["support_keys"])
            if None in body or body in seen: continue
            seen.add(body); order[len(body)] += 1
            rule = rules.get(body)
            if rule is None: continue
            known += 1; per_rule[body][0] += 1
            fired += 1
            if gt is not None:
                per_rule[body][1] += int(rule["peak_head"] == gt)
                peak_correct += int(rule["peak_head"] == gt)
                target_in_rule += int(gt in set(rule.get("posterior", {})))
                family[chc.relation_family(rule["peak_head"])] += 1
    return {"path_observations": sum(order.values()), "known_rule_observations": known,
            "known_rule_rate": known / sum(order.values()) if order else 0.0,
            "peak_head_correct": peak_correct, "peak_head_accuracy": peak_correct / known if known else 0.0,
            "target_in_rule_label_space": target_in_rule, "order_hist": dict(order),
            "peak_head_family": dict(family),
            "rules_fired": len(per_rule),
            "per_rule": {str(k): {"fired": v[0], "peak_correct": v[1], "accuracy": v[1] / v[0] if v[0] else 0.0} for k,v in per_rule.items()}}


def main():
    data = rpc._setup()
    paths = {s: chc.enumerate_cycle_paths(data[s], max_hops=3) for s in ("train", "val", "test")}
    rules, prior = chc.mine_composition_rules(data["train"], paths["train"])
    train_counts, train_targets, train_albums = _body_observations(data["train"], paths["train"])
    val_counts, val_targets, val_albums = _body_observations(data["val"], paths["val"])
    test_counts, test_targets, test_albums = _body_observations(data["test"], paths["test"])
    train_head = Counter(); val_head = Counter(); test_head = Counter()
    for c, out in ((train_targets, train_head), (val_targets, val_head), (test_targets, test_head)):
        for body, vals in c.items(): out.update(vals)
    result = {
        "protocol": "train-GT rules; validation/test labels used only for transfer diagnostics",
        "rule_count": len(rules),
        "body_vocab": {"train": len(train_counts), "val": len(val_counts), "test": len(test_counts),
                       "val_unseen_rate": sum(v for b,v in val_counts.items() if b not in train_counts) / (sum(val_counts.values()) or 1),
                       "test_unseen_rate": sum(v for b,v in test_counts.items() if b not in train_counts) / (sum(test_counts.values()) or 1)},
        "body_distribution_js": {"train_val": _js(train_counts, val_counts), "train_test": _js(train_counts, test_counts)},
        "head_distribution_js": {"train_val": _js(train_head, val_head), "train_test": _js(train_head, test_head)},
        "rule_album_support": {"mean": sum(len(v) for v in train_albums.values()) / len(train_albums) if train_albums else 0.0,
                                "median": sorted(map(len, train_albums.values()))[len(train_albums)//2] if train_albums else 0},
        "train_transfer": _transfer(data["train"], paths["train"], rules),
        "val_transfer": _transfer(data["val"], paths["val"], rules),
        "test_transfer": _transfer(data["test"], paths["test"], rules),
    }
    out = settings.ensure_outputs("phase10")
    (out / "rule_transfer_diagnostics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("rule_count", "body_vocab", "body_distribution_js", "head_distribution_js", "train_transfer", "val_transfer", "test_transfer")}, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
