"""Mainline 84.77 robustness rerun.

All variants reuse the frozen GoH -> GoHC construction and the same PIPA test
split. Perturbations are applied only to a copied test evidence package.
"""
from __future__ import annotations
import copy, json, random, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
sys.path[:0] = [str(ROOT), str(ROOT / "Album2Hypergraph_v2"), str(EXP)]

from config import settings
from experiments.experiment_gpcc import _load_cache
from models import cycle_hyperedge_constraint as chc
from models import gohc
import experiment_related_pair_consensus as rpc
from experiment_cycle_related_arbitration_val import _choose

TOTAL = 3598
QUERY_TOTAL = 931
SEED = 20260926
REGISTERED_CLEAN = 84.76931628682601


def _refresh_scores(row):
    scores = {int(k): max(0.0, float(v)) for k, v in (row.get("hyper_scores") or {}).items()}
    labels = [int(x) for x in (row.get("candidate_labels") or [])]
    labels = list(dict.fromkeys(labels))
    if labels:
        scores = {label: scores.get(label, 0.0) for label in labels}
    z = sum(scores.values())
    if z:
        scores = {k: v / z for k, v in scores.items()}
    row["hyper_scores"] = scores
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    row["hyper_pred"] = ranked[0][0] if ranked else None
    row["hyper_top"] = ranked[0][1] if ranked else 0.0
    row["hyper_margin"] = (ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else (ranked[0][1] if ranked else 0.0)
    return row


def _load_data():
    data = rpc._setup()
    splits = json.loads((settings.CONFIG_DIR / "splits.json").read_text(encoding="utf-8"))
    for split in ("train", "test"):
        _, cache = _load_cache(splits[split])
        for key, row in data[split].items():
            view = (cache.get(key) or {}).get("hypergraph_view") or {}
            row["selected_hyperedges"] = copy.deepcopy(view.get("selected_hyperedges") or [])
    return data


def _frozen():
    return json.loads((settings.OUTPUTS_DIR / "phase10" / "cycle_hyperedge_constraint.json").read_text(encoding="utf-8"))


def _predict(rows, train_rows, frozen, structure_rows=None):
    # Train labels/rules remain fixed. Only the copied test evidence package is
    # perturbed, so no threshold or rule is refit per corruption condition.
    train_paths = chc.enumerate_cycle_paths(train_rows, max_hops=3)
    # ``rows`` contains all target queries. ``structure_rows`` controls the
    # pair-incidence structure used to enumerate support paths, allowing a
    # test-time structure deletion without changing the evaluation set.
    test_paths = chc.enumerate_cycle_paths(
        rows if structure_rows is None else structure_rows, max_hops=3)
    rules, prior = chc.mine_composition_rules(train_rows, train_paths)
    profiles = gohc.generate(
        rows, test_paths, rules, prior,
        **frozen["selected"]["profile_config"],
    )
    cycle_rows = chc.rerank(rows, profiles, **frozen["selected"]["rerank_config"])
    related_input = {
        key: {**row,
              "related_consensus": (profiles.get(key, {}).get("related_evidence") or {}).get("scores", {}),
              "related_count": (profiles.get(key, {}).get("related_evidence") or {}).get("related_count", 0)}
        for key, row in rows.items()
    }
    related_rows, _ = rpc._apply(related_input, gamma=0.20, margin_limit=0.20)
    final = {}
    cycle = {}
    related = {}
    for key, row in rows.items():
        base = row.get("hyper_pred")
        cycle[key] = cycle_rows[key].get("cycle_pred")
        related[key] = related_rows[key].get("related_pred")
        final[key] = _choose(base, cycle[key], related[key], "exclusive_union")
    return final, cycle, related, profiles


def _metrics(rows, final, clean_final=None):
    total = correct = 0
    fixed = broken = changed = clean_flips = 0
    goh_changed = 0
    retained = 0
    selected = paths = 0
    conflict = 0
    for key, row in rows.items():
        pred = final[key]
        if clean_final is not None:
            clean_flips += int(pred != clean_final[key])
        changed += int(pred != row.get("hyper_pred"))
        goh_changed += int(row.get("hyper_pred") != row.get("clean_hyper_pred", row.get("hyper_pred")))
        labels = {int(x) for x in (row.get("candidate_labels") or [])}
        gts = {int(x) for x in (row.get("gt") or [])}
        retained += int(bool(labels & gts))
        selected += int(bool(row.get("selected_hyperedges")))
        # n_independent is attached by the prediction driver below.
        paths += int(row.get("_path_available", False))
        conflict += int(row.get("_candidate_conflict", False))
        for gt in row.get("gt") or []:
            total += 1
            correct += int(pred == gt)
            before = row.get("hyper_pred") == gt
            after = pred == gt
            fixed += int((not before) and after)
            broken += int(before and (not after))
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "correct": correct, "total": total,
        "delta_vs_clean_pt": None,
        "final_flip_queries": clean_flips,
        "final_flip_rate": clean_flips / len(rows) if rows else 0.0,
        "goh_changed_queries": goh_changed,
        "gohc_changed_queries": changed,
        "fix": fixed, "break": broken, "net": fixed - broken,
        "correction_precision": fixed / (fixed + broken) if fixed + broken else 0.0,
        "candidate_retention": retained / total if total else 0.0,
        "selected_hyperedge_coverage": selected / len(rows) if rows else 0.0,
        "path_coverage": paths / len(rows) if rows else 0.0,
        "candidate_conflict_rate": conflict / len(rows) if rows else 0.0,
    }


def _annotate(rows, profiles):
    for key, row in rows.items():
        row["_path_available"] = bool((profiles.get(key) or {}).get("n_independent", 0))
        row["_candidate_conflict"] = bool(row.get("disagree", False))
    return rows


def _copy_rows(rows):
    return {k: copy.deepcopy(v) for k, v in rows.items()}


def _noise(rows, amount, seed):
    rng = random.Random(seed)
    out = _copy_rows(rows)
    for row in out.values():
        scores = row.get("hyper_scores") or {}
        row["hyper_scores"] = {int(k): max(0.0, float(v) * (1.0 + rng.uniform(-amount, amount))) for k, v in scores.items()}
        _refresh_scores(row)
    return out


def _tail_drop(rows, n=1):
    out = _copy_rows(rows)
    for row in out.values():
        ranked = sorted((row.get("hyper_scores") or {}).items(), key=lambda x: (float(x[1]), int(x[0])))
        remove = {int(k) for k, _ in ranked[:min(n, max(0, len(ranked)-1))]}
        row["candidate_labels"] = [int(x) for x in row.get("candidate_labels", []) if int(x) not in remove]
        row["hyper_scores"] = {int(k): v for k, v in (row.get("hyper_scores") or {}).items() if int(k) not in remove}
        _refresh_scores(row)
    return out


def _evidence_delete(rows, fraction=0.30):
    out = _copy_rows(rows)
    for row in out.values():
        edges = list(row.get("selected_hyperedges") or [])
        keep = max(0, int(round(len(edges) * (1.0 - fraction))))
        # The view is ranked by query score in the frozen cache; keep the most
        # reliable entries and remove the tail of the evidence package.
        row["selected_hyperedges"] = edges[:keep]
    return out


def _structure_drop(rows, fraction=0.10):
    """Remove a fixed fraction of pair records from the support structure.

    Target queries remain in ``rows`` for evaluation; only the copied support
    graph is damaged. This directly changes the cycle/hyperedge path topology
    used by GoHC and avoids the ineffective operation of editing an unused
    cache field.
    """
    keys = [key for key in sorted(rows, key=repr)
            if rows[key].get("selected_hyperedges")]
    random.Random(SEED + 7).shuffle(keys)
    n = int(round(len(keys) * float(fraction)))
    removed = set(keys[:n])
    return {key: copy.deepcopy(row) for key, row in rows.items()
            if key not in removed}


def _rewire_incidence(rows, fraction=0.10):
    out = _copy_rows(rows)
    by_album = defaultdict(list)
    for key in sorted(out, key=repr):
        by_album[str(key[0])].append(key)
    rng = random.Random(SEED + 4)
    eligible = [key for key in sorted(out, key=repr)
                if out[key].get("selected_hyperedges")]
    n_pairs = int(round(len(eligible) * float(fraction) / 2.0))
    rng.shuffle(eligible)
    for i in range(0, min(2 * n_pairs, len(eligible) - 1), 2):
        left, right = eligible[i], eligible[i + 1]
        if str(left[0]) != str(right[0]):
            continue
        out[left]["selected_hyperedges"], out[right]["selected_hyperedges"] = (
            copy.deepcopy(out[right].get("selected_hyperedges") or []),
            copy.deepcopy(out[left].get("selected_hyperedges") or []))
    return out


def _candidate_swap(rows, fraction=0.05):
    out = _copy_rows(rows)
    by_album = defaultdict(list)
    for key in sorted(out, key=repr):
        by_album[str(key[0])].append(key)
    rng = random.Random(SEED + 5)
    for keys in by_album.values():
        if len(keys) < 2 or rng.random() >= float(fraction):
            continue
        i, j = 0, 1
        for left, right in [(keys[i], keys[j])]:
            l = (out[left].get("candidate_labels") or [], out[left].get("hyper_scores") or {})
            r = (out[right].get("candidate_labels") or [], out[right].get("hyper_scores") or {})
            out[left]["candidate_labels"], out[left]["hyper_scores"] = list(r[0]), dict(r[1])
            out[right]["candidate_labels"], out[right]["hyper_scores"] = list(l[0]), dict(l[1])
            _refresh_scores(out[left]); _refresh_scores(out[right])
    return out


def _candidate_order_shuffle(rows, fraction=0.10):
    """Permute candidate serialization order while preserving score identity."""
    out = _copy_rows(rows)
    rng = random.Random(SEED + 6)
    keys = sorted(out, key=repr)
    n = int(round(len(keys) * float(fraction)))
    for key in keys[:n]:
        labels = list(out[key].get("candidate_labels") or [])
        rng.shuffle(labels)
        out[key]["candidate_labels"] = labels
    return out


def main():
    data = _load_data()
    frozen = _frozen()
    train_rows = data["train"]
    clean_rows = _copy_rows(data["test"])
    clean_final, _, _, clean_profiles = _predict(clean_rows, train_rows, frozen)
    _annotate(clean_rows, clean_profiles)
    for key, row in clean_rows.items():
        row["clean_hyper_pred"] = row.get("hyper_pred")
    clean = _metrics(clean_rows, clean_final)
    clean["delta_vs_clean_pt"] = 0.0

    variants = [("clean", clean_rows, clean_final, None)]
    variants += [("score_noise_10pct", _noise(data["test"], 0.10, SEED+1), None, None),
                 ("candidate_tail_drop_1", _tail_drop(data["test"], 1), None, None),
                 ("hypergraph_structure_drop_10pct", _copy_rows(data["test"]), None,
                  _structure_drop(data["test"], 0.10)),
                 ("candidate_order_shuffle_10pct", _candidate_order_shuffle(data["test"], 0.10), None, None),
                 ("gohc_outage", _copy_rows(data["test"]), None, None)]

    results = []
    for name, rows, final, structure_rows in variants:
        if name == "clean":
            m = clean
        elif name == "gohc_outage":
            final = {k: row.get("hyper_pred") for k, row in rows.items()}
            # no GoHC changes by construction
            m = _metrics(rows, final, clean_final)
        else:
            final, _, _, profiles = _predict(
                rows, train_rows, frozen, structure_rows=structure_rows)
            _annotate(rows, profiles)
            m = _metrics(rows, final, clean_final)
        m["name"] = name
        m["delta_vs_clean_pt"] = m["accuracy"] - clean["accuracy"]
        results.append(m)

    report = {
        "protocol": {
            "dataset": "PIPA",
            "split": "album-level seed=42",
            "headline_clean": "84.7693% complete GoH + GoHC union",
            "edge_instances": TOTAL,
            "target_queries": QUERY_TOTAL,
            "train_rules_frozen": True,
            "validation_parameters_frozen": True,
            "test_labels_used_for_selection": False,
            "seed": SEED,
        },
        "clean": clean,
        "variants": results,
        "notes": {
            "score_noise": "candidate identities fixed; multiplicative +/-10% score noise only",
            "candidate_tail": "low-ranked candidate removed from each copied test record",
            "structure_drop": "10% of selected pair records removed from the copied GoHC support structure; target queries retained",
            "candidate_order": "10% of candidate lists permuted; score-to-label mapping unchanged",
            "prompt_question": "not executable from cached candidates; raw prompt/completion ledger is absent",
            "gohc_outage": "final prediction set to the same row's GoH prediction",
            "limitations": "test split is an audited development split; no claim of untouched-test significance",
        },
        "status": ("reportable" if abs(clean["accuracy"] - REGISTERED_CLEAN) < 1e-9
                    else "invalid_clean_parity"),
        "parity": {
            "registered_accuracy": REGISTERED_CLEAN,
            "registered_correct": 3050,
            "rerun_accuracy": clean["accuracy"],
            "rerun_correct": clean["correct"],
            "delta_pt": clean["accuracy"] - REGISTERED_CLEAN,
        },
    }
    out = settings.ensure_outputs("robustness")
    (out / "mainline_84_77_robustness.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Mainline 84.77 robustness rerun", "", "All rows use the frozen PIPA GoH -> GoHC chain and the same 3,598 edge instances.", "", "| Condition | Accuracy (%) | Delta vs clean (pt) | Final flips / 931 | Candidate retention | Hyperedge coverage | Path coverage | Fix / Break / Net | Precision |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['name']} | {r['accuracy']:.4f} | {r['delta_vs_clean_pt']:+.4f} | {r['final_flip_queries']} ({100*r['final_flip_rate']:.2f}%) | {100*r['candidate_retention']:.2f}% | {100*r['selected_hyperedge_coverage']:.2f}% | {100*r['path_coverage']:.2f}% | {r['fix']} / {r['break']} / {r['net']} | {100*r['correction_precision']:.2f}% |")
    lines += ["", f"Registered clean reference: 84.7693% (3,050/3,598). Current rerun clean: {clean['accuracy']:.4f}% ({clean['correct']}/{clean['total']}).", "Because the current clean chain does not reproduce the registered reference, these rows are diagnostic and must not be reported as deltas from 84.77 until parity is restored.", ""]
    (out / "mainline_84_77_robustness.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
