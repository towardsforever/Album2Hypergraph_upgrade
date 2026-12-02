"""Phase 3 产线：评分器训练 → 双层建边 → 质量对比 → 记忆落库。

python Album2Hypergraph_v2/experiments/experiment_g_memory.py
输出：outputs/phase3/{scorer_report.json, scorer_model.pkl, quality_compare.json,
      pipeline_report.json, memory/}
"""
import json
import argparse
import pickle
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml

from config import settings
from evaluation.hypergraph_quality import evaluate
from graph.evidence_filter import load_photo_graphs
from graph.hyperedge_scorer import train_and_eval, score_fn, photo_pair_features
from graph.hypergraph_builder import build_dual_hyperedges
from graph.memory_store import MemoryStore

SCORER_THRESHOLD = 0.5


def main(evidence_mode="top3", aggregation_source="album",
         topology_beta=0.0, output_phase=None, scorer_model=None):
    t0 = time.monotonic()
    if output_phase is not None:
        phase_name = output_phase
    elif aggregation_source == "hypergraph":
        phase_name = f"phase3_goh_{evidence_mode}"
    else:
        phase_name = "phase3" if evidence_mode == "top3" else "phase3_no_top3"
    out = settings.ensure_outputs(phase_name)
    graphs = load_photo_graphs()
    with open(settings.CONFIG_DIR / "splits.json", encoding="utf-8") as f:
        splits = json.load(f)

    # 1. 评分器训练 + AUC
    if scorer_model is not None:
        with open(scorer_model, "rb") as f:
            model = pickle.load(f)
        report = {"auc_val": None, "reused_scorer_model": str(scorer_model)}
        print(f"评分器: reuse {scorer_model}")
    else:
        model, report = train_and_eval(graphs, splits, out)
    fn = score_fn(model)

    # 2. 双层建边（全 387 相册）
    dual_by_album = {}
    errors = []
    for aid, photos in graphs.items():
        try:
            dual_by_album[aid] = build_dual_hyperedges(
                photos, scorer=fn, threshold=SCORER_THRESHOLD,
                evidence_mode=evidence_mode)
        except Exception as ex:
            errors.append({"album": aid, "error": f"{type(ex).__name__}: {ex}"})
            if len(errors) <= 3:
                traceback.print_exc()

    # 3. 质量对比：固定 τ vs 评分器
    base = evaluate(graphs)                       # 固定 τ=0.16（Phase 1 基线）
    scorer_decider = lambda Gi, Gj, s_node, s_edge: (
        fn(photo_pair_features(Gi, Gj)[0]) >= SCORER_THRESHOLD)
    scored = evaluate(graphs, decider=scorer_decider)
    compare = {"fixed_tau": base, "scorer": scored,
               "delta": {k: round(scored[k] - base[k], 4)
                         for k in ("purity", "coverage", "conflict_signal_rate",
                                   "island_bridge_rate", "mean_largest_component_frac")}}
    with open(out / "quality_compare.json", "w", encoding="utf-8") as f:
        json.dump(compare, f, ensure_ascii=False, indent=2)
    print(f"质量对比(固定τ -> 评分器): "
          + "  ".join(f"{k} {base[k]:.3f}->{scored[k]:.3f}" for k in compare["delta"]))
    print(f"超边数: {base['hyperedges']} -> {scored['hyperedges']}")

    # 4. 记忆落库
    with open(settings.CONFIG_DIR / "logic_rules.yaml", encoding="utf-8") as f:
        rules_doc = yaml.safe_load(f)
    store = MemoryStore(out / "memory")
    meta = store.build(
        graphs, dual_by_album, rules_doc, evidence_mode=evidence_mode,
        aggregation_source=aggregation_source, topology_beta=topology_beta,
    )
    print(f"记忆库: {meta}")

    # 5. 产线报告
    rep = {"albums_total": len(graphs), "albums_ok": len(graphs) - len(errors),
           "errors": errors, "runtime_sec": round(time.monotonic() - t0, 1),
           "scorer_auc": report["auc_val"],
           "evidence_mode": evidence_mode,
           "aggregation_source": aggregation_source,
           "topology_beta": topology_beta,
           "output_phase": phase_name}
    with open(out / "pipeline_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"产线: {rep['albums_ok']}/{rep['albums_total']} 相册成功, "
          f"错误 {len(errors)}, 耗时 {rep['runtime_sec']}s")
    print(f"输出 -> {out}")
    return rep


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evidence-mode",
        default="top3",
        choices=("top3", "top1"),
        help="top3 keeps the current soft pooling; top1 temporarily disables it",
    )
    parser.add_argument(
        "--aggregation-source",
        default="album",
        choices=("album", "hypergraph"),
        help="album uses direct aggregation; hypergraph calibrates candidates first",
    )
    parser.add_argument(
        "--topology-beta",
        type=float,
        default=0.0,
        help="strength of hypergraph-guided candidate reliability calibration",
    )
    parser.add_argument(
        "--output-phase",
        default=None,
        help="write outputs under outputs/<output-phase>",
    )
    parser.add_argument(
        "--scorer-model",
        default=None,
        help="reuse an existing scorer_model.pkl instead of retraining",
    )
    args = parser.parse_args()
    main(
        evidence_mode=args.evidence_mode,
        aggregation_source=args.aggregation_source,
        topology_beta=args.topology_beta,
        output_phase=args.output_phase,
        scorer_model=Path(args.scorer_model) if args.scorer_model else None,
    )
