"""Phase 6：论文图表数据定稿汇总。

扫描 outputs/phase1-6，把 F1–F8 / T1–T12 / M1–M3 的数据产物
登记到 outputs/figures/manifest.json（来源可审计），并复制数据文件。
状态分三类：data_ready（已产出）/ plot_only（需绘制，无数据）/ external（引用外部数值）。
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings

O = settings.OUTPUTS_DIR

ARTIFACTS = {
    "F1": ("v4 框架总览图", "plot_only", []),
    "F2": ("单图孤岛量化", "data_ready",
           [O / "phase1/v1_stratified.csv", O / "phase1/summary.json"]),
    "F3": ("幻觉三分型", "data_ready", [O / "phase2/h_stats.json"]),
    "F4": ("GoH 结构与去噪", "data_ready", [O / "phase3/quality_compare.json"]),
    "F5": ("三角链修复过程", "data_ready", [O / "phase5/case_studies.json"]),
    "F6": ("建边策略对比曲线", "data_ready",
           [O / "phase1/t7_baseline.csv", O / "phase3/quality_compare.json"]),
    "F7": ("校准曲线", "data_ready", [O / "phase5/conformal_report.json"]),
    "F8": ("Case Study 修复轨迹", "data_ready",
           [O / "phase4/debate_results.jsonl", O / "phase5/case_studies.json"]),
    "T1": ("PIPA SOTA 对比", "data_ready", [O / "phase4/e_main_results.json"]),
    "T2": ("组件消融", "data_ready", [O / "phase4/e_main_results.json"]),
    "T3": ("PISC 泛化", "data_ready", [O / "phase6/pisc_results.json"]),
    "T4": ("计算成本", "external", [O / "phase4/api_usage.jsonl"]),
    "T5": ("纠错有效性矩阵", "data_ready", [O / "phase5/correction_report.json"]),
    "T6": ("规则库统计", "data_ready",
           [O / "phase2/full_triangle_stats.json", settings.CONFIG_DIR / "logic_rules.yaml"]),
    "T7": ("超图质量指标", "data_ready",
           [O / "phase1/t7_baseline.csv", O / "phase3/quality_compare.json"]),
    "T8": ("孤岛专项", "data_ready", [O / "phase1/v4_synthetic_island.csv"]),
    "T9": ("显著性检验", "data_ready", [O / "phase6/significance.json"]),
    "T10": ("Per-class 准确率", "data_ready", [O / "phase4/predictions_test.jsonl"]),
    "T11": ("Agent 贡献分解", "data_ready", [O / "phase4/agent_stats.json"]),
    "T12": ("分层成本统计", "data_ready", [O / "phase4/debate_stats.json"]),
    "M1": ("16×16 混淆矩阵", "data_ready", [O / "phase2/h3_confusion_pairs.csv"]),
    "M2": ("16×16 三角组合规则矩阵", "data_ready", [O / "phase2/m2_triangle_matrix_16x16.csv"]),
    "M3": ("跨图不一致矩阵", "data_ready", [O / "phase2/h2_per_relation_inconsistency.csv"]),
}


def main():
    fig_dir = O / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for aid, (title, status, srcs) in ARTIFACTS.items():
        entry = {"title": title, "status": status, "sources": [], "copied": []}
        if status == "plot_only":
            manifest[aid] = entry
            continue
        ok = True
        for src in srcs:
            entry["sources"].append(str(src.relative_to(O.parent)))
            if not src.exists():
                ok = False
                continue
            if status == "data_ready":
                dst = fig_dir / f"{aid}_{src.name}"
                shutil.copy2(src, dst)
                entry["copied"].append(dst.name)
        if status == "data_ready" and not ok:
            entry["status"] = "missing_source"
        manifest[aid] = entry
    with open(fig_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    n_ready = sum(1 for e in manifest.values() if e["status"] == "data_ready")
    n_missing = [k for k, e in manifest.items() if e["status"] == "missing_source"]
    print(f"图表清单: {len(manifest)} 项  data_ready={n_ready}  缺源={n_missing or '无'}  -> {fig_dir}")
    return manifest


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
