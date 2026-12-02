#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Render the official-split alignment audit as a markdown report.

Reads only the frozen audit JSONs under analysis/official_split/.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "analysis" / "official_split"


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def pct(x):
    return f"{100 * x:.2f}%" if isinstance(x, (int, float)) else "n/a"


def main():
    audit = load("official_alignment_audit.json")
    pmap = load("official_person_map_audit.json")
    split = audit["splits"]
    cand = audit["candidates"]
    ident = audit["identity"]
    album = audit["album_structure"]
    dis = audit["split_disjointness"]
    lab = audit["label_mapping"]

    full = {}
    for name in ("val", "test"):
        rows = json.loads((OUT / f"full_manifest_{name}.json")
                          .read_text(encoding="utf-8"))["rows"]
        full[name] = {
            "pairs": len(rows),
            "images": len({r["image_id"] for r in rows}),
            "albums": len({r["photoset"] for r in rows}),
        }

    L = []
    a = L.append
    a("# 官方 PIPA split 对齐审计（GoH/GoHC 前置）")
    a("")
    a("> 脚本：`experiments/official_split/audit_alignment.py`、"
      "`build_person_map.py`  ")
    a("> 数据：`analysis/official_split/official_alignment_audit.json`、"
      "`official_person_map_audit.json`  ")
    a("> 结论：**对齐等级 A2（部分对齐）**。split、标签、composition 计数可对齐；"
      "候选 MLLM 跨 split 不同（train=旧 Qwen 产物，val/test=GLM-5.3-flash），"
      "test 候选覆盖 84.57%，人物 ID 部分可重建。")
    a("")
    a("## 1. 官方 split 定义（已重建并冻结）")
    a("")
    a("| split | 关系实例 | 图片 | photoset（相册） |")
    a("|---|---:|---:|---:|")
    for sp in ("train", "val", "test"):
        a(f"| {sp} | {split[sp]['pairs']:,} | {split[sp]['images']:,} | "
          f"{split[sp]['photosets']:,} |")
    a("")
    a("命名陷阱：官方文件名 `eval`=test（5,106 对）、`test`=val（709 对）。")
    a("train 由 single_body1/single_body2 zip 重建得 13,729 对（标准口径 13,672，"
      "差 57 对；本文件后续均以 13,729 为准并注明）。")
    a("")
    a("split 之间完全不相交：")
    a("")
    a(f"- 图片重叠：train/val {dis['image_overlap_train_val']}，"
      f"train/test {dis['image_overlap_train_test']}，"
      f"val/test {dis['image_overlap_val_test']}；")
    a(f"- photoset 重叠：train/val {dis['photoset_overlap_train_val']}，"
      f"train/test {dis['photoset_overlap_train_test']}，"
      f"val/test {dis['photoset_overlap_val_test']}；")
    a(f"- val/test 的人物对（as-built）重叠：{dis['person_pair_overlap_val_test']}。")
    a("")
    a("## 2. 候选覆盖与模型一致性")
    a("")
    a("| split | 候选模型 | 记录数 | 合法记录 | 覆盖官方对 | 覆盖率 | 备注 |")
    a("|---|---|---:|---:|---:|---:|---|")
    a(f"| test | {', '.join(cand['test']['model'])} | {cand['test']['records']:,} | "
      f"{cand['test']['valid_edge_ids']:,} | {cand['test']['official_pairs_covered']:,}"
      f"/{cand['test']['official_pairs']:,} | {pct(cand['test']['coverage'])} | "
      f"full-image+红蓝框；schema 全部 ok |")
    a(f"| val | {', '.join(cand['val']['model'])} | {cand['val']['records']:,} | "
      f"{cand['val']['valid_edge_ids']:,} | {cand['val']['official_pairs_covered']:,}"
      f"/{cand['val']['official_pairs']:,} | {pct(cand['val']['coverage'])} | "
      f"589 条中 3 条 schema_error |")
    a(f"| train | 旧 Qwen 产物（无 model 字段） | {cand['train']['records']:,} | "
      f"{cand['train']['unique_edges']:,} unique | — | "
      f"{pct(cand['train']['unique_edges']/cand['train']['official_pairs'])}（按对估计） | "
      f"`ml_edges_results_pipa.jsonl`；94.8% 候选串可映射到 16 类 |")
    a("")
    a("输入的 red/blue 框覆盖（full-image 数据本身）：")
    a("")
    a("| split | 官方图片 | 有 full-image 的图片 | 有 full-image 的对 | 对覆盖率 |")
    a("|---|---:|---:|---:|---:|")
    for sp in ("val", "test"):
        a(f"| {sp} | {split[sp]['images']:,} | {full[sp]['images']:,} | "
          f"{full[sp]['pairs']:,} | {pct(full[sp]['pairs']/split[sp]['pairs'])} |")
    a("")
    a("**模型一致性结论：不一致。** 论文主表候选是 Qwen3-VL-30B（自建 album split，"
      "3,598 test 实例）；官方 val/test 候选是 GLM-5.3-flash；官方 train 只有旧 Qwen "
      "产物。因此不存在“train/val/test 同一模型”的候选集，GoH 可靠性头只能做 proxy。"
      "test/val 的 prompt_sha256 相同（`63c0a5e3…e472`），temperature=0，schema 一致；"
      "train 旧产物没有等价 meta 字段，且 607 条记录含 parse 失败占位标签，"
      "其 marked_image_path 指向的图片不在本地，输入协议无法核验（但每条记录都带两个人脸 bbox，"
      "与 full-image+框 的约定一致）。")
    a("")
    a("## 3. 标签映射")
    a("")
    a(f"- test：候选 `ground_truth` 与官方 manifest label 一致 "
      f"{lab['test']['match']:,}/{lab['test']['checked']:,}（0 不一致）；")
    a(f"- val：{lab['val']['match']:,}/{lab['val']['checked']:,}（0 不一致）；")
    a("- 16 类 `STR_TO_LABEL_PIPA` 映射与官方 0–15 标签一致。")
    a("")
    a("## 4. 人物 ID 与相册图（最大结构性风险）")
    a("")
    a("官方 split 文件只给**照片内人脸序号** `f1/f2`，不给全局 person id；"
      "本地 bbox/身份表 `new_pairwise_face_{eval,test}_16.txt` 给 person id 但不给序号。"
      "既有 `full_manifest_*` 用“行数相等就按顺序 zip、否则按 label 贪心”的启发式配对，"
      "在行数不一致的图片上会错配。本任务用“标签保序子序列对齐 + 人脸→person 一致性”"
      "约束求解重建（`official_person_map.json`）。")
    a("")
    a("| split | 官方对 | 唯一可重建身份的官方对 | 候选覆盖对 | 覆盖对中唯一重建 | 与既有 manifest 可核验一致率 |")
    a("|---|---:|---:|---:|---:|---:|")
    for sp in ("val", "test"):
        i = ident[sp]
        cmp_ = i["manifest_comparison"]
        a(f"| {sp} | {i['official_pairs']:,} | {i['identity_resolved']:,} "
          f"({pct(i['identity_resolved_rate'])}) | {i['candidate_covered_pairs']:,} | "
          f"{i['candidate_covered_identity_resolved']:,} "
          f"({pct(i['candidate_covered_identity_resolved_rate'])}) | "
          f"{cmp_['matched']}/{cmp_['matched']+cmp_['mismatched']} "
          f"({pct(cmp_['match_rate_of_verifiable'])}) |")
    a("")
    a("解读：")
    a("")
    conf = audit["as_built_manifest_identity_conflicts"]
    amb = pmap["splits"]
    a(f"- test 有 {amb['test']['images_ambiguous']}/"
      f"{amb['test']['images']} 张图"
      f"（{100*amb['test']['images_ambiguous']/amb['test']['images']:.1f}%）"
      f"身份不唯一，val 有 {amb['val']['images_ambiguous']}/"
      f"{amb['val']['images']} 张"
      f"（{100*amb['val']['images_ambiguous']/amb['val']['images']:.1f}%）；"
      "这些对在图里用照片内 local id 隔离，不跨图连线；")
    a(f"- 既有 manifest 在可核验行上约 **{(1-ident['test']['manifest_comparison']['match_rate_of_verifiable'])*100:.1f}%"
      f"（test）/ {(1-ident['val']['manifest_comparison']['match_rate_of_verifiable'])*100:.1f}%（val）"
      " 的行人物配对与重建结果不同**；另有 "
      f"{conf['test']['images_with_face_person_conflict']}/"
      f"{conf['test']['images']} 张 test 图存在“同一个人脸序号被赋两个 person id”的直接冲突"
      f"（{conf['test']['rows_involved']}/{conf['test']['manifest_rows']} 行，"
      f"{pct(conf['test']['row_rate_involved'])}），val 为 "
      f"{conf['val']['rows_involved']}/{conf['val']['manifest_rows']} 行"
      f"（{pct(conf['val']['row_rate_involved'])}）。")
    a("- 因此：GLM 候选的标签/GT 可用；但**基于既有 person id 的跨图 pair 超边不可视为完全正确**。"
      "本次运行改用重建身份（唯一解才连线），并把它作为一等限制报告。")
    a("")
    a("## 5. 相册结构（官方 split 是否支持 album-level）")
    a("")
    a("| split | 有候选的 photoset | 候选对 | 同一 unordered 人物对出现在 ≥2 张照片的比例 |")
    a("|---|---:|---:|---:|")
    for sp in ("val", "test"):
        x = album[sp]
        a(f"| {sp} | {x['albums_with_candidates']} | {x['candidate_pairs']:,} | "
          f"{x['pairs_with_cross_photo_same_pair']:,} ({pct(x['pair_view_evidence_rate'])}) |")
    a("")
    a("官方 val=8 个 photoset、test=161 个 photoset，单相册照片数最多 119；"
      "跨图 pair 证据充足（但依赖 person id 正确性）。val 只有 8 个相册、"
      "586 个可评实例，**val 上的配置选择方差大**，报告同时给出论文冻结配置的结果。")
    a("")
    a("## 6. 对齐等级判定")
    a("")
    a("| 维度 | 是否对齐 | 说明 |")
    a("|---|---|---|")
    a("| split 划分 | ✅ | 官方 train/val/test，完全不相交 |")
    a("| GT 标签 / 16 类映射 | ✅ | 0 不一致 |")
    a("| GoHC composition 计数 | ✅ | 只用官方 train GT 挖掘 |")
    a("| 阈值/配置选择 | ✅ | 仅官方 val；test 冻结一次 |")
    a("| 候选 MLLM（train vs val/test） | ❌ | 旧 Qwen 产物 vs GLM-5.3-flash |")
    a("| test 候选覆盖 | ⚠️ | 4,318/5,106 = 84.57% |")
    a("| 人物 ID / 相册图 | ⚠️ | 唯一重建：test 覆盖对 "
      f"{pct(ident['test']['candidate_covered_identity_resolved_rate'])}，val "
      f"{pct(ident['val']['candidate_covered_identity_resolved_rate'])} |")
    a("")
    a("**A0**（完全对齐）不成立；**A1**（split+GT+单一模型+精确身份）不成立；"
      "**A2（部分对齐）成立**：split、GT、composition 计数对齐，"
      "但候选模型跨 split 不一致、覆盖 84.57%、身份部分可重建。"
      "其中“rule-only GoHC（rank-only GoH + 官方 train GT 计数）”在 val/test 上只用 GLM 候选，"
      "不跨模型训练，是该 split 上最可辩护的结果；proxy GoH（58 维可靠性头）只能作为跨模型 proxy 标注。")
    a("")
    a("## 7. 阻塞项与最小下一步")
    a("")
    a("| # | 缺什么 | 后果 | 最小下一步 |")
    a("|---|---|---|---|")
    a("| 1 | 官方 train 的 GLM（或与 test 同模型）full-image 候选 | 可靠性头跨模型 proxy | "
      "对 12,057 个 train 边跑同一 GLM+prompt（约 1.2 万次调用） |")
    a("| 2 | 788 个 test 对的 full-image + bbox（312 张图） | test 覆盖 84.57% | "
      "补 `new_pairwise_face_eval_16.txt` 缺的图/框，或从 PIPA 原始 annotation 重建 |")
    a("| 3 | 官方 split 的全局 person id 对照（annotations.mat / 人脸序号规范） | "
      f"身份 {100*amb['test']['images_ambiguous']/amb['test']['images']:.1f}% 图不可判定 | "
      "引入 PIPA `annotations.mat` 或 Sun et al. 的 face-order 定义 |")
    a("| 4 | val 3 条 schema_error 重跑 | val 覆盖 586→589 | "
      "对 3 条 `schema_error` 记录重跑 |")
    a("| 5 | 官方 test 是否曾被检视 | 不是 untouched estimate | "
      "论文中把官方 test 结果标注为 audit/exploratory |")
    a("")
    a("## 8. 一句话")
    a("")
    a("官方 split 的 split/GT/计数是干净的，**不能干净对齐的是候选模型与人物身份**；"
      "本次结果应写成“官方 split 上的 best-effort A2 运行（rule-only GoHC 为主、"
      "proxy GoH 为辅）”，而不是与官方 baseline 的直接可比 SOTA 数字。")
    a("")

    path = OUT / "官方split_对齐审计.md"
    path.write_text("\n".join(L), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
