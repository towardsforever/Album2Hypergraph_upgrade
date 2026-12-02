"""Debate 层 prompt 架构：证据驱动、封闭候选、JSON 输出契约。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config.label_maps import LABEL_TO_STR_PIPA

SYSTEM = """你是社交关系推理仲裁专家。给定同一对人物 (A, B) 的结构化证据——多张照片上的
关系预测分布、跨图一致性统计、以及社交逻辑规则库触发的约束信号——裁定 A 与 B 最可能
的社会关系。

规则：
1. 只能从给定的关系类别列表中选择一个，不得创造新类别。
2. 只输出一个 JSON 对象，不要输出任何其他文字：
   {"relation": "<类别>", "confidence": "High"|"Medium"|"Low", "rationale": "<不超过80字>"}
3. 跨照片一致的证据优先于单张照片的证据。
4. 场景特殊性强的证据（典礼、会议、舞台）权重低于日常场景证据。
5. 先区分“直接相关证据”和“背景证据”，不要把同相册里无直接结构连接的内容当主证据。
6. 当逻辑约束与多数视觉证据冲突时，置信度标为 Low。"""

LABEL_LIST = ", ".join(LABEL_TO_STR_PIPA[i] for i in range(16))


def _dist_text(dist, topn=3):
    if not dist:
        return "无"
    rows = []
    for k, v in sorted(dist.items(), key=lambda kv: -float(kv[1]))[:topn]:
        rows.append(f"{LABEL_TO_STR_PIPA[int(k)]}:{float(v):.2f}")
    return ", ".join(rows) or "无"


def _format_hypergraph_view(pkg):
    view = pkg.get("hypergraph_view") or {}
    hyperedges = view.get("selected_hyperedges") or pkg.get("hyperedges") or []
    if not hyperedges:
        return "无"

    header = (
        f"候选超边={view.get('candidate_count', len(hyperedges))}，"
        f"保留={view.get('selected_count', len(hyperedges))}，"
        f"策略={view.get('selection', 'query-aware selection')}"
    )
    lines = [header]
    for he in hyperedges[:8]:
        target = he.get("target_evidence") or {}
        dist = target.get("distribution") or he.get("relation_distribution") or {}
        core = ",".join(str(x) for x in he.get("core_persons", [])[:4]) or "无"
        conflicts = he.get("target_conflict") or he.get("conflict_pairs")
        conflict_mark = "是" if conflicts else "否"
        lines.append(
            f"- {he.get('hyperedge_id', '?')} | type={he.get('type', 'evidence')} "
            f"| order={he.get('order', len(he.get('photos', [])))} "
            f"| core={core} | query_score={he.get('query_score', 0):.2f} "
            f"| coherence={he.get('evidence_coherence', 0):.2f} "
            f"| conflict={conflict_mark} | relation={_dist_text(dist)}"
        )
    return "\n".join(lines)


def build_messages(pkg, fused, agent_outputs):
    """由证据包 + Mode A 结果 + 各 Agent 意见组装 messages。"""
    ev = pkg.get("evidence") or {}
    ctx = pkg.get("evidence_context") or {}
    album = pkg.get("album")
    p1, p2 = pkg.get("pair", ("?", "?"))
    final = fused.get("final_scores", {})
    cands = list(final.items())[:3]
    cand_text = ", ".join(f"{LABEL_TO_STR_PIPA[int(k)]}={v}" for k, v in cands) or "无"

    dist = ev.get("distribution") or {}
    dist_text = ", ".join(f"{LABEL_TO_STR_PIPA[int(k)]}:{v}" for k, v in
                          sorted(dist.items(), key=lambda kv: -kv[1])[:4]) or "无"
    text_reasons = ev.get("text_reasons") or []
    text_text = "无"
    if text_reasons:
        text_text = "\n".join(f"- {r}" for r in text_reasons[:3])
    hypergraph_text = _format_hypergraph_view(pkg)
    related_pairs = ctx.get("related_pairs") or []
    related_text = "无"
    if related_pairs:
        related_text = "\n".join(
            f"- ({', '.join(item['pair'])}) → {item['pred_name']} "
            f"| cross_conf={item['cross_conf']:.2f} | consistency={item['consistency']:.2f} "
            f"| shared={','.join(item.get('shared_persons') or []) or '无'}"
            for item in related_pairs[:4]
        )
    pair_conflicts = ctx.get("pair_conflicts") or []
    conflict_text = "无"
    if pair_conflicts:
        conflict_text = "\n".join(
            f"- 同一 pair 的跨图冲突：{', '.join(x.get('relations') or [])} "
            f"| n_photos={x.get('n_photos', 0)}"
            for x in pair_conflicts[:3]
        )
    bg_pairs = ctx.get("background_pairs") or []
    bg_text = "无"
    if bg_pairs:
        bg_text = "\n".join(
            f"- ({', '.join(item['pair'])}) → {item['pred_name']} "
            f"| cross_conf={item['cross_conf']:.2f} | consistency={item['consistency']:.2f}"
            for item in bg_pairs[:2]
        )
    rules_text = "无"
    if pkg.get("rule_hits"):
        rules_text = "\n".join(
            f"- 三角链经人物{h['third']}：规则推断={h['head_name']}"
            f"（规则置信{h['rule_conf']:.2f}，支持度{h['support']}，链权重{h['weight']:.2f}）"
            for h in pkg["rule_hits"][:5])
    neg_text = "无"
    if pkg.get("neg_hits"):
        neg_text = "; ".join(f"命中异常组合 {'+'.join(h['pattern'])}" for h in pkg["neg_hits"][:3])
    agent_lines = []
    for o in agent_outputs:
        if o["scores"]:
            top = max(o["scores"].items(), key=lambda kv: kv[1])
            agent_lines.append(f"- {o['agent']}：倾向 {LABEL_TO_STR_PIPA[top[0]]}（{top[1]:.2f}）"
                               f"{' 标记:' + ','.join(o['flags']) if o['flags'] else ''}")
        else:
            agent_lines.append(f"- {o['agent']}：无意见{'（' + ','.join(o['flags']) + '）' if o['flags'] else ''}")

    user = f"""## 待裁定人物对
相册 {album} | 人物 A={p1}, B={p2}
结构模型候选（融合概率）：{cand_text}
合法关系类别：{LABEL_LIST}

## 跨照片证据
- 照片数={ev.get('n_photos', 1)} | 跨图一致率={ev.get('consistency', 0):.2f} | 场景多样性={ev.get('scene_diversity', 0):.2f}
- M1 软分布：{dist_text}
- 标记：{', '.join(ev.get('flags') or []) or '无'}

## 相关结构证据
{related_text}

## 局部超图视图
{hypergraph_text}

## 结构冲突
{conflict_text}

## 原始文本线索
{text_text}

## 背景证据（仅作排除参考）
{bg_text}

## 逻辑约束信号
{rules_text}
负约束：{neg_text}

## 各 Agent 意见
{chr(10).join(agent_lines) or '无'}

请输出 JSON 裁定。"""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]
