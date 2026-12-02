"""v4 Debate Agent（L2 层）：疑难边的 LLM 二审与融合。

- 仅处理 Mode A 判为 uncertain 的边
- verdict 作为加权证据源融合（无一票决定权，防新幻觉）
- 失败/无 key → 回退 Mode A 结果并记 judge_fallback
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config.label_maps import STR_TO_LABEL_PIPA

JUDGE_W = {"High": 0.5, "Medium": 0.3, "Low": 0.1}


class DebateAgent:
    name = "debate"

    def __init__(self, client=None):
        if client is None:
            from mllm.client import JudgeClient
            client = JudgeClient()
        self.client = client

    def judge_edge(self, pkg, fused, agent_outputs):
        """返回 (final_pred, verdict_or_None, used_fallback)。"""
        from mllm.prompts import build_messages
        messages = build_messages(pkg, fused, agent_outputs)
        hint = None
        if fused.get("prediction_set"):
            top = fused["prediction_set"][0]
            from config.label_maps import LABEL_TO_STR_PIPA
            hint = LABEL_TO_STR_PIPA[top]
        verdict = self.client.judge(messages, mock_hint=hint)
        if verdict is None:
            return fused.get("pred"), None, True
        rel_id = STR_TO_LABEL_PIPA[verdict["relation"]]
        # 融合：Mode A 分数 + judge 加权票
        scores = {int(k): v for k, v in (fused.get("final_scores") or {}).items()}
        scores[rel_id] = scores.get(rel_id, 0.0) + JUDGE_W[verdict["confidence"]]
        final_pred = max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        return final_pred, verdict, False
