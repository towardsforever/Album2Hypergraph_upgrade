"""Consensus helper for the single hypergraph agent."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings

DELTA = 0.5
DEFAULT_WEIGHTS = {"hypergraph": 1.0}
AGENT_ORDER = ("hypergraph",)


def _sanitize_weights(weights):
    if not isinstance(weights, dict):
        return dict(DEFAULT_WEIGHTS)
    if "hypergraph" in weights:
        try:
            return {"hypergraph": float(weights["hypergraph"])}
        except (TypeError, ValueError):
            pass
    return dict(DEFAULT_WEIGHTS)


def load_weights():
    path = settings.CONFIG_DIR / "hypergraph_weights.json"
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                return _sanitize_weights(json.load(f))
        except (json.JSONDecodeError, OSError):
            pass
    return dict(DEFAULT_WEIGHTS)


class Consensus:
    def __init__(self, weights=None):
        self.weights = _sanitize_weights(weights) if weights is not None else load_weights()

    def fuse(self, agent_outputs, weights=None):
        w = _sanitize_weights(weights if weights is not None else self.weights)
        final = {}
        for out in agent_outputs or []:
            aw = float(w.get(out["agent"], 0.0))
            if aw == 0.0:
                continue
            for label, score in (out.get("scores") or {}).items():
                final[label] = final.get(label, 0.0) + aw * float(score)
        if not final:
            return {
                "pred": None,
                "margin": 0.0,
                "uncertain": True,
                "prediction_set": [],
                "final_scores": {},
            }
        ranked = sorted(final.items(), key=lambda kv: (-kv[1], kv[0]))
        pred = ranked[0][0]
        margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else ranked[0][1]
        total = sum(final.values())
        norm = {k: v / total for k, v in final.items()} if total else dict(final)
        top_norm = max(norm.values()) if norm else 0.0
        prediction_set = [k for k, _ in ranked if norm.get(k, 0.0) >= top_norm - DELTA]
        return {
            "pred": pred,
            "margin": round(margin, 4),
            "uncertain": margin < DELTA,
            "prediction_set": prediction_set,
            "final_scores": {str(k): round(v, 4) for k, v in ranked},
        }
