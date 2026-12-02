"""LLM Judge 客户端：OpenAI 兼容接口，Mock 兜底，缓存/重试/限流/用量日志。

- 无 API key 或 MLLM_MOCK=1 → Mock 模式（回声 verdict，全链路可离线验收）
- 真实模式：POST {base_url}/chat/completions，JSON 模式，schema 校验失败重试
"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import settings
from config.mllm_config import get_config
from config.label_maps import LABEL_TO_STR_PIPA

LABEL_SET = set(LABEL_TO_STR_PIPA.values())
CONF_SET = {"High", "Medium", "Low"}


def validate_verdict(obj):
    """schema 校验，返回 (ok, reason)。"""
    if not isinstance(obj, dict):
        return False, "not_a_dict"
    if obj.get("relation") not in LABEL_SET:
        return False, "bad_relation"
    if obj.get("confidence") not in CONF_SET:
        return False, "bad_confidence"
    r = obj.get("rationale")
    if not isinstance(r, str) or not r or len(r) > 200:
        return False, "bad_rationale"
    return True, ""


class JudgeClient:
    def __init__(self):
        cfg = get_config()
        self.cfg = cfg
        self.mock = cfg["mock"] if cfg["mock"] is not None else not cfg["api_key"]
        self.cache_path = settings.ensure_outputs("phase4") / "judge_cache.jsonl"
        self.usage_path = settings.ensure_outputs("phase4") / "api_usage.jsonl"
        self._cache = self._load_cache()

    def _load_cache(self):
        cache = {}
        if self.cache_path.exists():
            with open(self.cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        cache[d["key"]] = d["verdict"]
                    except (json.JSONDecodeError, KeyError):
                        continue
        return cache

    @staticmethod
    def _key(messages):
        return hashlib.md5(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()

    def judge(self, messages, mock_hint=None):
        """返回 verdict dict 或 None（失败→调用方回退 Mode A）。"""
        key = self._key(messages)
        if key in self._cache:
            return self._cache[key]
        if self.mock:
            verdict = self._mock_verdict(messages, mock_hint)
        else:
            verdict = self._real_judge(messages)
        if verdict:
            self._cache[key] = verdict
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "verdict": verdict}, ensure_ascii=False) + "\n")
        return verdict

    def _mock_verdict(self, messages, mock_hint):
        rel = mock_hint or "friends"
        return {"relation": rel if rel in LABEL_SET else "friends",
                "confidence": "Medium", "rationale": "mock verdict（离线回声）", "mock": True}

    def _real_judge(self, messages):
        last_err = ""
        for attempt in range(self.cfg["max_retries"] + 1):
            try:
                body = json.dumps({
                    "model": self.cfg["model"], "messages": messages,
                    "temperature": self.cfg["temperature"],
                    "response_format": {"type": "json_object"},
                }).encode()
                req = urllib.request.Request(
                    self.cfg["base_url"].rstrip("/") + "/chat/completions", data=body,
                    headers={"Content-Type": "application/json",
                             "Authorization": f"Bearer {self.cfg['api_key']}"})
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode())
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                with open(self.usage_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"ts": t0, "model": self.cfg["model"],
                                        "usage": usage, "latency": round(time.time() - t0, 2)},
                                       ensure_ascii=False) + "\n")
                ok, reason = validate_verdict(json.loads(content))
                if ok:
                    time.sleep(self.cfg["rate_limit_sleep"])
                    return json.loads(content)
                last_err = reason
                messages = messages + [{"role": "user",
                                        "content": f"上次输出不合法：{reason}。请严格只输出 JSON。"}]
            except Exception as ex:
                last_err = f"{type(ex).__name__}: {ex}"
        print(f"[JudgeClient] 调用失败回退: {last_err}", file=sys.stderr)
        return None
