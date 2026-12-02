"""MLLM 配置（Judge/Debate 层）。

╔══════════════════════════════════════════════════════════════╗
║  ★ 用户配置区：模型接入由你填写（环境变量优先于文件配置）         ║
╚══════════════════════════════════════════════════════════════╝

方案 A（默认，Kimi / 月之暗面）：
  在 https://platform.moonshot.cn 创建 API Key 后填入下方。
  kimi-k2.5 为原生多模态模型，文本 Judge 与视觉复核可共用。

方案 B：DashScope（阿里百炼）    方案 C：OpenAI（GPT-5 对照）
方案 D：本地 vLLM（数据不出域）
（B/C/D 的填法见本文件底部注释）
"""
import os

# ====================== ★ 在这里填写 ======================
# 方案 A（默认）：DeepSeek V4（OpenAI 兼容）
# 在 https://platform.deepseek.com 创建 API Key。
# ★ 安全建议：不要把 key 写进本文件，用环境变量 MLLM_API_KEY 传入。
MLLM_BASE_URL = "https://api.deepseek.com/v1"
MLLM_API_KEY = ""                     # set via environment variable MLLM_API_KEY
MLLM_MODEL = "deepseek-v4-pro"      # 高性价比；最终实验可换旗舰 deepseek-v4-pro
MLLM_VL_MODEL = ""                    # DeepSeek 无视觉模型，视觉复核轨道需另配（Kimi/Qwen-VL）
# ==========================================================

# Mock 开关：True=强制离线 Mock；False=强制真实调用；None=按 key 有无自动
MLLM_MOCK = None

# 调用参数（一般不用改）
TEMPERATURE = 0.0
MAX_RETRIES = 2
RATE_LIMIT_SLEEP = 0.2

# ---------------------------------------------------------------
# 方案 B（DashScope）：
#   MLLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
#   MLLM_MODEL    = "qwen3.5-plus"   MLLM_VL_MODEL = "qwen3-vl-235b-a22b-instruct"
# 方案 C（OpenAI）：
#   MLLM_BASE_URL = "https://api.openai.com/v1"
#   MLLM_MODEL    = "gpt-5.1"
# 方案 D（本地 vLLM）：
#   MLLM_BASE_URL = "http://localhost:8000/v1"
#   MLLM_API_KEY  = "EMPTY"          MLLM_MODEL = "<你的部署模型名>"
# ---------------------------------------------------------------


def get_config():
    """环境变量覆盖文件配置。"""
    mock = os.getenv("MLLM_MOCK")
    if mock is not None:
        mock = mock == "1"
    else:
        mock = MLLM_MOCK
    return {
        "base_url": os.getenv("MLLM_BASE_URL", MLLM_BASE_URL),
        "api_key": os.getenv("MLLM_API_KEY", MLLM_API_KEY),
        "model": os.getenv("MLLM_MODEL", MLLM_MODEL),
        "vl_model": os.getenv("MLLM_VL_MODEL", MLLM_VL_MODEL),
        "mock": mock,
        "temperature": TEMPERATURE,
        "max_retries": MAX_RETRIES,
        "rate_limit_sleep": RATE_LIMIT_SLEEP,
    }
