"""Album2Hypergraph v3 全局配置：路径、随机种子、输出目录。

所有路径从本文件位置推导，与运行时的当前工作目录无关，
因此脚本可以从任意目录启动。
"""
from pathlib import Path

# Album2Hypergraph_v2/config/settings.py -> parents[2] = 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 代码包内配置目录（logic_rules.yaml / splits.json 等）
CONFIG_DIR = Path(__file__).resolve().parent

# Some paper snapshots keep ``data`` beside the snapshot directory rather than
# inside ``code``.  Prefer the historical location and fall back to the
# workspace-level copy when it is present; this does not change experiment
# outputs or split definitions.
DATA_DIR = PROJECT_ROOT / "data"
if not DATA_DIR.exists():
    workspace_data = PROJECT_ROOT.parent.parent / "data"
    if workspace_data.exists():
        DATA_DIR = workspace_data
PIPA_DIR = DATA_DIR / "PIPA"
PISC_DIR = DATA_DIR / "PISC"

PIPA_JSONL = PIPA_DIR / "ml_edges_results_pipa.jsonl"
PIPA_GT_FILE = PIPA_DIR / "new_pairwise_face_train_labels.txt"
PISC_JSONL = PISC_DIR / "processed_ml_edges_results.jsonl"
PISC_TEST_FILE = PISC_DIR / "pisc_relation_test.txt"

# Keep a paper snapshot self-contained: runs launched from this checkout write
# to its ``results`` directory, never to the parent workspace's shared outputs.
# Data remain shared read-only when the snapshot does not include a local copy.
OUTPUTS_DIR = PROJECT_ROOT.parent / "results"

SEED = 42

# PIPA 16 类 / PISC 6 类（与 config/label_maps.py 保持一致，供无法导入 label_maps 的场景使用）
PIPA_NUM_CLASSES = 16
PISC_NUM_CLASSES = 6
PISC_GT_CLASSES = (
    "friends", "family-members", "couple",
    "professional", "commercial", "no-relationship",
)


def ensure_outputs(phase: str) -> Path:
    """创建并返回 outputs/<phase>/ 目录。"""
    d = OUTPUTS_DIR / phase
    d.mkdir(parents=True, exist_ok=True)
    return d
