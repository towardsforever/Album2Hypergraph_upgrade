"""Refresh lightweight metadata inside official_goh_gohc_results.json without
re-running the pipeline (candidate coverage table only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[4]
OUT = ROOT / "analysis" / "official_split"
RESULT = OUT / "official_goh_gohc_results.json"

import common  # noqa: E402

d = json.loads(RESULT.read_text(encoding="utf-8"))
d["candidate_coverage"] = {sp: common.coverage_counts(sp)
                           for sp in ("train", "val", "test")}
RESULT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(d["candidate_coverage"], ensure_ascii=False, indent=1))
