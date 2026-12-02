"""Canonical evaluation protocol for the paper's primary experiments.

All primary baseline and ablation scripts must import these constants rather
than defining their own split, metric, or unmappable-prediction policy.
"""

from __future__ import annotations

import json

from config import settings

PROTOCOL_ID = "pipa_album_test_seed42_v1"
DATASET = "PIPA"
SEED = 42
TEST_ALBUM_COUNT = 97
METRIC = "edge_accuracy"
UNMAPPABLE_POLICY = "count_as_wrong"


def load_splits():
    with (settings.CONFIG_DIR / "splits.json").open(encoding="utf-8") as f:
        return json.load(f)


def primary_album_ids():
    splits = load_splits()
    return set(str(x) for x in splits["test"])


def protocol_metadata():
    return {
        "id": PROTOCOL_ID,
        "dataset": DATASET,
        "split_unit": "album",
        "seed": SEED,
        "test_albums": TEST_ALBUM_COUNT,
        "metric": METRIC,
        "unmappable_policy": UNMAPPABLE_POLICY,
        "source": str(settings.CONFIG_DIR / "splits.json"),
    }
