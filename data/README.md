# Data placement

This directory is intentionally empty. No PIPA/PISC images, candidate JSONL files, annotations, model checkpoints, or API keys are included in this release.

Create the following local structure before running the code:

```text
data/
├── PIPA/
│   ├── ml_edges_results_pipa.jsonl
│   ├── official_candidates_test_glm-5.3-flash_merged_v4.jsonl
│   ├── official_candidates_val_glm-5.3-flash_full_schema.jsonl
│   ├── new_pairwise_face_train_labels.txt
│   └── official_full/
│       ├── train/
│       ├── val/
│       └── test/
└── PISC/
    ├── processed_ml_edges_results.jsonl
    ├── pisc_relation_test.txt
    └── PISC/
```

`config/settings.py` resolves paths relative to the repository root. If your files live elsewhere, set the paths in that file or adapt the loader.

## Expected candidate schema

One JSON object per line:

```json
{
  "edge_id": "album_photo_f1_f2",
  "album_id": "album id",
  "photo_id": "photo id",
  "person1_id": "person id",
  "person2_id": "person id",
  "ground_truth": 4,
  "pseudo_labels": [
    {"relation": "friends", "confidence": "High", "reason": "..."},
    {"relation": "colleagues", "confidence": "Medium", "reason": "..."}
  ],
  "raw_mllm_output": "...",
  "meta": {"status": "ok", "pair_image": "path/to/image.jpg"}
}
```

`pseudo_labels` must contain at most the top-3 candidates used by the method. A missing or malformed candidate record is skipped by the loaders.

## What must not be committed

- PIPA/PISC images or annotation files
- generated candidate JSONL files
- API keys or `.env` files
- model checkpoints or caches
- experiment outputs under `results/`
