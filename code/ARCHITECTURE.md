# Paper Mainline Governance

This repository supports one paper-facing evidence chain:

```text
MLLM top-k relation candidates
 -> candidate-observation GoH construction and reliability aggregation
 -> candidate-closed GoHC path + related-pair correction
 -> PIPA accuracy (headline: 84.77%)
```

## Canonical paper files

- `../paper_v4/methods.md`: source-aligned three-module method.
- `../paper_v4/experiment.md`: current experiment evidence and explicit gaps.
- `../章节大纲_3.2_GoH_Construction.md` and `../章节大纲_3.3_GoHC_Higher_Order_Calibration.md`: concise working outlines.
- `EXPERIMENT_REGISTRY.md`: mainline and supporting evidence registry.

## Module ownership

- `mllm/`: candidate generation and parsing.
- `graph/`: GoH candidate nodes, evidence hyperedges, retrieval and features.
- `models/`: reliability estimation and candidate-closed GoHC scoring.
- `evaluation/`: metrics and paired comparisons.
- `experiments/`: runnable experiment drivers; non-mainline drivers are not paper evidence by default.

## Evidence boundary

The 84.77% PIPA result is the selected result on a test split already inspected during development. Report it as an audited experimental result, not as an untouched estimate. The matched PISC result is 85.58% mAP and is reported against the complete source-paper baseline table. 84.03% gated fusion, unmatched historical memory variants, and unrun perturbation scenarios must not be merged into this method's result tables.

Keep source code, raw data, predictions, and experiment outputs intact until dependency/provenance checks support a safe removal. Legacy drivers may remain in the repository but must be labeled non-mainline and must not write into the headline result path.
