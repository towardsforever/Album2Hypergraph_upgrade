# Module Index — Paper Mainline Only

| Paper module | Implementation area | Paper-facing responsibility |
|---|---|---|
| M1 Candidate classification | `mllm/`, `data/`, photo-level candidate records | Produce and preserve top-k relation candidates and confidence |
| M2 GoH construction | `graph/` | Build candidate-observation nodes and evidence hyperedges; provide reliability features and GoH baseline |
| M3 GoHC calibration | `models/`, higher-order helpers under `experiments/` | Retrieve target-excluded paths and related-pair evidence; rerank only within existing candidates |
| Evaluation | `evaluation/` | Score frozen predictions and compute paired/clustered uncertainty |

## Mainline experiment evidence

See [`EXPERIMENT_REGISTRY.md`](EXPERIMENT_REGISTRY.md) for the canonical PIPA results: 82.02% top-3 pooling, 83.10% GoH, 84.10% path GoHC, and 84.77% full GoHC. Experiment drivers are documented in [`experiments/README.md`](experiments/README.md).

## Explicitly outside the current paper path

Legacy multi-agent orchestration, optional text rerankers, gated fusion, PISC-specific rerankers, free relation completion, old triangle/arbitration prototypes, and robustness suites using another prediction interface are not part of the current method. Keep them only for provenance; do not describe them as active modules or combine their results with the headline pipeline.

Ground-truth fields in shared data records are evaluation metadata only. Inference must not read target labels, and GoHC outputs must remain inside the original candidate set.
