# Experiments: Current Paper Mainline

The paper uses one evidence chain only:

```text
top-3 candidate pooling (82.02%)
 -> candidate GoH reliability (83.10%)
 -> path GoHC (84.10%)
 -> path + related-pair GoHC union (84.77%)
```

## Mainline drivers

- `experiment_candidate_hypergraph_reliability.py`: M2 candidate GoH and matched ordinary-graph comparison.
- `experiment_cycle_hyperedge_constraint.py`: validation-side path-constraint selection and ablation evidence.
- `experiment_cycle_related_arbitration_val.py`: validation-side union selection.
- `experiment_cycle_related_union_test.py`: one frozen test audit; do not retune from its test labels.

Other scripts in this directory are historical, diagnostic, or exploratory. Their output is not paper evidence unless separately promoted in `../EXPERIMENT_REGISTRY.md`. Do not delete or import an old result merely because it is favorable.

## Reproduction cautions

The headline PIPA test split has already been inspected during development. Report 84.77% as an audited result, disclose this limitation, and do not use the same test split for further method selection. The matched PISC result is 85.58% mAP and is compared with the complete source-paper baseline table. Gated-fusion results and old robustness-suite values use different interfaces and are not interchangeable with the current pipeline.
