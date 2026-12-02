# Paper Experiment Registry

## Promoted evidence chain

| Stage | Canonical evidence | Reported result | Role |
|---|---|---:|---|
| M1 | Album-level top-3 pooling | PIPA 82.02% | Candidate-preservation baseline |
| M2 | `experiment_candidate_hypergraph_reliability.py` (top-3) | PIPA 83.10% | GoH reliability inference with candidate-conditioned edge attributes |
| M3a | Frozen path/cycle constraint output | PIPA 84.10% | Path-based GoHC ablation |
| M3b | `experiment_cycle_related_union_test.py` with frozen validation-selected configuration | PIPA **84.77%** | Headline candidate-closed GoHC |
| Structure control | `experiment_goh_vs_gog.py` | GoG 81.8510%; GoH 83.1017% | Matched K=3 / split / classifier-grid representation audit; same 66.17% cross-photo evidence coverage; GoH net +39 vs. pooling, GoG net -6; paired exact McNemar p=3.74e-8. Full coverage, correction, structure and timing results: `results/phase10/goh_vs_gog_audit.md` |
| GoHC mechanism audit | `measure_goh_coverage.py` + `audit_goh_errors.py` | 450/931 selected-hyperedge retrieval; 409/608 residual GoH errors with rule hit; 354/608 with conflict signal | Descriptive intermediate-evidence audit; overlap does not establish per-correction causality. Artifacts: `results/phase10/goh_view_coverage.json`, `goh_error_audit.json` |
| Cross-dataset | `experiment_pisc_evidence_gohc_fusion.py` + `experiment_pisc_goh_gohc_generalization.py` | PISC GoH incidence evidence scorer **85.5928 mAP / 77.5058% accuracy**; GoHC residual 0.00 mAP under frozen PIPA operating point | Competitive score-level transfer uses masked candidate evidence plus prediction-only shared-person/triad GoH features. Hard-label structural audit: restricted GoH 69.7698 -> full GoHC 71.2398 mAP; 3,396 context and 2,331 triad hyperedges, cross-photo pair incidence disabled because person indices are photo-local. Artifacts: `results/phase10/pisc_evidence_gohc_fusion.json`, `pisc_goh_gohc_generalization.json` |
| Robustness suite | Test-time evidence perturbations | Pinned-environment clean reference: 84.7693%; score noise +0.1946pt; candidate tail-drop +0.2779pt; structure drop 0.0000pt; candidate-order shuffle 0.0000pt | Parity is resolved with Python 3.10.6 / scikit-learn 1.7.2. Positive perturbation deltas remain descriptive pending mechanism inspection. |

The headline test split was inspected during development. These are reproducible audit results, not an untouched final estimate. Do not tune against this test set or describe the result as unbiased.

## Not part of the current paper claim

- PIPA 84.03%: separate gated-fusion protocol.
- Earlier triangle, free-completion, arbitration, GPCC, broad correction, and agent branches: exploratory/historical unless explicitly listed above.
- Prompt-question perturbation under the 84.77% interface remains pending because the raw MLLM prompt/completion ledger is absent. The current diagnostic run is documented in `outputs/robustness/mainline_84_77_robustness.json` and `.md`.

## Inference and scoring separation

Prediction code must not consume target ground truth. Evaluation may read labels only after predictions are frozen. Candidate-closed correction must satisfy `prediction in original_candidate_set`. Each run should record split, configuration, candidate input identity, code version, output path, and whether the test labels have previously been inspected.
