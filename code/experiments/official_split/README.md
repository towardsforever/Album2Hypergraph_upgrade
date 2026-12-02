# Official PIPA split: GoH + GoHC (best effort, alignment level A2)

Everything here runs on the **official PIPA split** (13,729 / 709 / 5,106 relation
instances; 5,857 / 261 / 2,452 images), not on the paper's custom album split.
Nothing outside `analysis/official_split/` and this directory is written.

## Scripts (run in this order)

| Script | Purpose | Writes |
|---|---|---|
| `build_person_map.py` | Reconstruct the official split's photo-local face index -> global person id mapping (label-preserving subsequence alignment + face/person consistency, orientation validated). | `analysis/official_split/official_person_map*.json` |
| `validate_orientation.py` | Checks the row-orientation convention on forced-alignment images. | stdout |
| `audit_alignment.py` | Protocol audit: split counts, disjointness, candidate coverage, model metadata, label mapping, identity resolution, as-built manifest conflicts. | `analysis/official_split/official_alignment_audit.json` |
| `common.py` | Shared loaders (official pairs, GLM/legacy candidates, album graphs, coverage). | — |
| `run_official_goh_gohc.py` | The run: GoH incidence + rank-only and proxy-reliability baselines, GoHC path composition (mined from official train GT), related-pair branch, arbitration; profile/rerank selection on official val only, test evaluated once. | `analysis/official_split/official_goh_gohc_results.json` |
| `refresh_results_meta.py` | Refreshes the coverage table inside the result JSON without re-running. | result JSON |
| `write_results_report.py` | Renders the results report strictly from the result JSON. | `analysis/official_split/official_goh_gohc_report.md` |
| `write_alignment_report.py` | Renders the alignment audit report. | `analysis/official_split/官方split_对齐审计.md` |
| `print_headline.py` | Prints the headline numbers from the result JSON. | stdout |

## Headline status

* Alignment level: **A2** (split + GT + composition counts aligned; candidate MLLM
  differs between train (legacy Qwen artifact) and val/test (GLM-5.3-flash); test
  candidate coverage 84.6%; person identity partially reconstructable).
* Primary (no cross-model training): `rank_only` GoH + frozen paper GoHC path
  selection: **85.9889%** coverage-conditional on the 4,318/5,106 covered test
  pairs, **72.7184%** over the full official denominator with abstentions counted
  wrong (fix/break 119/79, album-bootstrap 95% CI [-1.15, 2.83]).
* Proxy GoH (58-feature reliability head trained on official-train legacy Qwen
  candidates): 85.6878% coverage-conditional; adding GoHC hurts (85.2015% path,
  85.0162% full).
* Full GoHC union does not improve over the path branch on this split.
* The paper's 84.77% belongs to the custom album split with Qwen3-VL-30B and is
  not directly comparable with these numbers.

## Reproduction

```bash
cd main_84.77/code/Album2Hypergraph_v2/experiments/official_split
python build_person_map.py
python audit_alignment.py
python run_official_goh_gohc.py      # ~4 min on CPU, single-threaded
python refresh_results_meta.py
python write_results_report.py
python write_alignment_report.py
```

Note: the DSH file sandbox blocks the named pipes joblib/OpenMP use for worker
pools, so the runner sets `OMP_NUM_THREADS=1` before importing numpy/sklearn.
HistGradientBoosting is deterministic at fixed `random_state`, so this changes
runtime, not predictions.
