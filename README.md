# Album2Hypergraph

Code for **Album2Hypergraph: Factor-Graph Compositional Calibration for Cross-Image Social Relation Reasoning**.

The release contains the algorithm code only. It does **not** contain PIPA/PISC images, candidate files, model checkpoints, API keys, or experiment outputs. See `data/README.md` for the expected local data layout.

## Method in one paragraph

A frozen MLLM produces top-3 relation candidates for each image-level person pair. GoH turns every candidate into a node, connects nodes with four hyperedge families (pair, pair--relation, context, triad), and learns a candidate reliability score. All candidates of one person pair are aggregated into a pair-level distribution `q_e`. GoHC then treats each pair as a variable, builds composition factors from target-excluded 2/3-hop paths, and runs candidate-closed ICM to minimise a GoH unary term plus a training-mined composition term. The final output is one label per pair, inside its MLLM candidate set.

`docs/ALGORITHM.md` gives the full input/output and step-by-step algorithm.

## Repository layout

```text
Album2Hypergraph_release/
├── README.md
├── requirements.txt
├── data/
│   └── README.md                 # data placement; no raw data included
├── docs/
│   └── ALGORITHM.md              # GoH / GoHC algorithm and I/O
└── code/                         # algorithm and experiment code
    ├── config/                   # label maps and path settings
    ├── graph/                    # hypergraph construction and evidence aggregation
    ├── models/                   # composition factors, GoHC and ICM
    ├── experiments/
    │   ├── experiment_candidate_hypergraph_reliability.py
    │   ├── experiment_candidate_hypergraph_selective.py
    │   └── official_split/       # official PIPA entry points
    ├── evaluation/
    ├── mllm/
    └── ...
```

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Optional experiment scripts may additionally require `torch`, `transformers`, `Pillow`, or `matplotlib`; the core GoH/GoHC path only needs NumPy, scikit-learn, SciPy and PyYAML.

## Data

Download PIPA/PISC from their official sources and place them as described in `data/README.md`.

The code expects JSONL candidates in the following form (one record per image-level person pair):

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

No candidate file is included.

## Running the official pipeline

All commands are run from `code/`.

```bash
cd code
python experiments/official_split/official_stage_ablation.py
```

This fits the GoH reliability scorer, builds pair-level GoH distributions, applies GoHC, and writes:

```text
results/official_stage_ablation.json
```

The exact output path is defined by `config/settings.py`.

Representation control (GoH vs explicit pairwise GoG):

```bash
python experiments/official_split/official_explicit_gog.py
```

Composition-path / GoHC utilities:

```text
experiments/official_split/official_gohc_v3_coverage.py   # composition table
experiments/official_split/official_gohc_v3_icm.py        # candidate-closed ICM
models/cycle_hyperedge_constraint.py                      # target-excluded paths
```

The main GoH construction is in:

```text
graph/hypergraph_builder.py
experiments/experiment_candidate_hypergraph_reliability.py
experiments/experiment_candidate_hypergraph_selective.py
```

## Algorithm summary

### GoH

1. Create a candidate node for every `(pair, photo, candidate relation)`.
2. Node weight: `q_n = confidence_weight * rank_weight` (rank weights `0.6/0.3/0.1`).
3. Build four hyperedge families:
   - `pair`: same pair across photos;
   - `pair--relation`: same pair and relation across photos;
   - `context`: same photo and shared person;
   - `triad`: closed three-person group in one photo.
4. Train a reliability scorer on hyperedge-incidence features and output `rho_n`.
5. For each pair, aggregate candidates by label:
   `q_e(c) ∝ sum_{n in e, c_n=c} q_n * rho_n`.
6. Output the pair distribution `q_e` and `argmax_c q_e(c)`.

### GoHC

1. One variable `y_e` per pair, initialised to `argmax q_e`.
2. Build fixed target-excluded 2/3-hop composition factors.
3. Mine `R(c|b)` from training annotations with a minimum support threshold.
4. Define the energy:
   - GoH unary term;
   - weighted log-lift composition term.
5. Run candidate-closed ICM:
   - for each pair, try every candidate;
   - recompute all incident factors, table lookups, threshold tests and weights;
   - keep the candidate with minimum conditional energy;
   - write it back and continue;
   - at most four sweeps.
6. Output one calibrated label per pair.

The method guarantees candidate closure and non-increasing joint energy under exact conditional updates. It does **not** guarantee global optimality or logical truth: `R(c|b)` is a training-set compatibility statistic, not a formal logic rule.

## Reproducibility notes

- All results in the paper use the official PIPA split and a frozen GLM-5.3 candidate generator.
- Scorer hyperparameters are selected on official validation albums; final fitting uses training albums only.
- GoHC uses a fixed composition table and at most four ICM sweeps.
- Structural counts, payloads and timing depend on the candidate file and machine; the scripts write their own JSON reports.

## Security

This release intentionally contains no API key. Set credentials through environment variables:

```bash
export MLLM_API_KEY="..."
export MLLM_BASE_URL="..."
```

Never commit a key or raw dataset to the repository.

## Citation

If you use this code, please cite the paper. The BibTeX entry will be added after publication.

## License

MIT License. See `LICENSE`.
