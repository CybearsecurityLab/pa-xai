# PA-XAI: A Protocol-Aware Framework for Auditing XAI in Network Intrusion Detection

This repository contains the implementation and experiment code for a protocol-aware
framework that audits post-hoc Explainable AI (XAI) methods for deep-learning Network
Intrusion Detection Systems (NIDS). The central finding is that standard XAI methods —
and, critically, the metrics used to evaluate them — are *domain-blind*: they compute and
score explanations over semantically invalid network states (e.g., fractional TCP flags,
protocol-impossible field combinations), and it is this invalidity, not explainer quality,
that drives headline metrics.

The framework is built around a **Protocol-Aware XAI (PA-XAI) engine** that enforces
network-protocol invariants during explanation generation, and four auditing modules:

1. **Quantitative Benchmark** — faithfulness, sparsity, complexity, stability, completeness,
   under standard vs. protocol-aware generation.
2. **Adversarial Robustness & Scaffolding** — gradient-based evasion, an adaptive
   explanation-layer attack, and a fragility audit.
3. **Consensus & Stability** — inter-method rank agreement across all XAI methods.
4. **XAI-Driven Dimensionality Reduction** — whether attribution rankings can guide
   feature pruning, audited jointly with adversarial robustness.

Evaluated across **five benchmark datasets** (NSL-KDD, CIC-IDS-2017, UNSW-NB15,
CSE-CIC-IDS2018, CIC-IIoT-2025), **five classifier architectures** (DNN, CNN-LSTM,
CNN-GRU, Random Forest, XGBoost), and **six XAI methods** (SHAP, LIME, Integrated
Gradients, DeepLIFT, Occlusion, Gradient×Input).

---

## Repository layout

```
pa_xai/                 The Protocol-Aware XAI engine (the core contribution)
  core/                   Dataset schemas, constraint enforcer, validity predicate
  {shap,lime,ig,deeplift,gradient_input,occlusion}/  Protocol-aware explainers
  pcap/                   Packet (re)serialization for wire-level validity checks
experiments/
  1/                      Module 1: quantitative benchmark (train + explain + evaluate)
  2/                      Module 2: adversarial robustness, scaffolding, adaptive attack
  3/                      Module 3: inter-method consensus
  4/                      Module 4: XAI-driven dimensionality reduction + joint robustness
  commons/                Shared data loading, models, config
tests/                  Unit tests for the PA-XAI engine
docs/paper/             The paper source (LaTeX) and compiled PDF
```

Each `experiments/N/results/` directory holds the computed results (JSON/CSV) that back
the paper's tables and figures.

---

## Requirements

- Python **>= 3.13**
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- A CUDA GPU is recommended for the neural models and adversarial attacks (CPU works for
  the tree models, validity checks, and consensus).

Install dependencies:

```bash
uv sync
```

Key libraries: PyTorch, SHAP, LIME, Captum, XGBoost, scikit-learn, imbalanced-learn,
and (optionally) RAPIDS/cuML for the GPU dimensionality-reduction benchmark.

---

## Data setup

The five NIDS datasets are **not** included in this repository (they are large public
datasets). Download them and point the framework at your data root via the
`PA_XAI_DATA_ROOT` environment variable (defaults to `./data/cicresearch.ca`):

```bash
export PA_XAI_DATA_ROOT=/path/to/your/data
```

Expected per-dataset layout under the data root:

```
NSL-KDD-Dataset/
CICDataset/CIC-IDS-2017/csv/MachineLearningCVE/
CIC-UNSW/            (or UNSW-NB15 with a Data.csv)
cse-cic-ids2018/
cic-iiot-2025/combined_dataset.csv
```

Per-dataset preprocessing (median imputation, one-hot encoding, min-max scaling fit on the
training partition only, stratified splits, SMOTE class balancing) is applied automatically
by `experiments/commons/data_loader.py`. Per-dataset constraint schemas ship in
`pa_xai/core/schemas.py`.

---

## Running the experiments

Each module has an entry point. Trained model checkpoints are reused when present, so the
explanation/evaluation phases can be re-run without retraining.

```bash
# Module 1 — benchmark (train + explain + evaluate), protocol-aware and standard
uv run --no-sync python experiments/1/main.py --datasets nsl-kdd cic-ids-2017 unsw-nb15 cse-cic-ids2018

# CIC-IIoT-2025 uses a dedicated launcher
uv run --no-sync python experiments/1/run_cic_iiot_2025.py

# Module 2 — adversarial robustness / scaffolding
uv run --no-sync python experiments/2/main.py --datasets nsl-kdd cic-ids-2017 unsw-nb15 cse-cic-ids2018 cic-iiot-2025

# Module 3 — inter-method consensus
uv run --no-sync python experiments/3/main.py --datasets nsl-kdd cic-ids-2017 unsw-nb15 cse-cic-ids2018 cic-iiot-2025

# Module 4 — XAI-driven dimensionality reduction
uv run --no-sync python experiments/4/main.py --datasets nsl-kdd cic-ids-2017 unsw-nb15 cse-cic-ids2018 cic-iiot-2025
# joint reduction–robustness audit
uv run --no-sync python experiments/4/exp_dimreduction_robustness.py --dataset cic-ids-2017 --model dnn --seeds 0 1 2 3 4

# Feature-tier validity rate (standard-LIME vs PA-LIME neighborhoods)
uv run --no-sync python experiments/1/exp_validity_rate.py --datasets nsl-kdd cic-ids-2017 unsw-nb15 cse-cic-ids2018
```

Run `--help` on any entry point for the full option set (phases, models, sample counts, seeds).

---

## Reproducing the paper's tables and figures

The shipped `experiments/*/results/` JSON/CSV files map to the paper as follows:

| Paper artifact | Source |
|---|---|
| Table 1 (faithfulness) | `experiments/1/results/protocol-aware/<ds>/summary.csv` |
| Per-dataset LIME table | `experiments/1/results/{normal,protocol-aware}/<ds>/summary.csv` |
| Wire-level validity | `experiments/1/results/validity_protocol/validity_protocol_table.md` |
| Feature-tier validity | `experiments/1/results/validity/validity_results.json` |
| Constrained-robustness figure | `experiments/2/results/<ds>/robustness/robustness_metrics.json` |
| Evasion rates | `experiments/2/results/<ds>/adversarial/{constrained,unconstrained}/attack_summary.json` |
| Fragility / adaptive attack | `experiments/2/results/adaptive/adaptive_attack_results.json` |
| Consensus | `experiments/3/results/<ds>/consensus_results.json` |
| Dimred scatter / benchmark | `experiments/4/results/benchmark_summary.csv` |
| Joint reduction–robustness | `experiments/4/results/dimred_robustness/<ds>_dnn_results.json` |

---

## Tests

```bash
uv run --no-sync pytest tests/
```

---

## License

This code is released to accompany the paper for reproducibility and artifact evaluation.
