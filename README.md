# PA-XAI: Protocol-Aware Auditing of Domain-Blind Feature Attribution in Network Intrusion Detection

Code, configurations and result files for the paper

> **Protocol-Aware Auditing of Domain-Blind Feature Attribution in Network Intrusion Detection**
> Emmanuelli El-Mahmoud, Abanisenioluwa Kolawole Orojo, Pablo Rivas, Erika Leal.
> Latinx in AI (LXAI) Workshop at NeurIPS 2026.
> [OpenReview](https://openreview.net/forum?id=r2H8a949cn) · [PDF](https://openreview.net/pdf?id=r2H8a949cn)

## Overview

Feature-attribution methods query a model on points the data never contains: perturbed neighbours (LIME), coalitions and background references (SHAP), interpolation paths (Integrated Gradients) and reference activations (DeepLIFT). In network intrusion detection (NIDS) many of those points break protocol rules, such as a UDP flow with TCP flags or a mean packet size above the maximum. The model's behaviour there is unconstrained, so the explanation, and any metric computed from it, can depend on regions that real traffic never reaches. The paper calls this failure mode *domain blindness*.

PA-XAI adds one query-control principle to four attribution methods. Each method is confined to a declared rule-valid set, and the paper proves that its output is then invariant to how the model behaves outside that set. This repository contains:

- **`pa_xai/`**: a library with protocol-aware versions of LIME, SHAP, Integrated Gradients and DeepLIFT, a declarative constraint layer, dataset schemas, and a PCAP pipeline that builds rule-valid perturbed neighbourhoods from raw packets.
- **`experiments/`**: the audit code and the result files for four NIDS datasets and three classifier families.
- **`tests/`**: unit tests for the library.

Headline numbers from the paper (see the paper for settings and caveats):

- In six settings where standard LIME reports perfect top-feature repeatability, PA-LIME shows a mean of 0.575.
- After FGSM followed by protocol repair, PA-DeepLIFT and PA-IG reach the largest attribution-similarity curve areas (0.452 and 0.413), and mean within-PA rank agreement rises from 0.217 to 0.366.

## Repository layout

```
pa_xai/
  core/        schemas, constraint enforcement, protocol-valid baselines, result type
  lime/        ProtocolAwareLIME and its fuzzer
  shap/        ProtocolAwareSHAP
  ig/          ProtocolAwareIG
  deeplift/    ProtocolAwareDeepLIFT
  pcap/        packet and flow parsing, perturbation, constraints, semantic checker
experiments/
  commons/     shared config.yaml, data loading, models, standard explainers
  1/           benchmarking explanation quality: standard vs protocol-aware methods
  2/           adversarial robustness and explanation-aware attacks (FGSM/PGD, scaffolding)
  3/           feature interactions, cross-method consensus, expert alignment
  4/           XAI-driven feature selection vs statistical baselines
tests/
```

Each experiment folder has a `results/` directory with the summaries, metrics and plots we produced.

## Installation

Python 3.13 and [uv](https://docs.astral.sh/uv/) are the tested setup.

```bash
git clone https://github.com/CybearsecurityLab/pa-xai.git
cd pa-xai
uv sync
```

Platform notes:

- **Linux + NVIDIA GPU:** `uv sync` installs the CUDA 13 builds of PyTorch, CuPy and cuML. The experiments use the GPU (XGBoost `device: cuda`, mixed precision).
- **macOS (Apple silicon or Intel) and CPU-only Linux:** `uv sync` installs the generic wheels and skips the CUDA/cuML packages. The library and the unit tests run unchanged on CPU. The experiment scripts fall back to CPU XGBoost and plain NumPy when CUDA or CuPy is missing; expect full runs to be much slower than on a GPU.

Run the unit tests with:

```bash
uv run pytest
```

## Using the library

```python
import numpy as np
import torch
from pa_xai import ProtocolAwareLIME, ProtocolAwareIG, get_schema

schema = get_schema("CIC-IDS-2017")   # also NSL-KDD, UNSW-NB15, CSE-CIC-IDS2018

# `model` is a torch.nn.Module, `X_train` the training matrix, `x` one flow.
lime = ProtocolAwareLIME(schema)
res = lime.explain_instance(
    x,
    lambda X: torch.softmax(model(torch.tensor(X, dtype=torch.float32)), 1).detach().numpy(),
    num_samples=500,
    sigma=1.0,
)
print(res.attributions)

ig = ProtocolAwareIG(schema, model, X_train)
print(ig.explain_instance(x, n_steps=50).attributions)
```

For a custom feature set, build a `DatasetSchema` with a protocol feature, non-negative and protocol-specific features, discrete features and `HierarchicalConstraint`s (for example `pkt_max >= pkt_mean >= pkt_min`). `tests/test_pa_xai/test_integration.py` has a complete worked example for all four methods.

## Reproducing the experiments

### Data

The datasets are not redistributed. Download them from their original sources and place them under one directory:

| Dataset | Folder name expected by default |
|---|---|
| NSL-KDD | `nsl-kdd/` |
| CIC-IDS-2017 (`MachineLearningCVE` CSVs) | `cic-ids-2017/csv/MachineLearningCVE/` |
| UNSW-NB15 (CIC-augmented, `Data.csv` and `Label.csv`) | `cic_unsw-nb15_augmented_dataset/` |
| CSE-CIC-IDS2018 (processed traffic for ML) | `cse-cic-ids2018/Processed Traffic Data for ML Algorithms/` |

Set `data.data_root` in `experiments/commons/config.yaml` to that directory (default `data/`). The same file holds the global seed (42), model hyper-parameters and dataset list.

### Running

Each experiment is a resumable pipeline with phases:

```bash
uv run python experiments/1/main.py --datasets nsl-kdd                # train, explain, evaluate
uv run python experiments/2/main.py --phase adversarial               # scaffolding | adversarial | robustness
uv run python experiments/3/main.py --phase consensus
uv run python experiments/4/main.py --xai-mode both
```

Pass `--num-explain-samples 100` (experiments 1 and 3) or `--num-attack-samples` / `--num-robustness-samples` (experiment 2) for a quick smoke run. Experiment 1 writes standard-XAI results to `results/normal/` and PA-XAI results to `results/protocol-aware/`.

### Included results

The result files were generated before the engine fixes listed under "Changes since the paper runs" below. Runs that use string-encoded protocols (NSL-KDD, native UNSW-NB15) or protocol-gated features may differ slightly when rerun.

The `results/` folders hold the metrics, summary tables and plots generated by our runs. Intermediate consensus checkpoints and phase markers from experiment 3 are not tracked and are regenerated on a run. Full GPU runs over all four datasets take hours; the shipped files let you inspect the numbers without re-running.

## Changes since the paper runs

An audit of the engine after the experiments were run fixed these defects (regression tests in `tests/test_pa_xai/test_core/test_regressions.py`):

- **String-encoded protocol labels.** The constraint enforcer defaulted to the integer protocol numbers (TCP=6, UDP=17, ICMP=1) even for label-encoded schemas (TCP=0, UDP=1, ICMP=2). On NSL-KDD and native UNSW-NB15 this zeroed connection-only features for UDP flows and left them on ICMP flows. Defaults now follow the schema's encoding, and LIME and SHAP forward UDP and ICMP labels as well as TCP.
- **Derived features and discrete rounding.** Packets-per-second features were computed from packet counts before those counts were rounded, so the enforcer was not idempotent. Discrete features are now rounded before derived features are computed.
- **Protocol-valid baseline.** `get_protocol_valid_baseline` fell back to a benign flow of a different protocol when none matched, contrary to its documentation. It now raises `ValueError`. The `median_k` strategy also returned the unconstrained median; it now returns the enforced vector.
- **Integrated Gradients.** The protocol column is always treated as discrete, so IG never interpolates through it, even when a custom schema omits it from `discrete_features`.
- **PCAP neighbourhoods.** The unperturbed packet or flow is now row 0, which the LIME surrogate uses as the query, and the neighbourhood is built around the explained packet rather than all packets.
- **Schema/column mismatch.** Schemas index columns positionally. Enforcers and IG/DeepLIFT now raise `ValueError` when the data width differs from the schema, instead of silently constraining the wrong columns (the one-hot NSL-KDD layout produced by `experiments/commons/data_loader.py` is 100+ columns against a 41-column schema).
- **PCAP parsing.** Flow packet indices from stackforge were applied to a filtered packet list, so flows could pick up the wrong packets when the capture held non-IPv4 or non-TCP/UDP/ICMP packets. IPv4 flag validation now allows MF and treats only the reserved bit as invalid. A 0-d NumPy `sigma` no longer crashes the fuzzer, and a single-output `predict_fn` no longer breaks kernel-SHAP target selection.
- **Tree SHAP on CPU.** `_predict_target` imported CuPy unconditionally and failed without a GPU.

## Raw-space and protocol-valid modes

The constraint rules are in raw feature units. The experiment scripts, however, train on MinMax-scaled features, so the engine now accepts the fitted scaler and works in raw space internally. The new options are opt-in and default to the previous behaviour, so existing calls and the published results are unchanged.

```python
from pa_xai import ProtocolAwareLIME, ProtocolAwareSHAP, ProtocolAwareIG, ProtocolAwareDeepLIFT

lime = ProtocolAwareLIME(schema, X_train=X_scaled, scaler=scaler)             # sigma in scaled units
shap = ProtocolAwareSHAP(schema, predict_fn, X_scaled, y, backend="kernel", scaler=scaler)
ig   = ProtocolAwareIG(schema, model, X_scaled, y_train=y, protocol_valid=True, scaler=scaler)
dl   = ProtocolAwareDeepLIFT(schema, model, X_scaled, y_train=y, protocol_valid=True, scaler=scaler)
```

- `scaler`: any fitted affine scaler. Neighbourhoods and paths are repaired in raw units and the model sees scaled values.
- `protocol_valid=True` (IG, DeepLIFT): the baseline is the nearest benign flow of the explained flow's protocol, and IG repairs every path point with the constraint enforcer. Completeness then holds only approximately; `convergence_delta` reports the residual.
- Kernel SHAP repairs each coalition row under its own protocol instead of overwriting the protocol column, so the protocol feature can receive attribution.
- `protocol_matched_background=True` (SHAP): restricts the background to benign flows of the explained flow's protocol. The tree and deep backends do not enforce constraints and now warn about it; only the kernel backend confines queries to the rule-valid set.

## Known limitations

- The experiment scripts still use the old call pattern (scaled inputs, default baselines), so the stored results correspond to it.
- The NSL-KDD experiments use a one-hot layout that does not match the 41-column `NSL_KDD` schema. The new width check makes this fail loudly instead of constraining the wrong columns; a one-hot schema is still needed.
- `Init_Win_bytes_*` are clamped to [0, 65535] and zeroed for non-TCP flows, whereas CICFlowMeter encodes "absent" as -1.
- LIME's kernel uses Euclidean distance in the explainer's coordinates; on unscaled raw features with large ranges almost all weights underflow. Use the `scaler` option (scaled coordinates) in that case.

## Scope

- Constraints are rule-validity constraints declared by the user. The invariance result holds for the declared valid set; it does not certify that the set is complete, which is why the paper pairs PA-XAI with support modelling, raw-flow reconstruction and adaptive explanation attacks as complementary validation.
- The experiment folders contain more material than the workshop paper reports. Treat the paper as the reference for which results are claimed.

## Citation

```bibtex
@inproceedings{elmahmoud2026paxai,
  title     = {Protocol-Aware Auditing of Domain-Blind Feature Attribution in Network Intrusion Detection},
  author    = {El-Mahmoud, Emmanuelli and Orojo, Abanisenioluwa Kolawole and Rivas, Pablo and Leal, Erika},
  booktitle = {Latinx in AI (LXAI) Workshop at NeurIPS 2026},
  year      = {2026},
  url       = {https://openreview.net/forum?id=r2H8a949cn},
  note      = {OpenReview}
}
```

## Authors and affiliations

Baylor University (El-Mahmoud, Orojo), Marist College (Rivas), Tulane University (Leal).

## License

MIT, see [LICENSE](LICENSE).
