"""BenchmarkConfig for experiments/5 — the cross-method validity benchmark.

Reuses exp1's ``load_config`` for data-root / models-dir / explainer knobs so the
benchmark runs on the SAME leakage-safe artifacts (spec §0).  Adds only the benchmark
grid (datasets, paired-index sizes, seeds) and the TRUSTEE / DeepAID hyperparameters,
all frozen here and reported in the table notes.

Import path: exp1 modules are imported by adding ``experiments/1`` to sys.path (the exp1
convention already used across the repo), so ``load_config`` / ``load_dataset`` /
``models`` resolve identically to the rest of the campaign.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP1 = REPO_ROOT / "experiments" / "1"
EXP5 = REPO_ROOT / "experiments" / "5"
RESULTS = EXP5 / "results"
VENDOR = EXP5 / "vendor"

# exp1 on the path (config/load_config/load_dataset/models live there).
for _p in (str(EXP1), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# Vendored packages (trustee, deepaid_tabular) importable by qualified name.
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))


# D3 = the three protocol datasets with UDP audit sets (spec §2); nsl-kdd is the
# small smoke / appendix dataset (string-encoded protocol, tcp_only=["urgent"]).
D3 = ("cic-ids-2017", "cse-cic-ids2018", "unsw-nb15")
SMOKE_DATASET = "nsl-kdd"

# Frozen seed list — every stochastic adapter (LIME-family, CHILLI, TRUSTEE) runs these.
SEEDS = (0, 1, 2, 3, 4)


@dataclass
class TrusteeParams:
    """Package defaults, pinned + reported (spec §2.5)."""

    top_k: int = 10
    num_iter: int = 50
    num_stability_iter: int = 5
    num_samples: int = 2000
    train_size: float = 0.7


@dataclass
class DeepAIDParams:
    """DeepAID AE detector + reference-search hyperparameters (spec §2.6)."""

    # benign-only MLP autoencoder
    ae_hidden: tuple = (64, 32)          # encoder widths; decoder mirrors
    ae_bottleneck: int = 16
    ae_epochs: int = 30
    ae_batch_size: int = 512
    ae_lr: float = 1e-3
    ae_threshold_pct: float = 95.0       # thres = pct-ile benign recon error on val
    # reference search (TabularAID.forward defaults)
    steps: int = 500
    lr: float = 1.0
    k: int = 5                           # interpretation dimensions (caps RRA@15 at 5/6)
    eps: float = 0.01
    lbd: float = 0.001
    ref_min: float = 0.0                 # primary cell: authors' [0,1] box bounds
    ref_max: float = 1.0                 # (unbounded MIN/MAX=-inf/inf noted in extras)
    device: str = "cpu"                  # smoke pins CPU; scored run may use one L40


@dataclass
class BenchmarkConfig:
    datasets: tuple = D3
    n_anchors: int = 1000
    n_udp_min: int = 500                 # top-up target for the UDP audit set
    n_timing: int = 100                  # first-N anchors for the latency protocol
    seeds: tuple = SEEDS
    index_seed: int = 20260802           # freeze-day seed for benchmark_indices.npz
    query_reservoir_capacity: int = 200_000
    trustee: TrusteeParams = field(default_factory=TrusteeParams)
    deepaid: DeepAIDParams = field(default_factory=DeepAIDParams)

    # Method registry — row label -> (adapter module, class, supported models).
    # "AE" is the DeepAID native-detector pseudo-model.
    def method_registry(self) -> dict:
        return {
            "PA-LIME":     ("pa", "PALimeAdapter", frozenset({"DNN", "RF", "XGB"})),
            "PA-SHAP":     ("pa", "PAShapAdapter", frozenset({"DNN", "RF", "XGB"})),
            "PA-IG":       ("pa", "PAIGAdapter", frozenset({"DNN"})),
            "PA-DeepLIFT": ("pa", "PADeepLiftAdapter", frozenset({"DNN"})),
            "std-LIME":    ("std", "StdLimeAdapter", frozenset({"DNN", "RF", "XGB"})),
            "std-SHAP":    ("std", "StdShapAdapter", frozenset({"DNN", "RF", "XGB"})),
            "CHILLI":      ("chilli", "ChilliAdapter", frozenset({"DNN", "RF", "XGB"})),
            "TRUSTEE":     ("trustee_adapter", "TrusteeAdapter", frozenset({"DNN", "RF", "XGB"})),
            "DeepAID":     ("deepaid", "DeepAIDAdapter", frozenset({"AE", "DNN"})),
        }


def load_exp1_config():
    """Return exp1's ExperimentConfig (data-root / models-dir / explainer knobs)."""
    from config import load_config  # exp1/config.py, on sys.path above
    return load_config()
