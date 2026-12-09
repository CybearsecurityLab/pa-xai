"""Configuration for Experiment 1: Quantitative Benchmarking of Explanation Quality.

Dataclass defaults serve as the canonical schema.  If ``config.yaml`` exists
next to this file the values in it **override** the defaults — so you can
tweak parameters without touching Python.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


# Exp1 results root (attributions + trained models live under here). Override via the
# PA_EXP1_RESULTS_ROOT environment variable so a scored wave run points at
# ``experiments/1/results/leakage_safe`` without editing any script; defaults to the legacy
# ``experiments/1/results`` so behavior is unchanged when unset. Mirrors PA_XAI_DATA_ROOT.
# NOTE: main.py hardcodes output_dir/models_dir immediately after load_config(), so this
# default only takes effect for the downstream/analysis scripts that use load_config()
# directly (which is exactly where a wrong root would silently regenerate attributions from
# legacy models).
_EXP1_RESULTS_ROOT = os.environ.get("PA_EXP1_RESULTS_ROOT", "experiments/1/results")


# ---------------------------------------------------------------------------
# Dataclass definitions (unchanged — used as types everywhere)
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    # Data root (per-dataset layout below). Override via the PA_XAI_DATA_ROOT
    # environment variable or config.yaml; defaults to ./data/cicresearch.ca.
    # CIC-IDS-2017 CSVs are extracted under CICDataset/CIC-IDS-2017/csv/MachineLearningCVE.
    data_root: Path = Path(os.environ.get("PA_XAI_DATA_ROOT", "data/cicresearch.ca"))
    nsl_kdd_dir: str = "NSL-KDD-Dataset"
    cic_ids_2017_dir: str = "CICDataset/CIC-IDS-2017"
    unsw_nb15_dir: str = "CIC-UNSW"
    cse_cic_ids2018_dir: str = "cse-cic-ids2018"
    cic_iiot_2025_dir: str = "cic-iiot-2025"
    # CIC-DDoS2019: CSV-01-12.zip (train day, 01-12/*.csv) + CSV-03-11.zip
    # (test day, 03-11/*.csv). Loader prefers an extracted dir if present, else
    # streams from the zips. Train/test are day-disjoint by construction.
    cicddos2019_dir: str = "cicddos2019"

    test_size: float = 0.2
    val_split: float = 0.1  # fraction of training data reserved for validation
    random_state: int = 42
    apply_smote: bool = True

    # Train/test split protocol.
    #   "leakage_safe" (default): global exact-duplicate removal followed by a
    #       per-class temporally-disjoint split (earliest 72% train / next 8%
    #       val / latest 20% test), plus CIC-2017 Flow-ID closure and UNSW
    #       timestamp recovery. Deterministic — random_state no longer affects
    #       partitioning (only SMOTE/model seeds).
    #   "legacy_random": the historical random stratified train_test_split,
    #       retained for the leakage-inflation A/B and as the disclosed UNSW
    #       fallback when the feature-join match rate is < 99%.
    split_mode: str = "leakage_safe"
    # When set, load_dataset writes a merge-safe split_manifest.json here.
    manifest_path: Path | None = None


@dataclass
class DNNConfig:
    hidden_layers: list[int] = field(default_factory=lambda: [1024, 768, 512])
    dropout_rate: float = 0.01
    learning_rate: float = 0.01
    batch_size: int = 8192
    epochs: int = 100
    early_stopping_patience: int = 10


@dataclass
class RFConfig:
    n_estimators: int = 100
    max_depth: int = 10
    min_samples_split: int = 2
    criterion: str = "gini"
    n_jobs: int = -1


@dataclass
class XGBConfig:
    n_estimators: int = 300
    max_depth: int = 8
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    n_jobs: int = -1
    tree_method: str = "hist"
    device: str = "cuda"


@dataclass
class CNNLSTMConfig:
    grid_size: int = 11
    hidden_size: int = 128
    num_lstm_layers: int = 1
    dropout: float = 0.5
    learning_rate: float = 0.001
    batch_size: int = 4096
    epochs: int = 100
    early_stopping_patience: int = 10


@dataclass
class CNNGRUConfig:
    input_channels: int = 1
    cnn_filters: int = 64
    cnn_kernel_size: int = 3
    pool_kernel_size: int = 2
    cnn_dropout: float = 0.5
    gru_hidden_size: int = 75
    gru_num_layers: int = 1
    gru_dropout: float = 0.5
    gru_input_size: int = 1
    fc_hidden_size: int = 128
    input_spatial_size: int = 11
    seq_len: int = 121
    learning_rate: float = 0.001
    batch_size: int = 4096
    epochs: int = 100
    early_stopping_patience: int = 10


@dataclass
class ExplainerConfig:
    shap_background_samples: int = 100
    # Summarise the benign SHAP background to k protocol-valid medoids before
    # explaining. Interventional Tree/Deep SHAP cost is linear in background
    # rows, so this is the primary PA-SHAP latency lever. None disables it.
    # SAFE DEFAULT = None (full background, medoid OFF). The medoid-quality
    # k-sweep (results/table1_validation) showed the quality-preserving k is
    # DATASET-DEPENDENT and often the full background: nsl-kdd passes at k=64
    # (DNN/RF) / k=32 (XGB), but CIC-IDS-2017 needs k=100 (=full) for ALL models
    # — medoid gives NO quality-preserving speedup there. Shipping a fixed k<100
    # would degrade CIC attributions (rho<0.95). So default OFF; enable medoid
    # per-dataset only where the k-sweep proves it preserves quality, and quote
    # SHAP latency at that dataset's passing k. The latency win on the un-helped
    # datasets comes from batching + cached explainers, not summarization.
    shap_background_summary_k: int | None = None
    lime_num_features: int = 10
    lime_num_samples: int = 2000
    lime_seed: int = 0          # per-instance stream base; see explainers.explain_lime
    lime_n_seeds: int = 10      # MAXIMUM seeds for a stochastic explainer; the loop
                                # stops earlier on a measured interval half-width.
                                # Scores per seed, then averaged, never one stream
    # PA-LIME batching: explain this many instances per batched predict_fn call.
    # Batching amortises the per-call model-invocation overhead (GPU launch +
    # transfer for NNs) that dominates per-instance LIME latency.
    lime_batch_instances: int = 128
    # Cap rows per forward pass inside a batched predict (bounds GPU memory).
    lime_predict_batch_size: int = 32768
    ig_n_steps: int = 200  # 200 = converged per scratchpad/ig_nsteps_sweep.json; residual <=0.05 worst-case UNSW; 50 was under-resolved there
    ig_internal_batch_size: int = 8192
    num_explain_samples: int = 10000
    cpu_fraction: float = 0.9
    # LIME stability tuning
    lime_auto_tune: bool = False
    lime_tune_candidates: list[int] = field(default_factory=lambda: [200, 500, 1000, 2000, 5000])
    lime_tune_n_repeats: int = 5
    lime_tune_stability_threshold: float = 0.85
    lime_tune_probe_samples: int = 10

    # CHILLI baseline (arXiv:2407.07521) — see docs/CHILLI_IMPL_SPEC.md
    chilli_num_samples: int = 2000            # = lime_num_samples: same query budget
    chilli_sigma: float = 0.5                 # used only when chilli_sigma_auto=False
    chilli_sigma_auto: bool = True            # per-(dataset,model) sweep, best proxy R^2
    chilli_sigma_grid: list[float] = field(
        default_factory=lambda: [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    )


@dataclass
class MetricConfig:
    faithfulness_k_values: list[int] = field(default_factory=lambda: [5, 10, 15])
    sparsity_thresholds: list[float] = field(
        default_factory=lambda: [i / 10 for i in range(11)]
    )
    efficiency_batch_size: int = 10000
    stability_runs: int = 3
    stability_top_k: int = 10
    completeness_num_corrupted: int = 500


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    dnn: DNNConfig = field(default_factory=DNNConfig)
    rf: RFConfig = field(default_factory=RFConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    cnn_lstm: CNNLSTMConfig = field(default_factory=CNNLSTMConfig)
    cnn_gru: CNNGRUConfig = field(default_factory=CNNGRUConfig)
    explainer: ExplainerConfig = field(default_factory=ExplainerConfig)
    metric: MetricConfig = field(default_factory=MetricConfig)
    output_dir: Path = Path(_EXP1_RESULTS_ROOT) / "normal"
    models_dir: Path = Path(_EXP1_RESULTS_ROOT)
    xai_mode: str = "n"
    seed: int = 42
    cpu_fraction: float = 0.9

    ALL_DATASETS: list[str] = field(
        default_factory=lambda: [
            "nsl-kdd",
            "cic-ids-2017",
            "unsw-nb15",
            "cse-cic-ids2018",
            "cic-iiot-2025",
        ]
    )


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------

_SECTION_TO_CLASS = {
    "data": DataConfig,
    "dnn": DNNConfig,
    "rf": RFConfig,
    "xgb": XGBConfig,
    "cnn_lstm": CNNLSTMConfig,
    "cnn_gru": CNNGRUConfig,
    "explainer": ExplainerConfig,
    "metric": MetricConfig,
}


def _apply_dict(obj, overrides: dict):
    """Set attributes on *obj* from *overrides*, converting Path fields."""
    for key, value in overrides.items():
        if not hasattr(obj, key):
            continue
        current = getattr(obj, key)
        if isinstance(current, Path):
            value = Path(value)
        setattr(obj, key, value)


def load_config(yaml_path: str | Path | None = None) -> ExperimentConfig:
    """Build an ExperimentConfig, optionally overlaying values from YAML.

    Resolution order:
      1. Dataclass defaults (this file).
      2. ``config.yaml`` next to this file (if it exists).
      3. Explicit *yaml_path* (if provided).
    """
    cfg = ExperimentConfig()

    # Auto-discover shared config.yaml in experiments/commons/
    default_yaml = Path(__file__).parent.parent / "commons" / "config.yaml"
    paths_to_try = [default_yaml]
    if yaml_path is not None:
        paths_to_try.append(Path(yaml_path))

    for path in paths_to_try:
        if not path.exists():
            continue
        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        # Top-level scalars
        if "seed" in raw:
            cfg.seed = raw["seed"]
        if "datasets" in raw:
            cfg.ALL_DATASETS = raw["datasets"]
        if "output_dir" in raw:
            cfg.output_dir = Path(raw["output_dir"])
        if "models_dir" in raw:
            cfg.models_dir = Path(raw["models_dir"])
        if "cpu_fraction" in raw:
            cfg.cpu_fraction = float(raw["cpu_fraction"])

        # Nested sections → matching dataclass attribute
        for section, cls in _SECTION_TO_CLASS.items():
            if section in raw and isinstance(raw[section], dict):
                _apply_dict(getattr(cfg, section), raw[section])

        # Models are nested under "models:" in the shared YAML
        if "models" in raw and isinstance(raw["models"], dict):
            model_map = {"dnn": "dnn", "rf": "rf", "xgb": "xgb",
                         "cnn_lstm": "cnn_lstm", "cnn_gru": "cnn_gru"}
            for yaml_key, attr_name in model_map.items():
                if yaml_key in raw["models"] and isinstance(raw["models"][yaml_key], dict):
                    _apply_dict(getattr(cfg, attr_name), raw["models"][yaml_key])

        # Experiment-1-specific overrides (output_dir, models_dir)
        if "experiment_1" in raw and isinstance(raw["experiment_1"], dict):
            exp1 = raw["experiment_1"]
            if "output_dir" in exp1:
                cfg.output_dir = Path(exp1["output_dir"])
            if "models_dir" in exp1:
                cfg.models_dir = Path(exp1["models_dir"])

    # F1: PA_EXP1_RESULTS_ROOT must WIN over any YAML output_dir/models_dir override.
    # The env-aware dataclass defaults (output_dir/models_dir under _EXP1_RESULTS_ROOT) are
    # applied first, but the shared experiments/commons/config.yaml carries an
    # ``experiment_1: {output_dir, models_dir: experiments/1/results}`` block (and a custom
    # --config could carry top-level output_dir/models_dir) that would otherwise silently
    # override the env root back to the legacy tree. That creates a split-brain: clean
    # attributions read/written under the env root, but models loaded from legacy_random —
    # corrupting every scored Phase-2 number. Re-assert the env root AFTER the YAML overlay so
    # it always wins. When the env var is unset (or empty), the YAML value stands untouched, so
    # legacy behavior is byte-identical (mirrors the DataConfig.data_root / PA_XAI_DATA_ROOT
    # pattern and the dataclass defaults above).
    _env_root = os.environ.get("PA_EXP1_RESULTS_ROOT")
    if _env_root:
        cfg.models_dir = Path(_env_root)
        cfg.output_dir = Path(_env_root) / "normal"

    # Propagate top-level cpu_fraction into ExplainerConfig so that
    # explainer code can read it without needing the full ExperimentConfig.
    cfg.explainer.cpu_fraction = cfg.cpu_fraction

    return cfg
