#!/usr/bin/env python3
"""Experiment 4b: JOINT Dimensionality-Reduction x Adversarial-Robustness.

Addresses the concern that "the dimensionality reduction cannot be
analyzed independently of the adversarial robustness, the two factors are
co-dependent", and their Fig-4 criticism that PA-guided reduction may be WORSE
than conventional reduction on the compression-vs-fidelity axis.

This driver is a NEW, self-contained module. It IMPORTS (never edits):
  * experiments/commons/data_loader.py + experiments/1/config.py  (data)
  * experiments/2/attacks.py                                       (FGSM/PGD)
  * experiments/2/pa_constraints.py                                (PA projector)
  * pa_xai.*                                                       (PA-IG, schema)
It deliberately does NOT import experiments/4/models.py (that module imports
cuML at top level and is GPU-only); a small CPU-friendly MLP is defined here so
the whole pipeline runs on CPU for smoke tests.

Protocol (per (reduction-method, compression-level k)):
  1. Rank features 3 ways:
       (a) PA-XAI-guided   -> global |PA-IG| importance   (protocol-aware)
       (b) standard-XAI     -> global |IG| importance      (vanilla Captum IG)
       (c) conventional     -> Mutual Information, PCA-variance loadings
  2. Keep the top-k% features, RETRAIN the classifier on the reduced set,
     record clean detection fidelity (F1 / accuracy) and the delta vs the
     full-feature model -> the compression-vs-fidelity axis (old Fig 4).
  3. THE NEW AXIS: on each reduced-feature model run the constrained FGSM/PGD
     attack from experiments/2 (under the PA constraint projector) and record
     adversarial robustness (accuracy-under-attack + attack success rate).
  4. Emit joint records: every (method, k) point carries BOTH compression
     fidelity AND robustness, so PA vs conventional can be compared honestly on
     the co-dependent view. No PA bias is built in: if PA compresses worse, the
     fidelity columns will show it.

Usage (smoke test, CPU):
    uv run --no-sync python experiments/4/exp_dimreduction_robustness.py \
        --dataset nsl-kdd --model dnn \
        --methods pa-ig ig mutual_info pca \
        --k-values 0.2 0.5 --n-attack-samples 200 --seeds 0 \
        --subsample 2000 --epochs 8 --cpu --smoke

Full experiment (one dataset/model per GPU job -- orchestrated separately):
    uv run --no-sync python experiments/4/exp_dimreduction_robustness.py \
        --dataset cic-ids-2017 --model dnn \
        --methods pa-ig ig mutual_info pca \
        --k-values 0.1 0.2 0.3 0.5 --n-attack-samples 1000 \
        --seeds 0 1 2 --epsilon 0.1
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# --- Path wiring: commons (data_loader/config_loader), exp1 (config), exp2 ---
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_COMMONS_DIR = os.path.join(_THIS_DIR, "..", "commons")
_EXP1_DIR = os.path.join(_THIS_DIR, "..", "1")
_EXP2_DIR = os.path.join(_THIS_DIR, "..", "2")
# Prepend so the resulting search order is [exp1, commons, exp2]: exp1's config.py
# must win the bare `config` import (exp2 also has a module named config.py, which
# it loads itself via importlib -- it does not need to be earlier on sys.path).
for _d in (_EXP2_DIR, _COMMONS_DIR, _EXP1_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

# exp1 config provides DataConfig; data_loader does `from config import DataConfig`
from config import DataConfig  # noqa: E402  (resolves to experiments/1/config.py)
from data_loader import load_dataset  # noqa: E402  (experiments/commons/data_loader.py)

# exp2 attack primitives + PA constraint projector (reused, not edited)
import attacks as exp2_attacks  # noqa: E402  (experiments/2/attacks.py)
from pa_constraints import (  # noqa: E402  (experiments/2/pa_constraints.py)
    DATASET_SCHEMA_MAP,
    make_pa_constraint_projector,
)

# pa_xai protocol-aware IG + schema alignment (CPU-safe)
from pa_xai import ProtocolAwareIG, get_schema  # noqa: E402
from pa_xai.core.alignment import align_schema, tcp_label_value_for  # noqa: E402
from pa_xai.core.schemas import TCP_PROTOCOL_INT  # noqa: E402

from captum.attr import IntegratedGradients  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("exp4_dimred_robustness")

METHOD_CATEGORY = {
    "pa-ig": "pa-xai-guided",
    "ig": "standard-xai-guided",
    "mutual_info": "conventional",
    "pca": "conventional",
}


# ---------------------------------------------------------------------------
# JSON serialization helper
# ---------------------------------------------------------------------------

def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# ---------------------------------------------------------------------------
# CPU-friendly MLP classifier (ReLU MLP; ReLU is required by the attacks and
# by ProtocolAwareIG's assumptions). Deliberately small for smoke runs.
# ---------------------------------------------------------------------------

class SmallMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden=(256, 128), dropout=0.01):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def _build_model(model_name: str, input_dim: int, num_classes: int, hidden) -> nn.Module:
    if model_name == "dnn":
        return SmallMLP(input_dim, num_classes, hidden=hidden)
    raise ValueError(
        f"model '{model_name}' not supported by this CPU driver "
        f"(only 'dnn'; the constrained FGSM/PGD attack requires a differentiable "
        f"torch model)."
    )


def train_model(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    device: torch.device,
    epochs: int, lr: float, batch_size: int, seed: int,
) -> nn.Module:
    """Train a torch classifier on CPU/GPU with early stopping on val loss."""
    torch.manual_seed(seed)
    model = model.to(device)
    Xtr = torch.tensor(X_train, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_train, dtype=torch.long, device=device)
    Xva = torch.tensor(X_val, dtype=torch.float32, device=device)
    yva = torch.tensor(y_val, dtype=torch.long, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    n = len(Xtr)

    best_val = float("inf")
    best_state = None
    patience, bad = 5, 0
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xva), yva).item()
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        batch = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        out.append(model(batch).argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def eval_fidelity(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device) -> dict:
    preds = predict(model, X, device)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "f1_weighted": float(f1_score(y, preds, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y, preds, average="macro", zero_division=0)),
    }


# ---------------------------------------------------------------------------
# Feature ranking methods -> global importance vector (len = n_features)
# ---------------------------------------------------------------------------

def rank_mutual_info(X_train, y_train, rng, max_samples=20000) -> np.ndarray:
    if len(X_train) > max_samples:
        idx = rng.choice(len(X_train), max_samples, replace=False)
        Xs, ys = X_train[idx], y_train[idx]
    else:
        Xs, ys = X_train, y_train
    seed = int(rng.integers(0, 2**31 - 1))
    return mutual_info_classif(Xs, ys, random_state=seed, n_jobs=-1)


def rank_pca(X_train, variance_threshold=0.95) -> np.ndarray:
    n_components = min(X_train.shape[0], X_train.shape[1])
    pca = PCA(n_components=n_components)
    pca.fit(X_train)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_retain = min(int(np.searchsorted(cumvar, variance_threshold) + 1), n_components)
    loadings = np.abs(pca.components_[:n_retain, :])
    return np.max(loadings, axis=0)


def rank_ig_standard(model, X_sample, device, n_steps=32) -> np.ndarray:
    """Vanilla Integrated Gradients global importance (mean |attr|), zero baseline."""
    model.eval()
    ig = IntegratedGradients(model)
    X = torch.tensor(X_sample, dtype=torch.float32, device=device)
    with torch.no_grad():
        targets = model(X).argmax(1)
    baseline = torch.zeros_like(X)
    attr = ig.attribute(X, baselines=baseline, target=targets, n_steps=n_steps)
    return np.mean(np.abs(attr.detach().cpu().numpy()), axis=0)


def rank_pa_ig(model, schema, X_train_bg, X_sample, device, n_steps=32, scaler=None) -> np.ndarray:
    """Protocol-aware IG global importance (mean |attr|).

    Uses pa_xai.ProtocolAwareIG: per-class protocol-valid near-zero baselines +
    sequential (discrete-aware) integration path. Importance is aggregated over
    a sample of instances.  The scaler is threaded through so the explainer
    round-trips the protocol column to RAW units for baseline-hardening
    (X_train_bg / X_sample arrive MinMax-scaled).
    """
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    explainer = ProtocolAwareIG(
        schema, model, X_train_bg, use_softmax=True,
        scaler=scaler, tcp_label_value=tcp_label_value,
    )
    attrs = np.empty((len(X_sample), X_sample.shape[1]), dtype=np.float32)
    for i, row in enumerate(X_sample):
        res = explainer.explain_instance(row, n_steps=n_steps)
        attrs[i] = res.attributions
    return np.mean(np.abs(attrs), axis=0)


def compute_ranking(
    method: str,
    dataset,
    model: nn.Module,
    schema,
    device: torch.device,
    rng,
    ig_sample: int,
    ig_steps: int,
) -> np.ndarray:
    """Return descending-importance feature indices for a method."""
    Xtr, ytr = dataset.X_train, dataset.y_train
    if method == "mutual_info":
        importance = rank_mutual_info(Xtr, ytr, rng)
    elif method == "pca":
        importance = rank_pca(Xtr)
    elif method in ("ig", "pa-ig"):
        n = min(ig_sample, len(Xtr))
        idx = rng.choice(len(Xtr), n, replace=False)
        X_sample = Xtr[idx]
        if method == "ig":
            importance = rank_ig_standard(model, X_sample, device, n_steps=ig_steps)
        else:
            bg_n = min(2000, len(Xtr))
            bg_idx = rng.choice(len(Xtr), bg_n, replace=False)
            if schema is None:
                raise ValueError(
                    "pa-ig requires a pa_xai schema but none exists for this dataset"
                )
            importance = rank_pa_ig(model, schema, Xtr[bg_idx], X_sample, device,
                                    n_steps=ig_steps, scaler=dataset.scaler)
    else:
        raise ValueError(f"Unknown ranking method: {method}")
    return np.argsort(importance)[::-1]  # descending


# ---------------------------------------------------------------------------
# Robustness: constrained FGSM/PGD on a reduced-feature model
# ---------------------------------------------------------------------------

class _ScalerSubset:
    """Minimal scaler view exposing data_min_/data_max_ for a feature subset.

    make_pa_constraint_projector only reads scaler.data_min_ and data_max_, so a
    sliced view is sufficient to build a projector for the reduced feature space.
    """

    def __init__(self, scaler, indices):
        self.data_min_ = np.asarray(scaler.data_min_)[indices]
        self.data_max_ = np.asarray(scaler.data_max_)[indices]


def build_reduced_projector(dataset, selected_idx, device):
    """PA constraint projector restricted to the reduced feature subset.

    The schema is aligned BY NAME to the reduced column names, so constraints
    referencing dropped features are discarded (align_schema/DatasetSchema
    behaviour). Returns None if the dataset has no schema.
    """
    if dataset.dataset_name not in DATASET_SCHEMA_MAP:
        return None, False
    reduced_names = [dataset.feature_names[i] for i in selected_idx]
    scaler_subset = _ScalerSubset(dataset.scaler, selected_idx)
    projector = make_pa_constraint_projector(
        dataset.dataset_name, scaler_subset, device, feature_names=reduced_names,
    )
    return projector, projector is not None


def measure_robustness(
    model: nn.Module,
    X_attack: np.ndarray,
    y_attack: np.ndarray,
    epsilon: float,
    pgd_steps: int,
    pgd_step_factor: float,
    device: torch.device,
    projector,
) -> dict:
    """Run constrained FGSM + PGD and report accuracy-under-attack + success rate.

    attack success rate = fraction of samples correctly classified on clean input
    that flip to an incorrect class after the attack (untargeted evasion).
    """
    preds_clean = predict(model, X_attack, device)
    correct_clean = preds_clean == y_attack
    clean_acc = float(correct_clean.mean())

    def _one(attack_name: str, X_adv: np.ndarray) -> dict:
        preds_adv = predict(model, X_adv, device)
        adv_acc = float((preds_adv == y_attack).mean())
        # success only counted where the clean prediction was correct
        denom = int(correct_clean.sum())
        flipped = int(((preds_adv != y_attack) & correct_clean).sum())
        success = float(flipped / denom) if denom > 0 else 0.0
        linf = float(np.max(np.abs(X_adv - X_attack))) if len(X_adv) else 0.0
        return {
            "adv_accuracy": adv_acc,
            "attack_success_rate": success,
            "linf": linf,
        }

    X_fgsm = exp2_attacks.fgsm_attack(model, X_attack, y_attack, epsilon, device, projector)
    step_size = pgd_step_factor * epsilon / pgd_steps
    X_pgd = exp2_attacks.pgd_attack(
        model, X_attack, y_attack, epsilon, step_size, pgd_steps, device, projector,
    )

    return {
        "epsilon": epsilon,
        "constrained": projector is not None,
        "clean_accuracy_attack_subset": clean_acc,
        "fgsm": _one("fgsm", X_fgsm),
        "pgd": _one("pgd", X_pgd),
    }


# ---------------------------------------------------------------------------
# One (method, k, seed) point
# ---------------------------------------------------------------------------

def run_point(
    dataset,
    method: str,
    ranked_idx: np.ndarray,
    k_frac: float,
    full_metrics: dict,
    args,
    device: torch.device,
    seed: int,
    X_attack_full: np.ndarray,
    y_attack: np.ndarray,
) -> dict:
    n_features = dataset.X_train.shape[1]
    n_keep = max(1, int(np.ceil(k_frac * n_features)))
    selected = np.sort(ranked_idx[:n_keep])

    Xtr = dataset.X_train[:, selected]
    Xva = dataset.X_val[:, selected]
    Xte = dataset.X_test[:, selected]

    model = _build_model(args.model, len(selected), dataset.num_classes, tuple(args.hidden))
    model = train_model(
        model, Xtr, dataset.y_train, Xva, dataset.y_val,
        device, args.epochs, args.lr, args.batch_size, seed,
    )

    clean = eval_fidelity(model, Xte, dataset.y_test, device)
    fidelity_vs_full = {
        "f1_weighted_delta": clean["f1_weighted"] - full_metrics["f1_weighted"],
        "accuracy_delta": clean["accuracy"] - full_metrics["accuracy"],
        "f1_weighted_retention": (
            clean["f1_weighted"] / full_metrics["f1_weighted"]
            if full_metrics["f1_weighted"] > 0 else 0.0
        ),
    }

    projector, constrained = build_reduced_projector(dataset, selected, device)
    X_attack = X_attack_full[:, selected]
    robustness = measure_robustness(
        model, X_attack, y_attack, args.epsilon,
        args.pgd_steps, args.pgd_step_factor, device, projector,
    )

    return {
        "method": method,
        "category": METHOD_CATEGORY.get(method, "unknown"),
        "k_fraction": k_frac,
        "n_features_original": n_features,
        "n_features_selected": int(len(selected)),
        "compression_ratio": 1.0 - len(selected) / n_features,
        "seed": seed,
        "clean": clean,
        "fidelity_vs_full": fidelity_vs_full,
        "robustness": robustness,
        "constrained_attack": constrained,
        "selected_feature_names": [dataset.feature_names[i] for i in selected],
    }


# ---------------------------------------------------------------------------
# Aggregation across seeds
# ---------------------------------------------------------------------------

def _mean_ci(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    if len(arr) > 1:
        std = float(arr.std(ddof=1))
        ci95 = 1.96 * std / np.sqrt(len(arr))
    else:
        std, ci95 = 0.0, 0.0
    return {"mean": mean, "std": std, "ci95": ci95, "n": len(arr)}


def aggregate(records: list[dict]) -> list[dict]:
    """Aggregate per-(method,k) across seeds with mean+/-CI on key axes."""
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        groups.setdefault((r["method"], r["k_fraction"]), []).append(r)

    out = []
    for (method, k), recs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        out.append({
            "method": method,
            "category": recs[0]["category"],
            "k_fraction": k,
            "n_features_selected": recs[0]["n_features_selected"],
            "compression_ratio": recs[0]["compression_ratio"],
            "n_seeds": len(recs),
            "clean_f1_weighted": _mean_ci([r["clean"]["f1_weighted"] for r in recs]),
            "clean_accuracy": _mean_ci([r["clean"]["accuracy"] for r in recs]),
            "f1_retention_vs_full": _mean_ci(
                [r["fidelity_vs_full"]["f1_weighted_retention"] for r in recs]
            ),
            "fgsm_adv_accuracy": _mean_ci([r["robustness"]["fgsm"]["adv_accuracy"] for r in recs]),
            "pgd_adv_accuracy": _mean_ci([r["robustness"]["pgd"]["adv_accuracy"] for r in recs]),
            "fgsm_attack_success": _mean_ci(
                [r["robustness"]["fgsm"]["attack_success_rate"] for r in recs]
            ),
            "pgd_attack_success": _mean_ci(
                [r["robustness"]["pgd"]["attack_success_rate"] for r in recs]
            ),
            "constrained_attack": recs[0]["constrained_attack"],
        })
    return out


def print_joint_table(aggregated: list[dict], full_metrics: dict):
    logger.info("=" * 110)
    logger.info("JOINT (compression x fidelity x robustness) SUMMARY")
    logger.info(
        f"Full-feature reference: F1w={full_metrics['f1_weighted']:.4f} "
        f"Acc={full_metrics['accuracy']:.4f}"
    )
    logger.info("-" * 110)
    logger.info(
        f"{'method':<12}{'cat':<20}{'k%':>5}{'#feat':>7}"
        f"{'cleanF1':>10}{'F1ret':>8}{'PGDacc':>9}{'PGDsucc':>9}{'FGSMsucc':>10}"
    )
    for a in aggregated:
        logger.info(
            f"{a['method']:<12}{a['category']:<20}"
            f"{int(a['k_fraction']*100):>5}{a['n_features_selected']:>7}"
            f"{a['clean_f1_weighted']['mean']:>10.4f}"
            f"{a['f1_retention_vs_full']['mean']:>8.3f}"
            f"{a['pgd_adv_accuracy']['mean']:>9.4f}"
            f"{a['pgd_attack_success']['mean']:>9.4f}"
            f"{a['fgsm_attack_success']['mean']:>10.4f}"
        )
    logger.info("=" * 110)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True,
                   choices=["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018", "cic-iiot-2025"])
    p.add_argument("--model", default="dnn", choices=["dnn"],
                   help="downstream classifier (only 'dnn' supported: attacks need a torch model)")
    p.add_argument("--methods", nargs="+", default=["pa-ig", "ig", "mutual_info", "pca"],
                   choices=list(METHOD_CATEGORY.keys()))
    p.add_argument("--k-values", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5],
                   help="fractions of features to KEEP")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n-attack-samples", type=int, default=1000)
    p.add_argument("--epsilon", type=float, default=0.1, help="L-inf attack budget")
    p.add_argument("--pgd-steps", type=int, default=20)
    p.add_argument("--pgd-step-factor", type=float, default=2.5)
    p.add_argument("--ig-sample", type=int, default=512, help="instances aggregated for IG/PA-IG importance")
    p.add_argument("--ig-steps", type=int, default=32)
    p.add_argument("--hidden", nargs="+", type=int, default=[256, 128])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--subsample", type=int, default=None,
                   help="cap total rows loaded (smoke tests); stratification approximate")
    p.add_argument("--no-smote", action="store_true")
    p.add_argument("--cpu", action="store_true", help="force CPU")
    p.add_argument("--smoke", action="store_true", help="smoke-test mode (marks output)")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def _subsample_dataset(dataset, cap: int, seed: int):
    """Approximately cap training rows (smoke tests) -- keeps val/test small too."""
    rng = np.random.default_rng(seed)

    def _cap(X, y, n):
        if len(X) <= n:
            return X, y
        idx = rng.choice(len(X), n, replace=False)
        return X[idx], y[idx]

    dataset.X_train, dataset.y_train = _cap(dataset.X_train, dataset.y_train, cap)
    dataset.X_val, dataset.y_val = _cap(dataset.X_val, dataset.y_val, max(200, cap // 5))
    dataset.X_test, dataset.y_test = _cap(dataset.X_test, dataset.y_test, max(200, cap // 5))
    return dataset


def main():
    args = parse_args()
    device = torch.device("cpu") if (args.cpu or not torch.cuda.is_available()) else torch.device("cuda")
    logger.info(f"Device: {device}")
    logger.info(f"Dataset={args.dataset} model={args.model} methods={args.methods} "
                f"k={args.k_values} seeds={args.seeds} eps={args.epsilon}")

    data_config = DataConfig()
    if args.no_smote:
        data_config.apply_smote = False

    dataset = load_dataset(args.dataset, data_config)
    if args.subsample is not None:
        dataset = _subsample_dataset(dataset, args.subsample, args.seeds[0])
    n_features = dataset.X_train.shape[1]
    logger.info(f"Loaded {args.dataset}: train={dataset.X_train.shape}, "
                f"test={dataset.X_test.shape}, classes={dataset.num_classes}, features={n_features}")

    # Protocol-aware schema aligned to the FULL data columns (for PA-IG ranking).
    schema = None
    if args.dataset in DATASET_SCHEMA_MAP:
        schema = align_schema(get_schema(DATASET_SCHEMA_MAP[args.dataset]), dataset.feature_names)
        logger.info(f"Aligned pa_xai schema '{DATASET_SCHEMA_MAP[args.dataset]}' to data columns.")
    elif "pa-ig" in args.methods:
        logger.warning(f"No schema for {args.dataset}; dropping 'pa-ig' method.")
        args.methods = [m for m in args.methods if m != "pa-ig"]

    # Fixed attack sample (shared across methods/k for comparability).
    attack_rng = np.random.default_rng(args.seeds[0])
    n_attack = min(args.n_attack_samples, len(dataset.X_test))
    attack_idx = attack_rng.choice(len(dataset.X_test), n_attack, replace=False)
    X_attack_full = dataset.X_test[attack_idx]
    y_attack = dataset.y_test[attack_idx]

    all_records: list[dict] = []
    full_metrics_seeds: list[dict] = []

    for seed in args.seeds:
        logger.info(f"\n===== SEED {seed} =====")
        np.random.seed(seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        # Full-feature reference model (fidelity denominator + ranking model).
        t0 = time.time()
        full_model = _build_model(args.model, n_features, dataset.num_classes, tuple(args.hidden))
        full_model = train_model(
            full_model, dataset.X_train, dataset.y_train, dataset.X_val, dataset.y_val,
            device, args.epochs, args.lr, args.batch_size, seed,
        )
        full_metrics = eval_fidelity(full_model, dataset.X_test, dataset.y_test, device)
        full_metrics_seeds.append(full_metrics)
        logger.info(f"  Full-feature model trained in {time.time()-t0:.1f}s "
                    f"(F1w={full_metrics['f1_weighted']:.4f} Acc={full_metrics['accuracy']:.4f})")

        # Rankings (computed once per seed, on the full-feature model).
        rankings: dict[str, np.ndarray] = {}
        for method in args.methods:
            t1 = time.time()
            rankings[method] = compute_ranking(
                method, dataset, full_model, schema, device, rng,
                args.ig_sample, args.ig_steps,
            )
            logger.info(f"  ranking[{method}] computed in {time.time()-t1:.1f}s "
                        f"(top5={[dataset.feature_names[i] for i in rankings[method][:5]]})")

        # (method, k) points.
        for method in args.methods:
            for k_frac in args.k_values:
                t2 = time.time()
                rec = run_point(
                    dataset, method, rankings[method], k_frac, full_metrics,
                    args, device, seed, X_attack_full, y_attack,
                )
                all_records.append(rec)
                r = rec["robustness"]
                logger.info(
                    f"  [{method} k={int(k_frac*100)}% n={rec['n_features_selected']}] "
                    f"cleanF1={rec['clean']['f1_weighted']:.4f} "
                    f"PGDacc={r['pgd']['adv_accuracy']:.4f} "
                    f"PGDsucc={r['pgd']['attack_success_rate']:.4f} "
                    f"constrained={rec['constrained_attack']} ({time.time()-t2:.1f}s)"
                )

    # Aggregate + reference.
    full_ref = {
        "f1_weighted": float(np.mean([m["f1_weighted"] for m in full_metrics_seeds])),
        "accuracy": float(np.mean([m["accuracy"] for m in full_metrics_seeds])),
    }
    aggregated = aggregate(all_records)
    print_joint_table(aggregated, full_ref)

    out_dir = Path(args.output_dir) if args.output_dir else Path(_THIS_DIR) / "results" / "dimred_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_{args.model}" + ("_smoke" if args.smoke else "")
    payload = {
        "config": {
            "dataset": args.dataset, "model": args.model, "methods": args.methods,
            "k_values": args.k_values, "seeds": args.seeds, "epsilon": args.epsilon,
            "pgd_steps": args.pgd_steps, "n_attack_samples": n_attack,
            "n_features_original": n_features, "subsample": args.subsample,
            "smote": data_config.apply_smote, "smoke": args.smoke,
            "hidden": args.hidden, "epochs": args.epochs,
        },
        "full_feature_reference": full_ref,
        "records": all_records,
        "joint_summary": aggregated,
    }
    out_path = out_dir / f"{tag}_results.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    logger.info(f"\nResults written to {out_path}")
    logger.info(f"Joint records: {len(all_records)} across "
                f"{len(args.methods)} methods x {len(args.k_values)} k x {len(args.seeds)} seeds")


if __name__ == "__main__":
    main()
