#!/usr/bin/env python3
"""KernelSHAP-vs-TreeSHAP ablation for the tree models (RF / XGB).

a reviewer asked for a more comprehensive comparison across XAI methods.
The main SHAP results for tree models use the exact, fast **TreeSHAP**
estimator.  This ablation additionally computes the model-agnostic
**KernelSHAP** estimator on the same instances and reports:

  * attribution agreement  — mean per-sample Spearman rank correlation and
    mean top-k Jaccard overlap between the two estimators, and
  * latency                — wall-clock time per sample for each.

It is reported alongside the main SHAP results, not as a replacement.

Usage
-----
    uv run --no-sync python experiments/1/kernelshap_ablation.py \
        --dataset nsl-kdd --model rf --num-samples 100

    # Use models already trained under results/<mode>/models, else it trains
    # a fresh model on the loaded dataset.
    uv run --no-sync python experiments/1/kernelshap_ablation.py \
        --dataset nsl-kdd --model xgb --use-saved
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from _results_root import results_root

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config
from data_loader import load_dataset
from explainers import _fix_xgb_base_score, explain_shap_rf
from models import RFWrapper, XGBWrapper, load_models, train_rf, train_xgb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("kernelshap_ablation")
logging.getLogger("shap").setLevel(logging.WARNING)


def _predicted_class_attrs(shap_values, preds: np.ndarray) -> np.ndarray:
    """Extract the predicted-class attribution row per sample.

    Handles both the list-of-(N,D) (one per class) and (N,D,C) ndarray SHAP
    output layouts, mirroring explainers.explain_shap_rf.
    """
    n = len(preds)
    if isinstance(shap_values, list):
        stacked = np.stack(shap_values, axis=0)  # (C, N, D)
        return stacked[preds, np.arange(n)]
    arr = np.asarray(shap_values)
    if arr.ndim == 3:  # (N, D, C)
        return arr[np.arange(n), :, preds]
    return arr


def _kernel_shap(predict_fn, X_explain, X_background, preds):
    """Compute KernelSHAP predicted-class attributions and elapsed time."""
    import shap

    logger.info(f"  KernelSHAP on {len(X_explain)} samples "
                f"(background={len(X_background)})")
    explainer = shap.KernelExplainer(predict_fn, X_background)
    start = time.time()
    shap_values = explainer.shap_values(X_explain, silent=True)
    elapsed = time.time() - start
    return _predicted_class_attrs(shap_values, preds), elapsed


def _agreement(tree_attr: np.ndarray, kernel_attr: np.ndarray, top_k: int) -> dict:
    """Per-sample Spearman correlation and top-k Jaccard between estimators."""
    from scipy.stats import spearmanr

    n, d = tree_attr.shape
    k = min(top_k, d)
    spearmans = []
    jaccards = []
    for i in range(n):
        a, b = tree_attr[i], kernel_attr[i]
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            rho = float("nan")
        else:
            rho = spearmanr(a, b).correlation
        if rho is not None and not np.isnan(rho):
            spearmans.append(rho)

        top_a = set(np.argsort(np.abs(a))[::-1][:k].tolist())
        top_b = set(np.argsort(np.abs(b))[::-1][:k].tolist())
        union = top_a | top_b
        jaccards.append(len(top_a & top_b) / len(union) if union else float("nan"))

    return {
        "spearman_mean": float(np.nanmean(spearmans)) if spearmans else float("nan"),
        "spearman_std": float(np.nanstd(spearmans)) if spearmans else float("nan"),
        "topk_jaccard_mean": float(np.nanmean(jaccards)),
        "topk_jaccard_std": float(np.nanstd(jaccards)),
        "top_k": k,
        "n_samples_scored": len(spearmans),
    }


def run_ablation(
    dataset_name: str,
    model_type: str,
    num_samples: int,
    background: int,
    top_k: int,
    use_saved: bool,
    output_path: Path | None,
) -> dict:
    config = load_config()
    # Route XGB to CPU when this host has no usable GPU so the ablation runs
    # on either queue (the main experiment keeps the YAML-configured device).
    import torch
    if not torch.cuda.is_available():
        config.xgb.device = "cpu"
        config.xgb.tree_method = "hist"
    dataset = load_dataset(dataset_name, config.data)

    # ── Obtain the tree model ──────────────────────────────────────────
    model = None
    wrapper = None
    if use_saved:
        models_dir = results_root()
        _, rf_model, xgb_model, xgb_label_map = load_models(
            models_dir, dataset_name, dataset.X_train.shape[1],
            dataset.num_classes, config.dnn, torch_device(), models=[model_type], expected_split_mode=dataset.split_info.get("split_mode"),
        )
        if model_type == "rf" and rf_model is not None:
            model = rf_model
            wrapper = RFWrapper(model, num_classes=dataset.num_classes)
        elif model_type == "xgb" and xgb_model is not None:
            model = xgb_model
            wrapper = XGBWrapper(model, num_classes=dataset.num_classes, label_map=xgb_label_map)
        if model is None:
            logger.warning("  No saved %s model found; training a fresh one", model_type)

    if model is None:
        if model_type == "rf":
            model, wrapper, _ = train_rf(dataset, config.rf)
        elif model_type == "xgb":
            model, wrapper, _ = train_xgb(dataset, config.xgb)
        else:
            raise ValueError(f"model must be 'rf' or 'xgb', got {model_type!r}")

    # ── Sample the instances to explain ────────────────────────────────
    rng = np.random.RandomState(42)
    n = min(num_samples, len(dataset.X_test))
    idx = rng.choice(len(dataset.X_test), size=n, replace=False)
    X_explain = dataset.X_test[idx]

    bg_idx = rng.choice(len(dataset.X_train), size=min(background, len(dataset.X_train)), replace=False)
    X_background = dataset.X_train[bg_idx]

    preds = np.asarray(wrapper.predict(X_explain)).astype(np.intp)
    # RF/XGB predicted labels may be original (non-compact) ids; clamp to the
    # attribution's class axis so indexing is safe for TreeSHAP layouts.

    # ── TreeSHAP (exact) ───────────────────────────────────────────────
    if model_type == "xgb":
        _fix_xgb_base_score(model)
    tree_result = explain_shap_rf(model, X_explain, config.explainer)
    tree_attr = tree_result.attributions
    tree_time_ms = tree_result.time_per_sample_ms

    # ── KernelSHAP (model-agnostic) ────────────────────────────────────
    # KernelSHAP explains the predicted class column of predict_proba.
    proba_preds = np.argmax(wrapper.predict_proba(X_explain), axis=1).astype(np.intp)
    kernel_attr, kernel_elapsed = _kernel_shap(
        wrapper.predict_proba, X_explain, X_background, proba_preds,
    )
    kernel_time_ms = (kernel_elapsed / n) * 1000

    agreement = _agreement(tree_attr, kernel_attr, top_k)

    result = {
        "dataset": dataset_name,
        "model": model_type.upper(),
        "num_samples": n,
        "background_samples": len(X_background),
        "treeshap_time_per_sample_ms": tree_time_ms,
        "kernelshap_time_per_sample_ms": kernel_time_ms,
        "kernelshap_slowdown_x": (kernel_time_ms / tree_time_ms) if tree_time_ms > 0 else None,
        "agreement": agreement,
        "treeshap_finite": bool(np.isfinite(tree_attr).all()),
        "kernelshap_finite": bool(np.isfinite(kernel_attr).all()),
    }

    logger.info("=== KernelSHAP vs TreeSHAP ablation (%s / %s) ===", dataset_name, model_type.upper())
    logger.info("  TreeSHAP:   %.3f ms/sample", tree_time_ms)
    logger.info("  KernelSHAP: %.3f ms/sample (%.1fx slower)",
                kernel_time_ms, result["kernelshap_slowdown_x"] or float("nan"))
    logger.info("  Spearman agreement: %.4f  Top-%d Jaccard: %.4f",
                agreement["spearman_mean"], agreement["top_k"], agreement["topk_jaccard_mean"])

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        logger.info("  Ablation result saved to %s", output_path)

    return result


def torch_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description="KernelSHAP vs TreeSHAP ablation (tree models)")
    p.add_argument("--dataset", default="nsl-kdd",
                   choices=["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018", "cic-iiot-2025"])
    p.add_argument("--model", default="rf", choices=["rf", "xgb"])
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--background", type=int, default=100)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--use-saved", action="store_true",
                   help="Load a pre-trained model if present, else train fresh")
    p.add_argument("--output", type=str, default=None,
                   help="Path to write the ablation JSON (default: results/<ds>/kernelshap_ablation_<model>.json)")
    return p.parse_args()


def main():
    args = parse_args()
    output = Path(args.output) if args.output else (
        results_root() / "normal" / args.dataset
        / f"kernelshap_ablation_{args.model}.json"
    )
    run_ablation(
        args.dataset, args.model, args.num_samples, args.background,
        args.top_k, args.use_saved, output,
    )


if __name__ == "__main__":
    main()
