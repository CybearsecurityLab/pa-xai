#!/usr/bin/env python3
"""Exp 3 — Medoid-SHAP quality preservation (Table-1 blocking pre-condition).

The optimized SHAP path summarises the benign background to ``k`` protocol-valid
medoids (`_summarize_background_medoids`, default k=32). This is an APPROXIMATION
of full-background SHAP, not just a speedup. This script quantifies the drift:

For each (dataset, model) it computes SHAP attributions on a fixed set of test
instances with several background sizes ``k in {8,16,32,64,100}`` and compares
each to the FULL-background reference (k=None == all 100 benign background rows):

  * per-instance Spearman rho over all features
  * top-5 / top-10 Jaccard (by |attribution|)
  * sign agreement on the reference top-10 features

Reported as MEAN and 5th percentile across instances (a 0.95 mean hiding a 0.4
tail is what a reviewer probes).

Acceptance (supervisor): mean rho >= 0.95 AND top-5 Jaccard >= 0.8.

DNN uses the DeepExplainer backend; RF/XGB use TreeExplainer. Runs on whatever
device is available (GPU for the DNN, CPU for trees). Same instances + seeds
across every k (the medoid KMeans seed is fixed at 42 inside pa_xai).

Usage:
    uv run --no-sync python experiments/1/table1_validation/exp3_medoid_quality.py \
        --datasets nsl-kdd cic-ids-2017 --models dnn rf xgb --n-instances 500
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
from scipy.stats import spearmanr

# Make experiments/1 modules importable (config, data_loader, models, pa_explainers)
EXP1 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP1))

from config import load_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from models import DNNWrapper, RFWrapper, XGBWrapper, load_models  # noqa: E402
from pa_explainers import _aligned_schema  # noqa: E402
from pa_xai.core.alignment import tcp_label_value_for  # noqa: E402
from pa_xai.core.schemas import TCP_PROTOCOL_INT  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("exp3")
logging.getLogger("shap").setLevel(logging.WARNING)

K_SWEEP = [8, 16, 32, 64, 100]  # 100 == full background (n_background default)
ACCEPT_RHO = 0.95
ACCEPT_JACCARD5 = 0.80


def _pct5(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(np.percentile(a, 5)) if a.size else float("nan")


def _mean(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size else float("nan")


def _topk_set(row: np.ndarray, k: int) -> set:
    k = min(k, row.shape[0])
    return set(np.argsort(-np.abs(row))[:k].tolist())


def compare_attributions(ref: np.ndarray, approx: np.ndarray) -> dict:
    """Per-instance agreement metrics between two (N, D) attribution matrices."""
    n = ref.shape[0]
    rhos = np.empty(n)
    j5 = np.empty(n)
    j10 = np.empty(n)
    sign10 = np.empty(n)
    for i in range(n):
        r, a = ref[i], approx[i]
        rho, _ = spearmanr(r, a)
        rhos[i] = rho
        r5, a5 = _topk_set(r, 5), _topk_set(a, 5)
        j5[i] = len(r5 & a5) / len(r5 | a5) if (r5 | a5) else 1.0
        r10, a10 = _topk_set(r, 10), _topk_set(a, 10)
        j10[i] = len(r10 & a10) / len(r10 | a10) if (r10 | a10) else 1.0
        # sign agreement on the reference top-10 features
        idx = list(r10)
        rs, as_ = np.sign(r[idx]), np.sign(a[idx])
        sign10[i] = float(np.mean(rs == as_)) if idx else 1.0
    return {
        "spearman_rho": {"mean": _mean(rhos), "p5": _pct5(rhos)},
        "jaccard_top5": {"mean": _mean(j5), "p5": _pct5(j5)},
        "jaccard_top10": {"mean": _mean(j10), "p5": _pct5(j10)},
        "sign_agreement_top10": {"mean": _mean(sign10), "p5": _pct5(sign10)},
        "n_instances": int(n),
        "n_nan_rho": int(np.sum(~np.isfinite(rhos))),
    }


def build_shap(schema, model, X_train, y_train, backend, n_background, k, scaler=None):
    from pa_xai import ProtocolAwareSHAP
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    return ProtocolAwareSHAP(
        schema, model, X_train, y_train,
        backend=backend, n_background=n_background, background_summary_k=k,
        tcp_label_value=tcp_label_value,
        scaler=scaler,
    )


def attributions_for_k(schema, model, X_train, y_train, X_explain, backend,
                       n_background, k, scaler=None):
    """Return (attributions (N,D), elapsed_s, n_medoids_used)."""
    expl = build_shap(schema, model, X_train, y_train, backend, n_background, k, scaler)
    n_bg = int(expl._background.shape[0])
    start = time.time()
    if backend == "deep":
        attrs = expl.explain_batch_deep(X_explain)
    else:
        attrs = expl.explain_batch_tree(X_explain)
    elapsed = time.time() - start
    return np.asarray(attrs, dtype=np.float64), elapsed, n_bg


def run_model(dataset, model, backend, n_background, X_explain, model_name):
    schema = _aligned_schema(dataset.dataset_name, dataset.feature_names)
    n = len(X_explain)

    # Reference: full background (k=None -> all n_background benign rows).
    logger.info(f"[{dataset.dataset_name}/{model_name}] reference (full background, k=None)")
    ref, ref_t, ref_bg = attributions_for_k(
        schema, model, dataset.X_train, dataset.y_train, X_explain,
        backend, n_background, None, dataset.scaler,
    )
    ref_ms = ref_t / n * 1000

    per_k = {}
    for k in K_SWEEP:
        logger.info(f"[{dataset.dataset_name}/{model_name}] k={k}")
        approx, t, bg = attributions_for_k(
            schema, model, dataset.X_train, dataset.y_train, X_explain,
            backend, n_background, k, dataset.scaler,
        )
        agree = compare_attributions(ref, approx)
        ms = t / n * 1000
        agree["latency_ms_per_sample"] = ms
        agree["speedup_vs_full"] = ref_ms / ms if ms > 0 else float("nan")
        agree["n_medoids"] = int(bg)
        agree["passes"] = bool(
            agree["spearman_rho"]["mean"] >= ACCEPT_RHO
            and agree["jaccard_top5"]["mean"] >= ACCEPT_JACCARD5
        )
        per_k[str(k)] = agree
        logger.info(
            f"    rho mean={agree['spearman_rho']['mean']:.4f} "
            f"p5={agree['spearman_rho']['p5']:.4f} | "
            f"J5 mean={agree['jaccard_top5']['mean']:.3f} | "
            f"lat={ms:.3f} ms/s | pass={agree['passes']}"
        )

    # First k in the sweep that passes (the k to actually quote).
    passing_k = next((int(k) for k in K_SWEEP if per_k[str(k)]["passes"]), None)
    return {
        "backend": backend,
        "n_background_full": int(ref_bg),
        "reference_latency_ms_per_sample": ref_ms,
        "k32_passes": per_k["32"]["passes"],
        "first_passing_k": passing_k,
        "k_sweep": per_k,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["nsl-kdd", "cic-ids-2017"])
    ap.add_argument("--models", nargs="+", default=["dnn", "rf", "xgb"])
    ap.add_argument("--n-instances", type=int, default=500)
    ap.add_argument("--output", type=str,
                    default=str(EXP1 / "results/table1_validation/exp3_medoid_quality.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}  host={os.uname().nodename}")

    cfg = load_config()
    cfg.models_dir = EXP1 / "results"
    n_background = cfg.explainer.shap_background_samples

    out = {
        "meta": {
            "host": os.uname().nodename,
            "device": str(device),
            "n_background_full": n_background,
            "k_sweep": K_SWEEP,
            "accept_rho_mean": ACCEPT_RHO,
            "accept_jaccard5_mean": ACCEPT_JACCARD5,
            "n_instances_requested": args.n_instances,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "results": {},
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Merge into any existing file so multiple dataset runs accumulate.
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text())
            out["results"] = prev.get("results", {})
        except (json.JSONDecodeError, OSError):
            pass

    for ds_name in args.datasets:
        logger.info(f"=== {ds_name} ===")
        dataset = load_dataset(ds_name, cfg.data)

        # Fixed instance set: reuse saved explain_indices if present, else a
        # seeded draw from the test set. Same across all k (deterministic).
        idx_path = cfg.models_dir / "protocol-aware" / ds_name / "explanations" / "explain_indices.npy"
        if idx_path.exists():
            indices = np.load(idx_path)
        else:
            indices = np.arange(len(dataset.X_test))
        rng = np.random.RandomState(42)
        if len(indices) > args.n_instances:
            indices = np.sort(rng.choice(indices, size=args.n_instances, replace=False))
        X_explain = dataset.X_test[indices].astype(np.float32)
        logger.info(f"  {len(X_explain)} explain instances")

        dnn, rf, xgb_model, xgb_label_map = load_models(
            cfg.models_dir, ds_name,
            dataset.X_train.shape[1], dataset.num_classes,
            cfg.dnn, device, models=args.models,
        )

        ds_out = out["results"].setdefault(ds_name, {})

        if "dnn" in args.models and dnn is not None:
            base = dnn.module if isinstance(dnn, torch.nn.DataParallel) else dnn
            base.eval()
            ds_out["DNN"] = run_model(dataset, base, "deep", n_background, X_explain, "DNN")

        if "rf" in args.models and rf is not None:
            ds_out["RF"] = run_model(dataset, rf, "tree", n_background, X_explain, "RF")

        if "xgb" in args.models and xgb_model is not None:
            ds_out["XGB"] = run_model(dataset, xgb_model, "tree", n_background, X_explain, "XGB")

        # Flush after each dataset.
        out["meta"]["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        out_path.write_text(json.dumps(out, indent=2))
        logger.info(f"  wrote {out_path}")

    logger.info("Exp 3 DONE")
    # Concise verdict to stdout.
    for ds, models in out["results"].items():
        for mname, r in models.items():
            logger.info(
                f"VERDICT {ds}/{mname}: k=32 pass={r['k32_passes']} "
                f"first_passing_k={r['first_passing_k']}"
            )


if __name__ == "__main__":
    main()
