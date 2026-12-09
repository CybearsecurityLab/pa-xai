"""UNSW PA-IG n_steps convergence + rank-agreement diagnostic (read-only).

Reuses verify_pa_gradient.py's exact loading + non-TCP flow selection so the
50-step |delta| here is comparable to the 0.3707 in verify_pa_gradient.json.

For unsw-nb15 / DNN, on the first N non-TCP test flows, computes PA-IG at
n_steps in {50,100,200,500,1000,2000} and records per n_steps:
  - |convergence_delta| max & mean
  - relative delta = |delta| / |F(input)-F(baseline)|  (max & mean)
  - rank agreement vs the converged (2000-step) attributions:
      Spearman rho (mean over flows), top-15 Jaccard (mean over flows)

Writes ONLY to scratchpad. Does not touch config.py or pa_xai/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

REPO = Path("/home/resbears/Downloads/pa-xai")
sys.path.insert(0, str(REPO / "experiments" / "1"))
sys.path.insert(0, str(REPO))

from config import load_config                       # noqa: E402
from data_loader import load_dataset                 # noqa: E402
from models import load_models                       # noqa: E402
from pa_xai.core.alignment import align_schema, tcp_label_value_for  # noqa: E402
from pa_xai.core.schemas import get_schema, TCP_PROTOCOL_INT, _is_tcp  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP         # noqa: E402
from pa_xai import ProtocolAwareIG                    # noqa: E402

DATASET = "unsw-nb15"
N_FLOWS = 50
STEPS = [50, 100, 200, 500, 1000, 2000]
TOPK = 15
OUT = REPO / "scratchpad" / "ig_nsteps_sweep.json"


def top_jaccard(a: np.ndarray, b: np.ndarray, k: int) -> float:
    ta = set(np.argsort(np.abs(a))[::-1][:k].tolist())
    tb = set(np.argsort(np.abs(b))[::-1][:k].tolist())
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 1.0


def main() -> int:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  torch.cuda.is_available={torch.cuda.is_available()}", flush=True)

    bundle = load_dataset(DATASET, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[DATASET]), bundle.feature_names)
    pidx = schema.protocol_index
    tlv = tcp_label_value_for(schema)
    tcp_lbl = TCP_PROTOCOL_INT if tlv is None else tlv

    dnn, _, _, _ = load_models(
        cfg.models_dir, bundle.dataset_name, bundle.X_train.shape[1],
        bundle.num_classes, cfg.dnn, device, models=["dnn"],
    )
    assert dnn is not None, "no trained DNN on disk"

    # Same non-TCP selection as verify_pa_gradient.py
    X_test = bundle.X_test
    raw_proto = bundle.scaler.inverse_transform(X_test)[:, pidx]
    is_tcp = np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
    nontcp_idx = np.where(~is_tcp)[0]
    sel = nontcp_idx[:N_FLOWS]
    X = X_test[sel].astype(np.float32)
    print(f"[{DATASET}] {len(X)} non-TCP flows (of {nontcp_idx.size}); "
          f"tcp_label={tcp_lbl}, encoding={schema.protocol_encoding}, "
          f"n_features={X.shape[1]}, disc={len(schema.discrete_indices)}", flush=True)

    # Hardened explainer, scaler threaded through -- identical to verify's ig_after
    ig = ProtocolAwareIG(schema, dnn, bundle.X_train, scaler=bundle.scaler,
                         tcp_label_value=tcp_lbl)

    # attrs[k] : (n_flows, n_features) ; deltas[k] : (n_flows,) ; denom via F diff
    attrs_by_k: dict[int, np.ndarray] = {}
    deltas_by_k: dict[int, np.ndarray] = {}

    for k in STEPS:
        t0 = time.time()
        A = np.zeros((len(X), X.shape[1]), dtype=np.float64)
        D = np.zeros(len(X), dtype=np.float64)
        for i in range(len(X)):
            r = ig.explain_instance(X[i].astype(np.float32), n_steps=k,
                                    return_convergence_delta=True)
            A[i] = r.attributions
            D[i] = r.convergence_delta
        attrs_by_k[k] = A
        deltas_by_k[k] = D
        dt = (time.time() - t0) / len(X) * 1000
        print(f"  n_steps={k:5d}: |d|max={np.abs(D).max():.4e} "
              f"|d|mean={np.abs(D).mean():.4e}  ({dt:.2f} ms/sample)", flush=True)

    # Denominator |F(input)-F(baseline)| per flow, recovered from converged run:
    # sum(attr) = F(input)-F(baseline) + delta  ->  F(input)-F(baseline) = sum(attr)-delta
    kmax = STEPS[-1]
    fdiff = attrs_by_k[kmax].sum(axis=1) - deltas_by_k[kmax]  # (n_flows,)
    abs_fdiff = np.abs(fdiff)
    abs_fdiff_safe = np.where(abs_fdiff < 1e-12, 1e-12, abs_fdiff)

    conv = attrs_by_k[kmax]  # converged reference
    results = {}
    print("\n=== SWEEP TABLE (ref = 2000 steps) ===", flush=True)
    print(f"{'n_steps':>8} {'|d|max':>11} {'|d|mean':>11} {'relD_max':>10} "
          f"{'relD_mean':>10} {'rho(mean)':>10} {'J@15(mean)':>11}", flush=True)
    for k in STEPS:
        D = deltas_by_k[k]
        rel = np.abs(D) / abs_fdiff_safe
        A = attrs_by_k[k]
        rhos, jacs = [], []
        for i in range(len(X)):
            rho = spearmanr(A[i], conv[i]).correlation
            if rho is None or np.isnan(rho):
                rho = 1.0  # degenerate (constant) vector -> treat as agreement
            rhos.append(float(rho))
            jacs.append(top_jaccard(A[i], conv[i], TOPK))
        rec = {
            "delta_abs_max": float(np.abs(D).max()),
            "delta_abs_mean": float(np.abs(D).mean()),
            "rel_delta_max": float(rel.max()),
            "rel_delta_mean": float(rel.mean()),
            "spearman_vs_conv_mean": float(np.mean(rhos)),
            "spearman_vs_conv_min": float(np.min(rhos)),
            "top15_jaccard_vs_conv_mean": float(np.mean(jacs)),
            "top15_jaccard_vs_conv_min": float(np.min(jacs)),
        }
        results[str(k)] = rec
        print(f"{k:>8} {rec['delta_abs_max']:>11.4e} {rec['delta_abs_mean']:>11.4e} "
              f"{rec['rel_delta_max']:>10.3f} {rec['rel_delta_mean']:>10.3f} "
              f"{rec['spearman_vs_conv_mean']:>10.4f} "
              f"{rec['top15_jaccard_vs_conv_mean']:>11.4f}", flush=True)

    payload = {
        "dataset": DATASET,
        "model": "dnn",
        "n_flows": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_discrete": int(len(schema.discrete_indices)),
        "topk": TOPK,
        "reference_n_steps": kmax,
        "abs_fdiff_mean": float(abs_fdiff.mean()),
        "abs_fdiff_max": float(abs_fdiff.max()),
        "config_ig_n_steps": int(cfg.explainer.ig_n_steps),
        "per_n_steps": results,
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {OUT}", flush=True)
    print(f"abs_fdiff (|F(input)-F(baseline)|) mean={abs_fdiff.mean():.4f} "
          f"max={abs_fdiff.max():.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
