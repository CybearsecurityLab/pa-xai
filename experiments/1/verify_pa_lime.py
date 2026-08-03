"""Standalone verifier for the PA-LIME protocol-valid-subspace surrogate fix.

The fix (``pa_xai/lime/explainer.py::_fit_surrogate``) drops protocol-impossible
feature columns from the design matrix BEFORE fitting the weighted Ridge surrogate,
then scatters zeros back into those coordinates — a STRUCTURAL exact 0 on features
that are impossible for the explained flow's protocol (e.g. TCP-only handshake
flags on a UDP flow).

This script, for non-TCP flows of the CIC-order datasets, fits BOTH surrogates on
the SAME (seeded) neighborhood + predictions and reports:

  * per-row protocol-impossible attribution mass, OLD (full-matrix fit) vs NEW
    (subspace fit).  Expect OLD ~0.07-0.17, NEW < 1e-6.
  * TCP-flow bit-identity between OLD and NEW (empty-mask fast path).
  * per-sample surrogate-fit timing OLD vs NEW (expect NEW <= OLD).

Run:  uv run --no-sync python experiments/1/verify_pa_lime.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib                                            # noqa: E402
from config import load_config                           # noqa: E402
from data_loader import load_dataset                     # noqa: E402
from models import RFWrapper                             # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP             # noqa: E402
from pa_xai import ProtocolAwareLIME, get_schema         # noqa: E402
from pa_xai.core.alignment import align_schema, tcp_label_value_for  # noqa: E402
from pa_xai.core.schemas import _is_tcp                  # noqa: E402

DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"]
MODELS_DIR = Path("experiments/1/results/models")


def old_surrogate_fit(neighborhood, raw_preds, kernel_width, ridge_alpha,
                      class_to_explain=None):
    """Byte-for-byte replica of the PRE-FIX _fit_surrogate (full-matrix Ridge).

    Returns (coef, seconds).  Mirrors the ENTIRE pre-fix surrogate step (fit +
    score + predict), timed end-to-end so the NEW/OLD comparison measures the same
    categories of work — only the design-matrix width differs.
    """
    d = neighborhood.shape[1]
    t0 = time.perf_counter()
    if raw_preds.ndim == 2:
        c = class_to_explain if class_to_explain is not None else int(np.argmax(raw_preds[0]))
        y = raw_preds[:, c]
    else:
        y = raw_preds
    query = neighborhood[0:1]
    distances = np.linalg.norm(neighborhood - query, axis=1)
    kw = kernel_width if kernel_width is not None else 0.75 * np.sqrt(d)
    weights = np.exp(-(distances ** 2) / (2 * kw ** 2))
    surrogate = Ridge(alpha=ridge_alpha)
    surrogate.fit(neighborhood, y, sample_weight=weights)
    surrogate.score(neighborhood, y, sample_weight=weights)
    float(surrogate.predict(query)[0])
    fit_s = time.perf_counter() - t0
    return surrogate.coef_, fit_s


def impossible_mass(attrs, impossible_idx):
    """Per-row max fraction of |attr| mass on impossible features."""
    a = np.abs(np.atleast_2d(attrs))
    total = a.sum(axis=1)
    total[total == 0] = 1.0
    if len(impossible_idx) == 0:
        return np.zeros(a.shape[0])
    return a[:, impossible_idx].sum(axis=1) / total


def run_dataset(ds, cfg, n_udp, n_tcp, num_samples, sigma):
    print(f"\n=== {ds} ===")
    bundle = load_dataset(ds, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), bundle.feature_names)
    if schema.protocol_index is None or not schema.tcp_only_indices:
        print(f"[{ds}] no protocol split / no tcp_only features -> skip")
        return None

    rf_path = MODELS_DIR / ds / "rf.joblib"
    if not rf_path.exists():
        print(f"[{ds}] no RF model at {rf_path} -> skip")
        return None
    predict_fn = RFWrapper(joblib.load(rf_path), num_classes=bundle.num_classes).predict_proba

    explainer = ProtocolAwareLIME(
        schema, X_train=bundle.X_train,
        tcp_label_value=tcp_label_value_for(schema),
        scaler=bundle.scaler,
    )

    pidx = schema.protocol_index
    tcp_only = np.asarray(schema.tcp_only_indices)
    raw_proto = bundle.scaler.inverse_transform(bundle.X_test)[:, pidx]
    is_tcp = np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
    udp_rows = np.where(~is_tcp)[0][:n_udp]
    tcp_rows = np.where(is_tcp)[0][:n_tcp]
    print(f"  non-TCP flows: {len(udp_rows)}  |  TCP flows: {len(tcp_rows)}  "
          f"|  tcp_only feats: {len(tcp_only)}  |  num_samples={num_samples}")

    def fit_both(row_idx):
        # Same seed => same neighborhood + predictions for OLD and NEW.
        np.random.seed(1234 + int(row_idx))
        neigh = explainer.fuzzer.generate(bundle.X_test[row_idx], num_samples, sigma)
        preds = predict_fn(neigh)
        coef_old, t_old = old_surrogate_fit(neigh, preds, None, explainer.ridge_alpha)
        t0 = time.perf_counter()
        res_new = explainer._fit_surrogate(neigh, preds, num_samples, None, None)
        t_new = time.perf_counter() - t0
        imp = explainer._impossible_indices(neigh)
        return coef_old, np.asarray(res_new.attributions), t_old, t_new, imp

    # Warmup (JIT sklearn/numpy code paths so the first timed row isn't cold).
    if len(udp_rows):
        fit_both(udp_rows[0])

    # --- Non-TCP flows: impossible mass OLD vs NEW ---
    old_mass, new_mass, old_ts, new_ts, imp_full_max = [], [], [], [], 0.0
    for r in udp_rows:
        c_old, c_new, t_old, t_new, imp = fit_both(r)
        old_mass.append(impossible_mass(c_old, tcp_only)[0])
        new_mass.append(impossible_mass(c_new, tcp_only)[0])
        # also verify the *full* impossible set (not just tcp_only) is exactly 0
        imp_full_max = max(imp_full_max, float(np.abs(c_new[imp]).sum()) if imp.size else 0.0)
        old_ts.append(t_old)
        new_ts.append(t_new)

    old_mass = np.array(old_mass)
    new_mass = np.array(new_mass)
    print(f"  [non-TCP] impossible mass on tcp_only  OLD: "
          f"mean={old_mass.mean():.4f} max={old_mass.max():.4f}  ->  "
          f"NEW: mean={new_mass.mean():.2e} max={new_mass.max():.2e}")
    print(f"  [non-TCP] |attr| on FULL impossible set (NEW), max over rows: {imp_full_max:.2e}")
    print(f"  [timing]  surrogate fit ms/sample  OLD: {1e3*np.mean(old_ts):.3f}  "
          f"NEW: {1e3*np.mean(new_ts):.3f}")

    # --- TCP flows: OLD vs NEW must be bit-identical (empty-mask fast path) ---
    tcp_maxdiff = 0.0
    tcp_empty_mask_ok = True
    for r in tcp_rows:
        c_old, c_new, _, _, imp = fit_both(r)
        tcp_maxdiff = max(tcp_maxdiff, float(np.max(np.abs(c_old - c_new))))
        if imp.size != 0:
            tcp_empty_mask_ok = False
    print(f"  [TCP] empty-mask fast path taken: {tcp_empty_mask_ok}  |  "
          f"max|coef_old - coef_new| = {tcp_maxdiff:.2e}")

    return {
        "dataset": ds,
        "new_mass_max": float(new_mass.max()) if len(new_mass) else 0.0,
        "old_mass_max": float(old_mass.max()) if len(old_mass) else 0.0,
        "imp_full_max": imp_full_max,
        "tcp_maxdiff": tcp_maxdiff,
        "tcp_empty_mask_ok": tcp_empty_mask_ok,
        "old_ms": 1e3 * float(np.mean(old_ts)) if old_ts else 0.0,
        "new_ms": 1e3 * float(np.mean(new_ts)) if new_ts else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--n-udp", type=int, default=30)
    ap.add_argument("--n-tcp", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=2000)
    ap.add_argument("--sigma", type=float, default=0.1)
    args = ap.parse_args()

    cfg = load_config()
    results = []
    for ds in args.datasets:
        try:
            r = run_dataset(ds, cfg, args.n_udp, args.n_tcp, args.num_samples, args.sigma)
            if r is not None:
                results.append(r)
        except Exception as e:  # noqa: BLE001 - verifier: surface any dataset failure, keep going
            import traceback
            print(f"[{ds}] FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()

    print("\n===== SUMMARY =====")
    ok = True
    for r in results:
        mass_ok = r["new_mass_max"] < 1e-6 and r["imp_full_max"] < 1e-6
        tcp_ok = r["tcp_empty_mask_ok"] and r["tcp_maxdiff"] == 0.0
        speed_ok = r["new_ms"] <= r["old_ms"] * 1.05 + 0.05  # NEW <= OLD (+tiny slack)
        passed = mass_ok and tcp_ok and speed_ok
        ok = ok and passed
        print(f"  {r['dataset']:16} impossible_mass {r['old_mass_max']:.3f}->{r['new_mass_max']:.1e}"
              f"  TCP_bit_identical={tcp_ok}  fit_ms {r['old_ms']:.2f}->{r['new_ms']:.2f}"
              f"  [{'PASS' if passed else 'FAIL'}]")
    if not results:
        print("  no datasets ran"); ok = False
    print(f"\nOVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
