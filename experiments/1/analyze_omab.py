#!/usr/bin/env python
"""Read-only OMAB (Theorem 1) empirical verification from the per-anchor npz dumps.

Reads ``results/<root>/perunit/omab_<ds>.npz`` (produced by
``exp_downstream_consequence.py --save-omab``) and reports, per dataset and pooled
(PAPER_THEOREMS.md Sec. 1.6):

  1. Bound check   : fraction of anchors with LHS <= RHS (both the distribution-free and the
                     data-dependent forms). The theorem requires 1.0; any shortfall beyond
                     float tolerance is an instrument bug.
  2. Tightness     : median and IQR of RHS/LHS for both RHS forms.
  3. Monotonicity  : Spearman rho (and p) between the per-anchor predictor
                     sqrt(sum_i pi_i delta_i^2) and the realized LHS = ||w_std - w_swap||.
                     A positive rho corroborates first-order dominance; a null rho is a
                     finding about higher-order terms. Reported as measured, either way.

LHS is the target-swap leg ||w_std - w_swap|| (design fixed, targets swapped), which is the
exact quantity Theorem 1 bounds. alpha = 1.0, pi = exp(-D^2/width^2) (width = 0.75*sqrt(d)),
matching the audit instrument. Nothing here is written; this is analysis only.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from scipy import stats

ALPHA = 1.0
DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"]


def per_anchor_terms(z: dict) -> dict:
    """Compute LHS and both RHS forms per anchor from a loaded npz."""
    w_std, w_swap = z["w_std"], z["w_swap"]
    pi, delta = z["pi"].astype(np.float64), z["delta"].astype(np.float64)
    sv_gain = z["sv_max_gain"].astype(np.float64) if "sv_max_gain" in z else None

    lhs = np.linalg.norm(w_std - w_swap, axis=1)              # ||w_std - w_swap||_2

    # distribution-free RHS = (2 sqrt(alpha))^-1 * sqrt(sum_i pi_i delta_i^2)
    pred = np.sqrt(np.sum(pi * delta ** 2, axis=1))           # the monotonicity predictor
    rhs_free = pred / (2.0 * np.sqrt(ALPHA))

    # data-dependent RHS = sv_max_gain * ||Pi^{1/2} C delta||, C = Pi-weighted mean removal
    sum_pi = np.sum(pi, axis=1, keepdims=True)
    delta_bar = np.sum(pi * delta, axis=1, keepdims=True) / sum_pi
    c_delta = delta - delta_bar                               # (I - 1 pi^T/sum_pi) delta
    pi_half_c = np.sqrt(np.sum(pi * c_delta ** 2, axis=1))
    rhs_data = sv_gain * pi_half_c if sv_gain is not None else np.full_like(lhs, np.nan)

    # keep only anchors with a finite, nonzero LHS (degenerate zero-norm surrogates excluded
    # from ratio/rho stats; they trivially satisfy the bound and would produce 0/0 ratios)
    good = np.isfinite(lhs) & np.isfinite(rhs_free) & (lhs > 0)
    return dict(lhs=lhs, rhs_free=rhs_free, rhs_data=rhs_data, pred=pred, good=good)


def summarize(name: str, t: dict, tol: float = 1e-6) -> dict:
    lhs, rf, rd, pred, good = t["lhs"], t["rhs_free"], t["rhs_data"], t["pred"], t["good"]
    n = len(lhs)
    # bound holds (allow tol * RHS slack for float noise)
    hold_free = np.mean(lhs <= rf + tol * np.maximum(rf, 1.0))
    hold_data = np.mean((lhs <= rd + tol * np.maximum(rd, 1.0))[np.isfinite(rd)]) \
        if np.isfinite(rd).any() else float("nan")
    ratio_free = rf[good] / lhs[good]
    ratio_data = (rd[good] / lhs[good])[np.isfinite(rd[good])] if np.isfinite(rd[good]).any() \
        else np.array([np.nan])
    rho, p = stats.spearmanr(pred[good], lhs[good]) if good.sum() > 2 else (np.nan, np.nan)
    print(f"\n[{name}] anchors={n} usable(LHS>0)={int(good.sum())}")
    print(f"  bound holds (dist-free): {hold_free*100:.1f}%   (data-dep): "
          f"{hold_data*100:.1f}%" if np.isfinite(hold_data) else
          f"  bound holds (dist-free): {hold_free*100:.1f}%")
    print(f"  tightness RHS/LHS dist-free : median {np.median(ratio_free):.2f} "
          f"IQR [{np.percentile(ratio_free,25):.2f}, {np.percentile(ratio_free,75):.2f}] "
          f"min {ratio_free.min():.2f}")
    if np.isfinite(ratio_data).any():
        print(f"  tightness RHS/LHS data-dep  : median {np.nanmedian(ratio_data):.2f} "
              f"IQR [{np.nanpercentile(ratio_data,25):.2f}, {np.nanpercentile(ratio_data,75):.2f}]")
    print(f"  monotonicity Spearman rho(pred, LHS) = {rho:.3f}  (p = {p:.2e})")
    return dict(n=n, usable=int(good.sum()), hold_free=hold_free, hold_data=hold_data,
                med_ratio_free=float(np.median(ratio_free)), rho=float(rho), p=float(p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="experiments/1/results/leakage_safe",
                    help="results root holding perunit/omab_<ds>.npz")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()

    pooled = {k: [] for k in ["lhs", "rhs_free", "rhs_data", "pred", "good"]}
    found = []
    for ds in args.datasets:
        f = os.path.join(args.root, "perunit", f"omab_{ds}.npz")
        if not os.path.exists(f):
            print(f"[{ds}] MISSING {f} (skipped)")
            continue
        z = dict(np.load(f))
        t = per_anchor_terms(z)
        summarize(ds, t)
        found.append(ds)
        for k in pooled:
            pooled[k].append(t[k])

    if len(found) > 1:
        pt = {k: np.concatenate(pooled[k]) for k in pooled}
        summarize("POOLED " + "+".join(found), pt)

    # also verify on any extra omab_*.npz present (e.g. the LOIC-UDP cohort) not in --datasets
    extra = sorted(set(glob.glob(os.path.join(args.root, "perunit", "omab_*.npz")))
                   - {os.path.join(args.root, "perunit", f"omab_{d}.npz") for d in found})
    for f in extra:
        name = os.path.basename(f)[5:-4]
        summarize(name + " (extra)", per_anchor_terms(dict(np.load(f))))


if __name__ == "__main__":
    main()
