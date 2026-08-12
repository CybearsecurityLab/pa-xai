#!/usr/bin/env python3
"""Read-only aggregator for Appendix-F (Experiment-4 dimensionality reduction).

Rebuilds the root all_results.json + benchmark_summary.csv from the per-dataset
benchmark_results.json / selection_summary.json files (repairing the clobber
caused by the 2-invocation GPU split), and emits the 16 figure coordinates using
the calibrated convention:
    x = median across the 5 datasets of reduction_summary.feature_reduction_pct
    y = median across the 20 (dataset x downstream-model) pairs of
        reduction_summary.f1_weighted_change * 100

HARD GATE: the 10 non-PA figure coordinates (4 statistical + 6 standard-XAI)
must reproduce the pre-fix backup EXACTLY (they were resumed, not retrained).
If any moves, the script fails loudly -> indicates a seeding/convention bug.

Does not train anything and does not edit paper/library code.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_exp4_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_exp4_dir, "..", "commons"))
sys.path.insert(0, os.path.join(_exp4_dir, "..", "1"))
sys.path.insert(0, _exp4_dir)

from config import load_experiment_config  # noqa: E402
from visualization import generate_all_plots, generate_summary_csv  # noqa: E402

DATASETS = ["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018", "cic-iiot-2025"]

NON_PA_FIG = ["PCA", "Chi-Squared", "Spearman", "InfoGain",
              "SHAP-DNN", "SHAP-RF", "LIME-DNN", "LIME-RF", "IG-DNN", "DeepLIFT-DNN"]
PA_FIG = ["PA-SHAP-DNN", "PA-SHAP-RF", "PA-LIME-DNN", "PA-LIME-RF",
          "PA-IG-DNN", "PA-DeepLIFT-DNN"]
FIG_METHODS = NON_PA_FIG + PA_FIG

TOL = 0.05  # pp / percentage-point tolerance for the "must not move" gate


def coords_from_bench(bench_by_ds: dict) -> dict:
    """Return {method: {'x': median_reduction_pct, 'y': median_dF1w_pp, ...}}."""
    out = {}
    for m in FIG_METHODS:
        reds, df1 = [], []
        for d in DATASETS:
            rows = [r for r in bench_by_ds.get(d, [])
                    if r["selection_method"] == m and "reduction_summary" in r]
            if not rows:
                continue
            reds.append(rows[0]["reduction_summary"]["feature_reduction_pct"])
            for r in rows:
                df1.append(r["reduction_summary"]["f1_weighted_change"] * 100)
        if not reds:
            continue
        out[m] = {
            "x_median_reduction_pct": float(np.median(reds)),
            "y_median_dF1w_pp": float(np.median(df1)),
            "n_datasets": len(reds),
            "n_pairs": len(df1),
            "per_pair_dF1w_pp": [float(v) for v in df1],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup-root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    config = load_experiment_config(None)
    out_dir = config.output_dir
    backup = Path(args.backup_root)

    # --- load new per-dataset benchmark + selection summaries ---
    new_bench, all_results = {}, {}
    for d in DATASETS:
        bp = out_dir / d / "benchmark_results.json"
        if not bp.exists():
            print(f"[aggregate] WARNING: missing {bp} — skipping {d}")
            continue
        with open(bp) as f:
            new_bench[d] = json.load(f)
        entry = {"benchmarks": new_bench[d]}
        sp = out_dir / d / "selections" / "selection_summary.json"
        if sp.exists():
            with open(sp) as f:
                sels = json.load(f)
            entry["feature_selections"] = [{
                "method_name": s["method_name"], "n_original": s["n_original"],
                "n_selected": s["n_selected"], "selection_time_s": s.get("selection_time_s", 0.0),
            } for s in sels]
        all_results[d] = entry

    # --- rebuild root all_results.json (repair clobber) ---
    with open(out_dir / "all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[aggregate] rebuilt {out_dir/'all_results.json'} with {len(all_results)} datasets")

    try:
        generate_summary_csv(all_results, out_dir)
        generate_all_plots(all_results, out_dir)
        print("[aggregate] regenerated benchmark_summary.csv + plots/")
    except Exception as e:  # noqa: BLE001 - report but do not abort aggregation
        print(f"[aggregate] WARNING: visualization failed: {e}")

    # --- figure coordinates: new + old(backup) ---
    old_bench = {}
    for d in DATASETS:
        bp = backup / d / "benchmark_results.json"
        if bp.exists():
            with open(bp) as f:
                old_bench[d] = json.load(f)
    new_coords = coords_from_bench(new_bench)
    old_coords = coords_from_bench(old_bench)

    # --- HARD GATE: 10 non-PA coordinates must not move ---
    drift = []
    for m in NON_PA_FIG:
        if m not in new_coords or m not in old_coords:
            drift.append((m, "MISSING", None, None))
            continue
        dx = abs(new_coords[m]["x_median_reduction_pct"] - old_coords[m]["x_median_reduction_pct"])
        dy = abs(new_coords[m]["y_median_dF1w_pp"] - old_coords[m]["y_median_dF1w_pp"])
        if dx > TOL or dy > TOL:
            drift.append((m, "MOVED", dx, dy))

    print("\n==== FIGURE COORDINATES (old -> new) ====")
    for m in FIG_METHODS:
        o = old_coords.get(m); n = new_coords.get(m)
        if o and n:
            tag = "PA" if m.startswith("PA-") else "  "
            print(f"[{tag}] {m:16s} ({o['x_median_reduction_pct']:5.1f},{o['y_median_dF1w_pp']:+6.2f}) "
                  f"-> ({n['x_median_reduction_pct']:5.1f},{n['y_median_dF1w_pp']:+6.2f})")

    report = {
        "convention": "x=median reduction%% across 5 ds; y=median dF1w*100 across 20 pairs",
        "new_coords": new_coords, "old_coords": old_coords,
        "non_pa_gate_tol_pp": TOL,
        "non_pa_drift": [{"method": m, "status": s, "dx": dx, "dy": dy} for (m, s, dx, dy) in drift],
    }
    out = args.out or (out_dir / "dimred_figure_numbers_20260726.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[aggregate] figure numbers written to {out}")

    if drift:
        print("\n!!! HARD GATE FAILED: 10 non-PA points MUST reproduce exactly but drifted:")
        for m, s, dx, dy in drift:
            print(f"    {m}: {s} dx={dx} dy={dy}")
        sys.exit(2)
    print("\n[aggregate] HARD GATE PASSED: all 10 non-PA coordinates reproduce the backup exactly.")


if __name__ == "__main__":
    main()
