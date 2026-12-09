#!/usr/bin/env python3
"""Exp 5 — Hardware confound analysis.

Compares the PRE-OPTIMIZATION algorithm code re-measured on the CURRENT
P100/EPYC hardware (from the old-code worktree at
/home/orojoa/pa-xai-oldbaseline) against the paper's originally reported PA
latencies, for the four required configs: DNN-LIME, DNN-IG, RF-LIME, XGB-SHAP.

Verdict per config: is the un-optimized-on-current-HW number within ~2x of the
paper's number? If yes, the paper's baseline is trustworthy and the speedup is
attributable to the code. If no, the RE-MEASURED value is reported as the honest
"before" and the speedup is recomputed against it.

Usage:
    uv run --no-sync python experiments/1/table1_validation/exp5_hardware_confound.py
"""

import argparse
import json
from pathlib import Path

EXP1 = Path(__file__).resolve().parent.parent
OLD_WT = Path("/home/orojoa/pa-xai-oldbaseline/experiments/1/results/protocol-aware")

# Paper's reported PA latencies (ms/sample), averaged across the 4 datasets,
# from docs/REVISION_CHANGES.md Part A.
PAPER_PA_MS = {
    "DNN_LIME": 1690.6,
    "DNN_IG": 54.6,
    "RF_LIME": 1738.0,
    "XGB_SHAP": 1990.7,
}
# Optimized PA (current code) reported numbers, for the full picture.
OPT_PA_MS = {
    "DNN_LIME": 17.2,
    "DNN_IG": 4.7,
    "RF_LIME": 15.0,
    "XGB_SHAP": 495.2,
}
CONFIGS = ["DNN_LIME", "DNN_IG", "RF_LIME", "XGB_SHAP"]
WITHIN = 2.0  # acceptance factor


def _load_old_timing(ds: str) -> dict:
    p = OLD_WT / ds / "explanations" / "timing.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nsl-kdd", "cic-ids-2017"])
    ap.add_argument("--output", default=str(EXP1 / "results/table1_validation/exp5_hardware_confound.json"))
    args = ap.parse_args()

    old = {ds: _load_old_timing(ds) for ds in args.datasets}
    datasets_present = [ds for ds in args.datasets if old[ds]]

    out = {"datasets_present": datasets_present, "within_factor": WITHIN, "per_config": {}}

    print(f"{'config':<12} {'paper ms':>10} {'remeasured':>12} {'ratio':>8} {'verdict':>18}")
    print("-" * 64)
    for cfg in CONFIGS:
        vals = [old[ds].get(cfg, {}).get("time_per_sample_ms")
                for ds in args.datasets if old[ds].get(cfg)]
        remeasured = (sum(vals) / len(vals)) if vals else None
        paper = PAPER_PA_MS[cfg]
        ratio = (remeasured / paper) if remeasured else None
        if remeasured is None:
            verdict = "PENDING (no data)"
        elif 1 / WITHIN <= ratio <= WITHIN:
            verdict = "within 2x (OK)"
        else:
            verdict = "OUTSIDE 2x -> use remeasured"
        out["per_config"][cfg] = {
            "paper_pa_ms": paper,
            "remeasured_oldcode_ms": remeasured,
            "per_dataset_ms": {ds: old[ds].get(cfg, {}).get("time_per_sample_ms")
                               for ds in args.datasets},
            "ratio_remeasured_over_paper": ratio,
            "optimized_pa_ms": OPT_PA_MS[cfg],
            "speedup_vs_paper": paper / OPT_PA_MS[cfg],
            "speedup_vs_remeasured": (remeasured / OPT_PA_MS[cfg]) if remeasured else None,
            "verdict": verdict,
        }
        print(f"{cfg:<12} {paper:>10.1f} "
              f"{('%.1f' % remeasured) if remeasured is not None else 'PENDING':>12} "
              f"{('%.2f' % ratio) if ratio is not None else '-':>8} {verdict:>18}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
