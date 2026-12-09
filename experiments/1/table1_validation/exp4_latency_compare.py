#!/usr/bin/env python3
"""Exp 4 — Latency comparability (B3): Std vs PA under the same optimized code.

Reads the per-dataset timing.json produced by the STANDARD run
(results/normal/<ds>/explanations/timing.json) and the PA run
(results/protocol-aware/<ds>/explanations/timing.json) and emits, per method:

  * per-dataset Std and PA latency (ms/sample)
  * the range (min-max) across datasets for each column
  * the PA/Std overhead ratio per dataset and its range

This is the number reviewers A & C actually want: what does protocol-awareness
cost, measured identically on both columns (same optimized codebase, same HW,
same 5000-sample batch, same seeds).

Usage:
    uv run --no-sync python experiments/1/table1_validation/exp4_latency_compare.py
"""

import argparse
import json
from pathlib import Path

EXP1 = Path(__file__).resolve().parent.parent
DATASETS = ["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018"]
# timing.json keys are "<MODEL>_<METHOD>"; these are the Table-1 rows.
METHODS = [
    "DNN_SHAP", "DNN_LIME", "DNN_IG", "DNN_DeepLIFT",
    "RF_SHAP", "RF_LIME", "XGB_SHAP", "XGB_LIME",
]


def _load_timing(mode_dir: str, ds: str) -> dict:
    p = EXP1 / "results" / mode_dir / ds / "explanations" / "timing.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _ms(timing: dict, key: str):
    v = timing.get(key)
    return float(v["time_per_sample_ms"]) if v else None


def _rng(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"min": min(vals), "max": max(vals), "mean": sum(vals) / len(vals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--output", default=str(EXP1 / "results/table1_validation/exp4_latency_compare.json"))
    args = ap.parse_args()

    std = {ds: _load_timing("normal", ds) for ds in args.datasets}
    pa = {ds: _load_timing("protocol-aware", ds) for ds in args.datasets}

    out = {"per_method": {}, "datasets_present": {
        "std": [d for d in args.datasets if std[d]],
        "pa": [d for d in args.datasets if pa[d]],
    }}

    print(f"{'method':<14} {'dataset':<16} {'Std ms':>10} {'PA ms':>10} {'PA/Std':>8}")
    print("-" * 62)
    for m in METHODS:
        per_ds = {}
        std_vals, pa_vals, ratios = [], [], []
        for ds in args.datasets:
            s = _ms(std[ds], m)
            p = _ms(pa[ds], m)
            r = (p / s) if (s and p) else None
            per_ds[ds] = {"std_ms": s, "pa_ms": p, "pa_over_std": r}
            std_vals.append(s)
            pa_vals.append(p)
            ratios.append(r)
            if s is not None or p is not None:
                print(f"{m:<14} {ds:<16} "
                      f"{('%.2f' % s) if s is not None else 'N/A':>10} "
                      f"{('%.2f' % p) if p is not None else 'N/A':>10} "
                      f"{('%.2f' % r) if r is not None else 'N/A':>8}")
        out["per_method"][m] = {
            "per_dataset": per_ds,
            "std_range": _rng(std_vals),
            "pa_range": _rng(pa_vals),
            "ratio_range": _rng(ratios),
        }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.output}")

    # Markdown table
    md = ["| Method | Std range (ms) | PA range (ms) | PA/Std ratio range |",
          "|---|---|---|---|"]
    for m, d in out["per_method"].items():
        def fmt(r):
            return f"{r['min']:.1f}-{r['max']:.1f}" if r else "pending"
        rr = d["ratio_range"]
        rrs = f"{rr['min']:.2f}-{rr['max']:.2f}x" if rr else "pending"
        md.append(f"| {m} | {fmt(d['std_range'])} | {fmt(d['pa_range'])} | {rrs} |")
    md_path = Path(args.output).with_suffix(".md")
    md_path.write_text("\n".join(md) + "\n")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
