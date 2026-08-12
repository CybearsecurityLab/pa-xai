"""Quantify why validating a min-max reconstruction understates real-flow validity.

Three effects compound, and this script measures all three so the figures quoted
in the domain-validity section are reproducible rather than asserted:

 1. a handful of corrupt rows fix the scaler's minimum for a column,
 2. which sets the raw resolution recoverable from one float32 step,
 3. which collapses every value below that resolution to zero.

Run:
    uv run --no-sync python experiments/1/exp_reconstruction_forensics.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP  # noqa: E402

from pa_xai import get_schema  # noqa: E402
from pa_xai.core.alignment import align_schema  # noqa: E402

COLUMN = "Flow Duration"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cse-cic-ids2018")
    ap.add_argument("--out", default="experiments/1/results/reconstruction_forensics.json")
    args = ap.parse_args()

    cfg = load_config()
    b = load_dataset(args.dataset, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[args.dataset]), b.feature_names)
    idx = list(schema.feature_names).index(COLUMN)
    sc = b.scaler

    data_min = float(sc.data_min_[idx])
    data_max = float(sc.data_max_[idx])
    span = data_max - data_min

    raw_train = sc.inverse_transform(b.X_train).astype(np.float64)[:, idx]
    n_negative = int((raw_train < 0).sum())

    scaled_test = b.X_test[:, idx]
    ulp_raw = np.spacing(scaled_test.astype(np.float32)).astype(np.float64) * span
    raw_test = sc.inverse_transform(b.X_test).astype(np.float64)[:, idx]

    out = {
        "dataset": args.dataset,
        "column": COLUMN,
        "stored_dtype": str(b.X_test.dtype),
        "scaler_data_min": data_min,
        "scaler_data_max": data_max,
        "scaler_span": span,
        "n_train_rows_negative": n_negative,
        "n_train_rows": int(len(raw_train)),
        "raw_resolution_per_float32_step_us": float(np.median(ulp_raw)),
        "frac_test_rows_reconstructing_to_zero": float((raw_test == 0).mean()),
        "frac_test_rows_below_own_resolution": float((raw_test < ulp_raw).mean()),
    }

    print(f"{args.dataset} / {COLUMN}")
    print(f"  scaler minimum set by {out['n_train_rows_negative']} negative training rows "
          f"(min {data_min:.6g})")
    print(f"  one float32 step spans {out['raw_resolution_per_float32_step_us']:.0f} us "
          f"({out['raw_resolution_per_float32_step_us']/1000:.1f} ms)")
    print(f"  {100*out['frac_test_rows_reconstructing_to_zero']:.1f}% of test rows "
          f"reconstruct to exactly zero")

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
