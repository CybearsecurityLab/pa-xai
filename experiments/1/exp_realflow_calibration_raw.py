"""Real-flow calibration measured on the RELEASED CSV feature values.

The published calibration evaluated the check on feature vectors recovered by
inverting the model's min-max scaling in single precision.  That reconstruction
quantises a wide-range column to a resolution coarser than the values it holds,
and it turns the infinite rates that flow extraction emits for zero-duration
flows into finite ones through median imputation.  Both effects make real traffic
look as though it violates the derived-quantity relations, when the released data
satisfies them.

This script reads the shipped CSVs directly, so it measures the dataset rather
than the pipeline.  It is the artifact behind the calibration figures in the
domain-validity section.

Run:
    uv run --no-sync python experiments/1/exp_realflow_calibration_raw.py \
        --out experiments/1/results/realflow_calibration_raw.json
"""

from __future__ import annotations

import argparse
import glob
import json

import numpy as np
import pandas as pd

from pa_xai import get_schema
from pa_xai.core.alignment import align_schema
from pa_xai.core.validity import ALL_CATEGORIES, validity_report

# The CICFlowMeter export of CIC-IDS-2017.  This release variant does not carry
# the protocol column, so the protocol-gated families are not exercised here;
# they are calibrated on the preprocessed splits instead.
CIC2017_GLOB = (
    "/home/resbears/Downloads/data/cicresearch.ca/CICDataset/CIC-IDS-2017/"
    "csv/MachineLearningCVE/*.csv"
)

# The CSE-CIC-IDS2018 CICFlowMeter export. The paper compares the reconstruction's
# derived-relation pass rate against what the released 2018 values satisfy, and that
# comparison had no measurement behind it while only 2017 was scored here.
CSE2018_GLOB = (
    "/home/resbears/Downloads/data/cicresearch.ca/cse-cic-ids2018/"
    "Processed Traffic Data for ML Algorithms/*.csv"
)

SOURCES = [("CIC-IDS-2017", CIC2017_GLOB), ("CSE-CIC-IDS2018", CSE2018_GLOB)]


def calibrate(files: list[str], schema_name: str) -> dict:
    schema = get_schema(schema_name)
    frames = []
    for f in sorted(files):
        df = pd.read_csv(f, skipinitialspace=True, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    present = [c for c in schema.feature_names if c in df.columns]
    absent = [c for c in schema.feature_names if c not in df.columns]

    X = df[present].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    n_raw = len(X)
    X = X.dropna()
    dropped = n_raw - len(X)

    aligned = align_schema(schema, present)
    rep = validity_report(X.to_numpy(dtype=np.float64), aligned, protocol_encoding="integer")

    families = {}
    for c in ALL_CATEGORIES:
        instances = rep.per_constraint_instances.get(c, 0)
        if instances:
            families[c] = {
                "pass_rate": 1.0 - rep.per_constraint_violation_counts[c] / rep.n_rows,
                "instances": instances,
            }

    return {
        "schema": schema_name,
        "n_files": len(files),
        "n_rows_read": int(n_raw),
        "n_rows_scored": int(rep.n_rows),
        "n_rows_dropped_non_finite": int(dropped),
        "schema_features_present": len(present),
        "schema_features_absent": absent,
        "full_check_valid_rate": rep.valid_rate,
        "family_pass_rates": families,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/1/results/realflow_calibration_raw.json")
    args = ap.parse_args()

    out: dict = {}
    for schema_name, pattern in SOURCES:
        files = glob.glob(pattern)
        if not files:
            raise SystemExit(f"no CSVs matched {pattern}")
        result = calibrate(files, schema_name)
        out[schema_name] = result

        print(f"{schema_name} released values: n={result['n_rows_scored']:,} "
              f"(dropped {result['n_rows_dropped_non_finite']:,} non-finite)")
        print(f"  full-check valid rate: {100*result['full_check_valid_rate']:.3f}%")
        for c, d in result["family_pass_rates"].items():
            print(f"    {c:32s} {100*d['pass_rate']:7.3f}%  ({d['instances']} instances)")
        if result["schema_features_absent"]:
            print(f"  not exercised (columns absent): {result['schema_features_absent']}")

    # The single-dataset shape is kept at the top level so existing consumers and the
    # certified 2017 numbers do not move; the per-dataset block is additive.
    payload = dict(out["CIC-IDS-2017"])
    payload["by_dataset"] = out
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
