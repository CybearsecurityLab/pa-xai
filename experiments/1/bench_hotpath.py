"""Benchmark the PA-XAI constraint hot path: reference NumPy vs compiled backend.

Measures the three kernels at the shapes the deployed pipeline actually uses
(2000-sample LIME neighborhoods, 50k-row validity sweeps), on synthetic matrices
so the benchmark needs no dataset and runs in seconds.

This is the source for the paper's latency figures. Run it, paste the numbers,
do not quote remembered ones.

    uv run --no-sync python experiments/1/bench_hotpath.py
    uv run --no-sync python experiments/1/bench_hotpath.py --json results/bench_hotpath.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from pa_xai.core import backend as _backend
from pa_xai.core.constraints import ConstraintEnforcer
from pa_xai.core.schemas import get_schema
from pa_xai.core.validity import validity_report
from pa_xai.lime.fuzzer import DomainConstraintFuzzer

SCHEMAS = ["CIC-IDS-2017", "CSE-CIC-IDS2018", "UNSW-NB15-CICFlowMeter"]
NEIGHBORHOOD = 2000  # ExplainerConfig.lime_num_samples
SWEEP = 50_000  # the real-flow calibration sample size
N_TRAIN = 500_000


def timeit(fn, repeats: int) -> float:
    """Median wall-clock milliseconds over `repeats` calls, after one warmup.

    Median rather than mean: a single scheduler hiccup should not set the number
    we put in a paper.
    """
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def synth(schema, n_rows: int, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    d = len(schema.feature_names)
    X = rng.uniform(0, 100, size=(n_rows, d)).astype(np.float64)
    if schema.discrete_indices:
        X[:, schema.discrete_indices] = np.round(X[:, schema.discrete_indices])
    if schema.protocol_index is not None:
        X[:, schema.protocol_index] = rng.choice([6, 17, 1], size=n_rows, p=[0.6, 0.35, 0.05])
    return X


def bench_schema(schema_name: str, repeats: int) -> dict:
    schema = get_schema(schema_name)
    d = len(schema.feature_names)
    enforcer = ConstraintEnforcer(schema)
    nb = synth(schema, NEIGHBORHOOD, seed=1)
    sweep = synth(schema, SWEEP, seed=2)
    train = synth(schema, N_TRAIN, seed=3)
    fuzzer = DomainConstraintFuzzer(schema, X_train=train)
    anchor = train[0].copy()

    # `enforce` mutates, so each timed call needs a fresh copy. The copy is not
    # part of what we are measuring, so it is timed separately and subtracted
    # rather than being silently attributed to the backend.
    nb32 = nb.astype(np.float32)
    copy_ms = timeit(lambda: nb.copy(), repeats)
    copy32_ms = timeit(lambda: nb32.copy(), repeats)

    row = {"schema": schema_name, "n_features": d, "copy_overhead_ms": copy_ms}
    for backend in ("numpy", "rust"):
        if backend == "rust" and not _backend.rust_available():
            continue
        os.environ["PA_XAI_BACKEND"] = backend
        row[f"enforce_{backend}_ms"] = (
            timeit(lambda: enforcer.enforce(nb.copy(), 6.0, "integer"), repeats) - copy_ms
        )
        # float32 is what the deployed scaled-space LIME path actually passes.
        row[f"enforce_f32_{backend}_ms"] = (
            timeit(lambda: enforcer.enforce(nb32.copy(), 6.0, "integer"), repeats) - copy32_ms
        )
        row[f"validity_{backend}_ms"] = timeit(
            lambda: validity_report(sweep, schema, protocol_encoding="integer"), repeats
        )
        row[f"generate_{backend}_ms"] = timeit(
            lambda: fuzzer.generate(anchor, NEIGHBORHOOD, 0.1), repeats
        )
    os.environ["PA_XAI_BACKEND"] = "numpy"

    # One-time costs, reported so they cannot hide behind the warmup call.
    if _backend.rust_available():
        os.environ["PA_XAI_BACKEND"] = "rust"
        fresh = DomainConstraintFuzzer(schema, X_train=train)
        t0 = time.perf_counter()
        fresh._rust_sampling_tables()
        row["sampling_tables_build_ms"] = (time.perf_counter() - t0) * 1000.0
        os.environ["PA_XAI_BACKEND"] = "numpy"

    if "generate_rust_ms" in row:
        for kernel in ("enforce", "enforce_f32", "validity", "generate"):
            ref = row[f"{kernel}_numpy_ms"]
            got = row[f"{kernel}_rust_ms"]
            row[f"{kernel}_speedup"] = ref / got if got > 0 else float("inf")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--json", type=str, default=None)
    args = ap.parse_args()

    print(f"rust extension available: {_backend.rust_available()}")
    print(f"neighborhood={NEIGHBORHOOD} rows, validity sweep={SWEEP} rows, "
          f"train={N_TRAIN} rows, repeats={args.repeats} (median reported)\n")

    rows = [bench_schema(name, args.repeats) for name in SCHEMAS]

    hdr = f"{'schema':<24} {'kernel':<10} {'numpy ms':>10} {'rust ms':>10} {'speedup':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        for kernel, label in (("enforce", f"enforce f64({NEIGHBORHOOD})"),
                              ("enforce_f32", f"enforce f32({NEIGHBORHOOD})"),
                              ("validity", f"validity({SWEEP})"),
                              ("generate", f"generate({NEIGHBORHOOD})")):
            if f"{kernel}_rust_ms" not in r:
                print(f"{r['schema']:<24} {label:<10} {r[f'{kernel}_numpy_ms']:>10.3f} "
                      f"{'-':>10} {'-':>9}")
                continue
            print(f"{r['schema']:<24} {label:<20} {r[f'{kernel}_numpy_ms']:>10.3f} "
                  f"{r[f'{kernel}_rust_ms']:>10.3f} {r[f'{kernel}_speedup']:>8.1f}x")

    if rows and "generate_rust_ms" in rows[0]:
        saved = np.mean([r["generate_numpy_ms"] - r["generate_rust_ms"] for r in rows])
        print(f"\nPer-anchor neighborhood construction saves {saved:.2f} ms on average.")
        print("PA-LIME per-sample latency is that saving plus the model forward pass,")
        print("which the compiled backend does not touch.")
        build = np.mean([r.get("sampling_tables_build_ms", 0.0) for r in rows])
        print(f"One-time sampling-table build: {build:.1f} ms per fuzzer "
              f"({N_TRAIN} training rows), amortised over every anchor it explains.")
        print(f"Copy overhead excluded from the enforce figures: "
              f"{np.mean([r['copy_overhead_ms'] for r in rows]):.3f} ms.")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
