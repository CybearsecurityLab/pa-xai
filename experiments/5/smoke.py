"""Light wiring smoke for the cross-method validity benchmark (spec §Smoke).

Runs on EXISTING (pre-leakage-fix) nsl-kdd models + a few instances to confirm each adapter
returns a valid AdapterOutput, the QueryTap captures matrices, and the table generator emits
a table with the right rows/cols + honest n/a cells.  Does NOT do the full scored run (that
waits for leakage-safe models); nothing here is committed as a scored number.

Gentle by construction: CPU only (CUDA hidden so the GPU retrain is undisturbed), CPU
affinity + NCPUS capped, tiny instance count, TRUSTEE/DeepAID run with smoke-sized params.

Run:  uv run --no-sync python experiments/5/smoke.py
"""

from __future__ import annotations

import os
import sys

# --- gentleness: CPU only, small worker pools (do NOT disturb the GPU retrain) ----------
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NCPUS"] = "8"                    # bounds PA-LIME's _allocated_cpus()
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "8"
try:
    os.sched_setaffinity(0, set(range(8)))  # bounds loky (std-LIME) to 8 cores
except (AttributeError, OSError):
    pass
_real_cpu_count = os.cpu_count
os.cpu_count = lambda: 8                     # bounds std explain_lime n_jobs

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))       # experiments/5
sys.path.insert(0, str(Path(__file__).resolve().parent / "adapters"))

from bench_config import BenchmarkConfig, DeepAIDParams, TrusteeParams, RESULTS  # noqa: E402
from modelbank import load_bundle, build_handles, ModelHandle              # noqa: E402
from indices import build_indices                                          # noqa: E402
from adapters.base import QueryTap                                         # noqa: E402
from adapters.pa import PALimeAdapter, PAIGAdapter                          # noqa: E402
from adapters.std import StdLimeAdapter, StdShapAdapter                     # noqa: E402
from adapters.chilli import ChilliAdapter                                   # noqa: E402
from adapters.trustee_adapter import TrusteeAdapter                         # noqa: E402
from adapters.deepaid import DeepAIDAdapter                                 # noqa: E402
from scoring import score_method, schema_for                               # noqa: E402
from assemble_table import write_outputs                                    # noqa: E402
from prereg import write_prereg                                            # noqa: E402
from pa_xai.core.validity import validity_report                           # noqa: E402

DATASET = "nsl-kdd"
LIMIT = 40
SEED = 0


def main() -> int:
    print("=" * 78)
    print("BENCHMARK HARNESS WIRING SMOKE  (experiments/5)  —  nsl-kdd, existing models")
    print("=" * 78)

    # 0. Freeze pre-registration BEFORE any scored run.
    p = write_prereg()
    print(f"[prereg] frozen -> {p}")

    cfg = BenchmarkConfig()
    print(f"[load] dataset {DATASET} ...", flush=True)
    bundle, exp1cfg = load_bundle(DATASET)
    handles = build_handles(bundle, exp1cfg, models=("dnn", "rf"))
    print(f"[load] handles: {list(handles)}  classes={list(bundle.label_encoder.classes_)}")

    smoke_dir = RESULTS / DATASET
    idx = build_indices(DATASET, bundle, cfg, out_dir=smoke_dir, limit=LIMIT)
    print(f"[indices] explained={len(idx['explained'])} anchors={len(idx['anchors'])} "
          f"udp_audit={len(idx['udp_audit'])} rra_set={len(idx['rra_set'])} "
          f"timing={len(idx['timing_set'])}")
    explained = idx["explained"]

    # Real-data calibration row (§1.5): validity_report on RAW test flows.
    schema = schema_for(DATASET, bundle)
    raw_test = bundle.scaler.inverse_transform(bundle.X_test[:2000])
    cal_vr = validity_report(raw_test, schema, protocol_encoding=schema.protocol_encoding)
    calibration = {"dataset": DATASET, "full": cal_vr.valid_rate, "tier1": cal_vr.tier1_rate,
                   "n": int(cal_vr.n_rows)}
    print(f"[calibration] real-data ceiling: full={cal_vr.valid_rate:.4f} "
          f"tier1={cal_vr.tier1_rate:.4f} (n={cal_vr.n_rows})")

    # smoke-sized params (tiny/fast; scored run uses config defaults)
    trustee_smoke = TrusteeParams(num_iter=4, num_stability_iter=2, num_samples=800, top_k=8)
    deepaid_smoke = DeepAIDParams(ae_epochs=5, ae_batch_size=1024, steps=120, k=5, device="cpu")

    runs = [
        ("PA-LIME", "RF", PALimeAdapter()),
        ("std-LIME", "RF", StdLimeAdapter()),
        ("CHILLI", "RF", ChilliAdapter()),
        ("TRUSTEE", "RF", TrusteeAdapter()),
        ("std-SHAP", "RF", StdShapAdapter()),
        ("PA-IG", "DNN", PAIGAdapter()),
        ("DeepAID", "AE", DeepAIDAdapter()),
    ]

    records, statuses = [], {}
    for label, model_key, adapter in runs:
        if model_key == "AE":
            handle = handles.get("DNN")           # AE arm ignores the classifier handle
        else:
            handle = handles.get(model_key)
        if handle is None:
            statuses[label] = f"blocked (no {model_key} model on disk)"
            print(f"[{label}] BLOCKED: no {model_key} handle"); continue
        predict = handle.wrapper.predict_proba if handle.wrapper else (lambda X: None)
        tap = QueryTap(predict, scaler=bundle.scaler,
                       capacity=cfg.query_reservoir_capacity, seed=SEED)
        try:
            if label == "TRUSTEE":
                ao = adapter.explain(handle, bundle, explained, SEED, tap, params=trustee_smoke)
            elif label == "DeepAID":
                ao = adapter.explain(handle, bundle, explained, SEED, tap,
                                     params=deepaid_smoke, max_interpret=6)
            else:
                ao = adapter.explain(handle, bundle, explained, SEED, tap)
            rec = score_method(DATASET, handle.name, adapter, ao, tap, bundle, idx, handle.wrapper)
            records.append(rec)
            qv = rec["query_validity_full"]
            qtxt = f"{qv['value']:.3f}" if qv.get("value") is not None else f"n/a({qv['na']})"
            print(f"[{label}/{handle.name}] OK  attr={None if ao.attributions is None else ao.attributions.shape} "
                  f"sem={ao.attr_semantics} guar={ao.guarantee} "
                  f"tap_rows={tap.n_rows_seen} query-val-full={qtxt} "
                  f"lat={ao.per_sample_ms if ao.per_sample_ms == ao.per_sample_ms else float('nan'):.2f}ms")
            statuses[label] = "smoke-passed"
        except (ValueError, RuntimeError, MemoryError, ImportError, NotImplementedError,
                FileNotFoundError, KeyError) as e:
            statuses[label] = f"blocked ({type(e).__name__}: {e})"
            print(f"[{label}] BLOCKED: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

    out = write_outputs(records, calibration=calibration, out_dir=smoke_dir)
    print("\n" + "=" * 78)
    print("UNIFIED METRIC TABLE (smoke)")
    print("=" * 78)
    print(out["table"])
    print("\n" + "=" * 78)
    print("PREREG vs MEASURED (reversals are findings, not dropped cells)")
    print("=" * 78)
    for d in out["diff"]["diffs"]:
        flag = "  <-- REVERSED" if d["reversed"] else ""
        print(f"  {d['method']:10} {d['metric']:22} measured={d['measured_value']:.3f} "
              f"[{d['measured_band']}] predicted[{d['predicted_band']}]{flag}")

    print("\n" + "=" * 78)
    print("ADAPTER STATUS")
    print("=" * 78)
    for label, st in statuses.items():
        print(f"  {label:10} : {st}")
    print(f"\n[outputs] {smoke_dir}/benchmark_metrics.json, prereg_vs_measured.json, "
          f"benchmark_table.txt")
    os.cpu_count = _real_cpu_count
    n_pass = sum(1 for s in statuses.values() if s == "smoke-passed")
    print(f"\nSMOKE: {n_pass}/{len(runs)} adapters smoke-passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
