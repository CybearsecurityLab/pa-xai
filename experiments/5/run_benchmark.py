"""Scored-run runner for the cross-method validity benchmark (spec §1.1, Fable B6).

ONE process per dataset (fan out with the exp1 pattern — LIME arms already saturate cores
via loky, so methods run SERIAL inside a dataset process).  Per process:

  * load the bundle + classifier handles ONCE and reuse them across every method (no reload);
  * load the un-SMOTE'd real training pool ONCE (TRUSTEE primary distill pool, B3);
  * train the DeepAID benign AE ONCE and cache it (B6 — Arm A/B + reruns reuse one detector);
  * run each method's SCORED pass on the shared frozen ``explained`` index set;
  * run the §2.8 LATENCY pass (per-sample, one-at-a-time on ``timing_set``, fixed thread
    budget) — NOT a batch average that would advantage batched-predict methods;
  * APPEND/merge results (never overwrite — memory append-rule) via ``write_outputs``.

Device: ``--device auto`` puts DNN/AE work on one CUDA GPU when available AND the free-RAM
gate passes; RF/XGB/LIME-family stay on CPU with a pinned thread budget (the shared-node
contamination lesson).  This runner does NOT launch the full scored span — call it per
dataset/method; the foundation (leakage-safe retrain / CIC re-split) must be clean first.

Example (CPU smoke, one dataset/one method):
  uv run --no-sync python experiments/5/run_benchmark.py \
      --dataset nsl-kdd --methods PA-SHAP --models rf --device cpu --limit 40 \
      --out-dir experiments/5/results/_runner_smoke
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))            # experiments/5
sys.path.insert(0, str(Path(__file__).resolve().parent / "adapters"))

import numpy as np  # noqa: E402


def _free_gb() -> float:
    """Available RAM in GB from /proc/meminfo (no psutil dependency)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return float("inf")


def _wait_for_ram(min_gb: float, log=print) -> None:
    """Block until free RAM exceeds ``min_gb`` (parallelize-hardware memory gate)."""
    while _free_gb() <= min_gb:
        log(f"[mem-gate] free {_free_gb():.0f}GB <= {min_gb:.0f}GB; waiting...")
        time.sleep(30)


def _pin_cpu_threads(n_threads: int) -> None:
    """Fix the CPU thread budget (recorded per row) — the shared-node 30x contamination
    lesson: LIME/CHILLI must run under a pinned, disclosed budget."""
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["NCPUS"] = str(n_threads)
    os.environ["LOKY_MAX_CPU_COUNT"] = str(n_threads)
    try:
        os.sched_setaffinity(0, set(range(n_threads)))
    except (AttributeError, OSError):
        pass


def _resolve_device(requested: str, min_gb: float) -> str:
    """cpu | gpu | auto -> concrete torch device string."""
    if requested == "cpu":
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available() and _free_gb() > min_gb:
            return "cuda"
    except (ImportError, RuntimeError, AssertionError):
        pass
    if requested == "gpu":
        print("[device] gpu requested but CUDA unavailable; falling back to cpu")
    return "cpu"


# Method -> (adapter module, class).  DeepAID/TRUSTEE take extra kwargs assembled below.
_ADAPTERS = {
    "PA-LIME":     ("pa", "PALimeAdapter"),
    "PA-SHAP":     ("pa", "PAShapAdapter"),
    "PA-IG":       ("pa", "PAIGAdapter"),
    "PA-DeepLIFT": ("pa", "PADeepLiftAdapter"),
    "std-LIME":    ("std", "StdLimeAdapter"),
    "std-SHAP":    ("std", "StdShapAdapter"),
    "std-IG":      ("std", "StdIGAdapter"),
    "std-DeepLIFT": ("std", "StdDeepLiftAdapter"),
    "CHILLI":      ("chilli", "ChilliAdapter"),
    "TRUSTEE":     ("trustee_adapter", "TrusteeAdapter"),
    "DeepAID":     ("deepaid", "DeepAIDAdapter"),
    "LEMNA":       ("lemna", "LemnaAdapter"),
    "xNIDS":       ("xnids", "XnidsAdapter"),
}
# Which classifier handle each method attaches to (DeepAID's AE arm ignores it).
_MODEL_FOR = {"PA-IG": "DNN", "PA-DeepLIFT": "DNN", "DeepAID": "DNN",
              "std-IG": "DNN", "std-DeepLIFT": "DNN"}
_GPU_METHODS = {"PA-IG", "PA-DeepLIFT", "DeepAID"}   # gradient / AE — route to GPU when free


def _load_adapter(method: str):
    import importlib
    mod, cls = _ADAPTERS[method]
    return getattr(importlib.import_module(f"adapters.{mod}"), cls)()


def _method_kwargs(method, *, cfg, ae_bundle, real_pool, max_interpret):
    """Per-method explain() kwargs (cached AE, real distill pool, DeepAID cap)."""
    kw = {}
    if method == "DeepAID":
        kw["params"] = cfg.deepaid
        kw["ae_bundle"] = ae_bundle
        if max_interpret is not None:
            kw["max_interpret"] = max_interpret
    elif method == "TRUSTEE":
        kw["params"] = cfg.trustee
        kw["real_pool"] = real_pool          # B3 primary: un-SMOTE'd real rows
    return kw


def _latency_pass(adapter, method, handle, bundle, timing_idx, seed, explain_kwargs,
                  thread_budget, hardware, scored_rec):
    """§2.8 uniform latency: per-sample, one flow at a time on ``timing_set``.

    Methods with a one-time setup cost (TRUSTEE distill) keep their scored-pass two-part
    latency (distill_s + per-instance walk) — re-distilling per row would be meaningless.
    All other methods are re-timed one flow at a time so a batched-predict method cannot hide
    behind a batch average.  A NULL tap is used so latency never includes tap-only passes.
    """
    from adapters.base import QueryTap
    protocol = {"timing_set_n": int(len(timing_idx)), "thread_budget": thread_budget,
                "hardware": hardware, "mode": "per-sample (one-at-a-time)"}
    if "distill_s" in scored_rec.get("extras", {}):
        # TRUSTEE: reuse scored-pass numbers (distill one-time; walk already per-instance).
        # Re-distilling per timing row would be meaningless; the walk latency is the honest
        # per-sample cost, reported alongside the one-time distill_s.
        protocol["mode"] = "scored-pass two-part (distill_s + per-instance walk)"
        walk_ms = scored_rec.get("latency", {}).get("value", {})
        walk_ms = walk_ms.get("per_sample_ms") if isinstance(walk_ms, dict) else None
        return {"per_sample_ms": walk_ms, "protocol": protocol}
    null_predict = handle.wrapper.predict_proba if handle.wrapper else (lambda X: None)
    t0 = time.time()
    for j in timing_idx:
        tap = QueryTap(null_predict, scaler=bundle.scaler, capacity=1, seed=seed)
        adapter.explain(handle, bundle, np.asarray([j]), seed, tap, **explain_kwargs)
    total = time.time() - t0
    protocol["per_sample_ms"] = (total / max(1, len(timing_idx))) * 1000.0
    return {"per_sample_ms": protocol["per_sample_ms"], "protocol": protocol}


def run_dataset(dataset, methods, models, device_req, limit, out_dir, seed, min_gb,
                thread_budget, max_interpret, do_latency):
    _pin_cpu_threads(thread_budget)
    device = _resolve_device(device_req, min_gb)
    hardware = f"device={device}, OMP={thread_budget}"
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""      # keep off the retrain GPUs

    from bench_config import BenchmarkConfig
    from modelbank import load_bundle, build_handles, load_presmote_train
    from indices import build_indices, load_indices
    from adapters.base import QueryTap
    from adapters.deepaid import build_benign_ae
    from scoring import score_method, schema_for
    from assemble_table import write_outputs
    from prereg import write_prereg
    from pa_xai.core.validity import quantization_steps, validity_report

    cfg = BenchmarkConfig()
    # Freeze receipt must already exist (B5) — write it if missing (idempotent copy of §3).
    write_prereg()

    _wait_for_ram(min_gb)
    print(f"[load] {dataset} bundle + handles {models} (device={device}) ...", flush=True)
    bundle, exp1cfg = load_bundle(dataset)
    handles = build_handles(bundle, exp1cfg, models=tuple(models),
                            device=__import__("torch").device(device))

    idx_dir = out_dir / dataset
    idx_path = idx_dir / "benchmark_indices.npz"
    idx = load_indices(dataset, idx_dir) if idx_path.exists() else \
        build_indices(dataset, bundle, cfg, out_dir=idx_dir, limit=limit)
    explained = idx["explained"]
    timing_idx = idx["timing_set"]
    print(f"[indices] explained={len(explained)} timing={len(timing_idx)}")

    # Calibration ceiling (§1.5).  Two populations, both uncapped: the flows the
    # methods are actually scored on, which is the row that belongs beside them in
    # the table, and the whole test split, which is the dataset-level ceiling.
    # Scoring the ceiling on a leading slice of the test set put a number from a
    # different set of flows next to the per-method cells.
    schema = schema_for(dataset, bundle)
    raw_anchor = bundle.scaler.inverse_transform(bundle.X_test[explained])
    fsteps = quantization_steps(bundle.scaler)
    cal_vr = validity_report(raw_anchor, schema, protocol_encoding=schema.protocol_encoding,
                             feature_steps=fsteps)
    raw_all = bundle.scaler.inverse_transform(bundle.X_test)
    all_vr = validity_report(raw_all, schema, protocol_encoding=schema.protocol_encoding,
                             feature_steps=fsteps)
    calibration = {"dataset": dataset, "full": cal_vr.valid_rate, "tier1": cal_vr.tier1_rate,
                   "n": int(cal_vr.n_rows), "population": "explained anchors",
                   "test_split_full": all_vr.valid_rate, "test_split_tier1": all_vr.tier1_rate,
                   "test_split_n": int(all_vr.n_rows)}
    print(f"[calibration] anchors full={cal_vr.valid_rate:.4f} (n={cal_vr.n_rows})  "
          f"whole test split full={all_vr.valid_rate:.4f} (n={all_vr.n_rows})")

    # One-time shared artifacts (loaded/trained ONCE, reused across methods).
    real_pool = None
    if "TRUSTEE" in methods:
        print("[trustee] loading un-SMOTE'd real distill pool (B3) ...", flush=True)
        real_pool = load_presmote_train(dataset, exp1cfg)
    ae_bundle = None
    if "DeepAID" in methods:
        print("[deepaid] training + caching benign AE (B6) ...", flush=True)
        _wait_for_ram(min_gb)
        ae_bundle = build_benign_ae(bundle, cfg.deepaid, seed)

    records = []
    for method in methods:
        model_key = _MODEL_FOR.get(method, models[0].upper())
        handle = handles.get(model_key)
        if handle is None:
            print(f"[{method}] SKIP: no {model_key} handle")
            continue
        _wait_for_ram(min_gb)
        adapter = _load_adapter(method)
        explain_kwargs = _method_kwargs(method, cfg=cfg, ae_bundle=ae_bundle,
                                        real_pool=real_pool, max_interpret=max_interpret)
        predict = handle.wrapper.predict_proba if handle.wrapper else (lambda X: None)
        tap = QueryTap(predict, scaler=bundle.scaler,
                       capacity=cfg.query_reservoir_capacity, seed=seed)
        t0 = time.time()
        ao = adapter.explain(handle, bundle, explained, seed, tap, **explain_kwargs)
        rec = score_method(dataset, handle.name, adapter, ao, tap, bundle, idx, handle.wrapper)

        # §2.8 latency pass (separate, uniform, per-sample).
        if do_latency and timing_idx.size:
            lat = _latency_pass(adapter, method, handle, bundle, timing_idx, seed,
                                explain_kwargs, thread_budget, hardware, rec)
            per_ms = lat["per_sample_ms"]
            latval = {"per_sample_ms": per_ms, "protocol_2_8": lat["protocol"]}
            if "distill_s" in ao.extras:
                latval["distill_s"] = ao.extras["distill_s"]
            rec["latency"] = {"value": latval, "na": None}
        rec.setdefault("hardware", hardware)
        records.append(rec)
        qv = rec["query_validity_full"]
        qtxt = f"{qv['value']:.3f}" if qv.get("value") is not None else f"n/a"
        print(f"[{method}/{rec['model']}] scored in {time.time()-t0:.1f}s  "
              f"query-val={qtxt}  n_scored={rec.get('n_scored_rows')}")

    out = write_outputs(records, calibration=calibration, out_dir=idx_dir, append=True)
    print(f"\n[outputs] {idx_dir}/benchmark_metrics.json (append-merged), "
          f"benchmark_table.txt, prereg_vs_measured.json")
    print("\n" + out["table"])
    n_rev = sum(1 for d in out["diff"]["diffs"] if d["reversed"])
    print(f"\n[prereg-gate] {n_rev} reversal(s)/finding(s) flagged "
          f"(printed as results, never dropped).")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="exp5 cross-method validity benchmark runner")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--methods", required=True,
                    help="comma list, e.g. PA-LIME,std-LIME,DeepAID,TRUSTEE")
    ap.add_argument("--models", default="rf", help="comma list of classifier models (rf,dnn,xgb)")
    ap.add_argument("--device", default="auto", choices=("cpu", "gpu", "auto"))
    ap.add_argument("--limit", type=int, default=None,
                    help="cap index-set sizes; wiring smoke only, and the results are "
                         "written to a _smoke directory that the paper never reads")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=60.0, help="RAM gate threshold")
    ap.add_argument("--threads", type=int, default=8, help="pinned CPU thread budget")
    ap.add_argument("--max-interpret", type=int, default=None,
                    help="rejected: capping DeepAID's searched rows scores its row on a "
                         "different population from the rest of the table")
    ap.add_argument("--no-latency", action="store_true", help="skip the §2.8 timing pass")
    args = ap.parse_args()

    from bench_config import RESULTS
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS
    if args.limit is not None:
        # A capped run is a wiring check, and its numbers have twice been inherited
        # by a later run and reported as if measured at full scale. It writes to its
        # own directory so that cannot happen again.
        out_dir = out_dir.parent / f"{out_dir.name}_smoke_limit{args.limit}" \
            if out_dir.name != "results" else out_dir / f"_smoke_limit{args.limit}"
        print(f"[smoke] --limit {args.limit}: writing to {out_dir}, which the paper never reads")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in _ADAPTERS]
    if unknown:
        raise SystemExit(f"unknown methods: {unknown}; valid: {sorted(_ADAPTERS)}")
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    run_dataset(args.dataset, methods, models, args.device, args.limit, out_dir,
                args.seed, args.min_free_gb, args.threads, args.max_interpret,
                do_latency=not args.no_latency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
