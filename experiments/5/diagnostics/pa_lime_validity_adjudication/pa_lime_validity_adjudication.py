"""Decisive experiment: is PA-LIME query-point invalidity a construction gap or a
measurement (float32 round-trip) artifact?

For every explained anchor in the frozen benchmark index set, generate the PA-LIME
neighborhood EXACTLY as the exp5 benchmark does (same fuzzer construction, same
num_samples=2000, sigma=0.1, same float32 scaled-space anchors), and score protocol
validity on:

  (i)   RAW      — the ConstraintEnforcer's float64 output, captured directly from
                   inside fuzzer.generate via an _enforce_grouped spy (this is the
                   matrix the enforcer actually produced, before any re-scaling);
  (ii)  BENCH    — the float32 scaled neighborhood the model is actually queried on,
                   inverse-transformed with bundle.scaler.inverse_transform, i.e.
                   byte-for-byte the QueryTap.sampled_matrix_raw() path the
                   benchmark scores;
  (iii) REAL-RT  — control: the REAL X_test anchor rows themselves (already float32
                   scaled in the bundle) inverse-transformed the same way.  Real
                   flows pass the raw-unit check at 98.7%; whatever they score HERE
                   is the measurement ceiling of the benchmark's representation.

Also checks enforce() idempotence on the captured raw matrices, and dumps the
scaler's data_min_/data_max_ for the worst-range features (CSE corrupt-row check).

Usage: uv run --no-sync python <this file> <dataset> (from repo root)
Writes JSON next to this script: adjudication_<dataset>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/resbears/Downloads/pa-xai")
os.environ.setdefault("PA_EXP1_RESULTS_ROOT", "experiments/1/results/leakage_safe")
sys.path.insert(0, str(REPO / "experiments" / "5"))
import bench_config  # noqa: E402  (adds experiments/1 + repo root to sys.path)

from modelbank import load_bundle  # noqa: E402
from scoring import schema_for  # noqa: E402
from pa_xai import ProtocolAwareLIME  # noqa: E402
from pa_xai.core.alignment import tcp_label_value_for  # noqa: E402
from pa_xai.core import backend as _backend  # noqa: E402
from pa_xai.core.validity import validity_report, ALL_CATEGORIES  # noqa: E402
from pa_xai.core.constraints import ConstraintEnforcer  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
NUM_SAMPLES = 2000       # exp1 config lime_num_samples (verified: config.py:145)
SIGMA = 0.1              # explain_batch default; pa_explain_lime does not override


class Acc:
    """Accumulate validity_report tallies across anchors."""

    def __init__(self):
        self.n = 0
        self.full = 0
        self.t1 = 0
        self.t2 = 0
        self.cat = {c: 0 for c in ALL_CATEGORIES}

    def add(self, rep):
        self.n += rep.n_rows
        self.full += int(rep.per_row_valid.sum())
        self.t1 += int(rep.tier1_valid.sum())
        self.t2 += int(rep.tier2_valid.sum())
        for c, cnt in rep.per_constraint_violation_counts.items():
            self.cat[c] += int(cnt)

    def summary(self):
        if not self.n:
            return {}
        return {
            "n_rows": self.n,
            "full_valid_rate": self.full / self.n,
            "tier1_rate": self.t1 / self.n,
            "tier2_rate": self.t2 / self.n,
            "per_family_violation_rate": {
                c: self.cat[c] / self.n for c in ALL_CATEGORIES if self.cat[c] > 0
            },
        }


def main(dataset: str) -> None:
    t0 = time.time()
    print(f"[{dataset}] backend={_backend.backend_name()}", flush=True)
    bundle, cfg = load_bundle(dataset)
    print(f"[{dataset}] bundle loaded in {time.time()-t0:.0f}s  "
          f"X_test dtype={bundle.X_test.dtype} shape={bundle.X_test.shape}", flush=True)

    schema = schema_for(dataset, bundle)
    idxf = np.load(REPO / "experiments" / "5" / "results" / dataset / "benchmark_indices.npz")
    explained = np.asarray(idxf["explained"])
    print(f"[{dataset}] explained anchors: {len(explained)}", flush=True)

    # Mirror pa_explain_lime's fuzzer construction exactly (incl. CSE subsample).
    X_train = bundle.X_train
    if X_train.shape[0] > 200_000:
        _rng = np.random.default_rng(0)
        X_train = X_train[_rng.choice(X_train.shape[0], 100_000, replace=False)]
        print(f"[{dataset}] subsampled X_train to {X_train.shape[0]} (mirrors pa_explain_lime)",
              flush=True)
    explainer = ProtocolAwareLIME(
        schema, X_train=X_train,
        tcp_label_value=tcp_label_value_for(schema),
        scaler=bundle.scaler,
    )
    fz = explainer.fuzzer
    assert not _backend.use_rust(), "benchmark ran the numpy reference path; keep parity"

    # Spy on _enforce_grouped: in scaler mode it receives the float64 RAW matrix and
    # enforces in place; after it returns, that matrix IS the enforcer's raw output.
    captured_raw: list[np.ndarray] = []
    orig_enforce_grouped = fz._enforce_grouped

    def spy(nb, *a, **k):
        orig_enforce_grouped(nb, *a, **k)
        captured_raw.append(nb.copy())

    fz._enforce_grouped = spy

    acc_raw = Acc()          # (i)  enforcer float64 output, scored directly
    acc_bench = Acc()        # (ii) float32 scaled -> scaler.inverse_transform (benchmark path)
    idem_max_delta = 0.0
    idem_checked = 0

    enforcer = ConstraintEnforcer(schema)
    np.random.seed(20260802)   # fuzzer draws from NumPy global stream

    n_anchors = len(explained)
    for j, ei in enumerate(explained):
        x_row = bundle.X_test[int(ei)]           # float32 scaled, exactly as the adapter passes
        captured_raw.clear()
        nb32 = fz.generate(x_row, NUM_SAMPLES, SIGMA)
        assert nb32.dtype == np.float32, nb32.dtype
        assert captured_raw, "spy captured nothing"
        raw64 = np.concatenate(captured_raw, axis=0) if len(captured_raw) > 1 else captured_raw[0]
        assert raw64.shape[0] == NUM_SAMPLES, raw64.shape

        # (i) enforcer output directly (raw float64)
        acc_raw.add(validity_report(raw64, schema, protocol_encoding=schema.protocol_encoding))

        # (ii) exactly the benchmark's path: float32 scaled rows -> float64 ingest
        #      -> scaler.inverse_transform (QueryTap.sampled_matrix_raw)
        bench_raw = bundle.scaler.inverse_transform(np.asarray(nb32, dtype=np.float64))
        acc_bench.add(validity_report(bench_raw, schema,
                                      protocol_encoding=schema.protocol_encoding))

        # idempotence probe on a subsample of anchors (raw space, per protocol group)
        if j % 50 == 0:
            re = raw64.copy()
            encoding, tcp_v, udp_v, icmp_v = fz._resolve_encoding(
                raw64[0] if fz.scaler is None else
                (x_row.astype(np.float64) * fz._data_range + fz._data_min))
            s = schema
            if s.protocol_index is not None:
                for proto in np.unique(re[:, s.protocol_index]):
                    m = re[:, s.protocol_index] == proto
                    g = re[m]
                    enforcer.enforce(g, protocol_value=float(proto),
                                     protocol_encoding=encoding,
                                     tcp_label_value=tcp_v, udp_label_value=udp_v,
                                     icmp_label_value=icmp_v)
                    re[m] = g
            else:
                enforcer.enforce(re, protocol_value=None, protocol_encoding=encoding,
                                 tcp_label_value=tcp_v, udp_label_value=udp_v,
                                 icmp_label_value=icmp_v)
            idem_max_delta = max(idem_max_delta, float(np.max(np.abs(re - raw64))))
            idem_checked += 1

        if (j + 1) % 100 == 0:
            print(f"[{dataset}] {j+1}/{n_anchors} anchors  "
                  f"raw_full={acc_raw.full/acc_raw.n:.4f}  "
                  f"bench_full={acc_bench.full/acc_bench.n:.4f}", flush=True)

    # (iii) control: REAL test rows through the SAME representation the benchmark scores
    real_raw = bundle.scaler.inverse_transform(
        np.asarray(bundle.X_test[explained], dtype=np.float64))
    rep_real = validity_report(real_raw, schema, protocol_encoding=schema.protocol_encoding)
    acc_real = Acc(); acc_real.add(rep_real)

    # scaler range diagnostics (CSE corrupt-row premise)
    rng = (bundle.scaler.data_max_ - bundle.scaler.data_min_).astype(np.float64)
    worst = np.argsort(rng)[::-1][:8]
    range_diag = [
        {"feature": bundle.feature_names[int(i)],
         "data_min": float(bundle.scaler.data_min_[int(i)]),
         "data_max": float(bundle.scaler.data_max_[int(i)]),
         "range": float(rng[int(i)]),
         "float32_step_at_mid": float(rng[int(i)] * np.finfo(np.float32).eps / 2)}
        for i in worst
    ]

    out = {
        "dataset": dataset,
        "backend": _backend.backend_name(),
        "num_samples": NUM_SAMPLES,
        "sigma": SIGMA,
        "n_anchors": int(n_anchors),
        "x_test_dtype": str(bundle.X_test.dtype),
        "raw_enforcer_output": acc_raw.summary(),
        "benchmark_float32_roundtrip": acc_bench.summary(),
        "real_rows_same_roundtrip_control": acc_real.summary(),
        "idempotence": {"n_neighborhoods_checked": idem_checked,
                        "max_abs_delta_on_reenforce": idem_max_delta},
        "scaler_worst_ranges": range_diag,
        "elapsed_s": time.time() - t0,
    }
    out_path = OUT_DIR / f"adjudication_{dataset}.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"[{dataset}] DONE -> {out_path}", flush=True)
    print(json.dumps({k: out[k] for k in
                      ("raw_enforcer_output", "benchmark_float32_roundtrip",
                       "real_rows_same_roundtrip_control", "idempotence")}, indent=1),
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
