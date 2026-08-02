"""Paired frozen instance sets shared by ALL methods (spec §1.3).

Drawn ONCE per dataset from the leakage-safe test split and saved to
``results/<dataset>/benchmark_indices.npz`` so every adapter consumes exactly the same
rows (paired comparisons — exp1's paired-index guardrail generalized).  The scorer refuses
to score any ``.npy`` whose row count mismatches ``anchors``.

Sets:
  anchors    : ``n_anchors`` stratified test flows — attributions/faithfulness/latency/RRA.
  udp_audit  : protocol-mismatched (non-TCP) anchors, topped up to >= ``n_udp_min`` from
               the test pool — impossible-mass + top-10 audit.  Empty when the dataset has
               no protocol split / no tcp_only features.
  rra_set    : LOIC-UDP attack flows (CSE-CIC-IDS2018 only), else empty.
  timing_set : first ``n_timing`` anchors — uniform latency measurement.

All index arrays are positions into ``bundle.X_test``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from bench_config import BenchmarkConfig, RESULTS
from pa_xai.core.schemas import get_schema, _is_tcp
from pa_xai.core.alignment import align_schema
from pa_explainers import DATASET_SCHEMA_MAP

# LOIC-UDP expert-set class names (exp_rra_udp precedent).
UDP_ATTACKS = ("DDoS attack-LOIC-UDP", "DDOS attack-LOIC-UDP")


def _stratified_anchor_indices(y: np.ndarray, n: int, rng) -> np.ndarray:
    """Stratified sample of ``n`` positions across classes present in y."""
    n = min(n, len(y))
    classes, counts = np.unique(y, return_counts=True)
    # proportional allocation, at least 1 per present class where possible
    alloc = np.maximum(1, np.round(counts / counts.sum() * n)).astype(int)
    picked: list[int] = []
    for c, k in zip(classes, alloc):
        idx_c = np.where(y == c)[0]
        take = min(k, len(idx_c))
        picked.extend(rng.choice(idx_c, size=take, replace=False).tolist())
    picked = np.array(sorted(set(picked)))
    if len(picked) > n:
        picked = np.array(sorted(rng.choice(picked, size=n, replace=False)))
    return picked.astype(np.int64)


def build_indices(dataset: str, bundle, cfg: BenchmarkConfig, out_dir: Path | None = None,
                  limit: int | None = None) -> dict:
    """Build + persist benchmark_indices.npz for one dataset.  Returns the index dict."""
    rng = np.random.default_rng(cfg.index_seed)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[dataset]), bundle.feature_names)

    y_test = np.asarray(bundle.y_test)
    n_anchors = cfg.n_anchors if limit is None else min(limit, cfg.n_anchors)
    anchors = _stratified_anchor_indices(y_test, n_anchors, rng)

    # UDP audit set: non-TCP anchors + top-up from the full test pool.
    udp_audit = np.array([], dtype=np.int64)
    if schema.protocol_index is not None and schema.tcp_only_indices:
        pidx = schema.protocol_index
        enc = schema.protocol_encoding
        raw_all = bundle.scaler.inverse_transform(bundle.X_test)[:, pidx]
        is_tcp_all = np.array([_is_tcp(float(p), enc) for p in raw_all])
        non_tcp_all = np.where(~is_tcp_all)[0]
        non_tcp_anchors = anchors[np.isin(anchors, non_tcp_all)]
        target = cfg.n_udp_min if limit is None else min(limit, cfg.n_udp_min)
        need = max(0, target - len(non_tcp_anchors))
        pool = np.setdiff1d(non_tcp_all, non_tcp_anchors, assume_unique=False)
        topup = rng.choice(pool, size=min(need, len(pool)), replace=False) if need and len(pool) else np.array([], dtype=np.int64)
        udp_audit = np.array(sorted(set(non_tcp_anchors.tolist()) | set(topup.tolist())), dtype=np.int64)

    # RRA set: LOIC-UDP attack flows (CSE only).
    rra_set = np.array([], dtype=np.int64)
    classes = [str(c) for c in bundle.label_encoder.classes_]
    udp_ids = [i for i, c in enumerate(classes) if c in UDP_ATTACKS]
    if udp_ids and schema.protocol_index is not None:
        pidx = schema.protocol_index
        enc = schema.protocol_encoding
        sel = np.isin(y_test, udp_ids)
        raw = bundle.scaler.inverse_transform(bundle.X_test)[:, pidx]
        is_udp = ~np.array([_is_tcp(float(p), enc) for p in raw])
        rra_set = np.where(sel & is_udp)[0].astype(np.int64)
        if limit is not None:
            rra_set = rra_set[:limit]

    timing_set = anchors[: (cfg.n_timing if limit is None else min(limit, cfg.n_timing))]

    # Master EXPLAINED set = union of every scored set, so a SINGLE adapter pass yields
    # paired attributions for all metrics (the scorer derives per-set boolean masks into
    # this array via np.isin — anchors/udp/rra/timing stay as absolute X_test positions).
    explained = np.array(
        sorted(set(anchors.tolist()) | set(udp_audit.tolist())
               | set(rra_set.tolist()) | set(timing_set.tolist())),
        dtype=np.int64,
    )

    idx = {
        "explained": explained,
        "anchors": anchors,
        "udp_audit": udp_audit,
        "rra_set": rra_set,
        "timing_set": timing_set,
    }
    out_dir = out_dir or (RESULTS / dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "benchmark_indices.npz", **idx)
    return idx


def load_indices(dataset: str, out_dir: Path | None = None) -> dict:
    out_dir = out_dir or (RESULTS / dataset)
    with np.load(out_dir / "benchmark_indices.npz") as f:
        return {k: f[k] for k in f.files}
