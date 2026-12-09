"""Impossible-attribution mass for LIME, averaged over seeds rather than one draw.

The headline span the paper quotes rests on LIME cells, and LIME is the one
explainer whose output changes between runs. The campaign stores a single
attribution matrix per (model, method), so every LIME cell in the impossible-mass
artifact is one draw, and the span's endpoints inherit that draw's luck. This
recomputes the LIME cells properly: a fresh attribution per seed, the metric
scored per seed, and the SCORES averaged.

The averaging is on the scores, never the attributions. Averaging attribution
vectors first would build a consensus explanation no run produced, and it would
score better on this metric than any real run does.

Only the flows the metric is defined on are explained: non-TCP flows, where
TCP-only features are impossible. That is a few hundred per dataset rather than
the campaign's 5,000, which is what makes a multi-seed run affordable.

Run:
    PA_EXP1_RESULTS_ROOT=experiments/1/results/leakage_safe \
    uv run --no-sync python experiments/1/exp_impossible_mass_seeded.py \
        --datasets cic-ids-2017 cse-cic-ids2018 unsw-nb15 --seeds 5
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "1"))
sys.path.insert(0, str(REPO))

from _results_root import results_root  # noqa: E402
from config import load_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from explainers import explain_lime  # noqa: E402
from models import DNNWrapper, RFWrapper, XGBWrapper, load_models  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP, pa_explain_lime  # noqa: E402

from pa_xai.core.alignment import align_schema  # noqa: E402
from pa_xai.core.schemas import get_schema  # noqa: E402

RESULTS = Path(results_root())
TOP_K = 10


def _is_tcp(p: float, encoding: str) -> bool:
    return int(round(p)) == 6 if encoding == "integer" else p > 0.5


def impossible_mass(attrs: np.ndarray, impossible_idx) -> tuple[float, float]:
    """Share of |attribution| landing on impossible features, and top-10 hit rate."""
    a = np.abs(np.asarray(attrs, dtype=np.float64))
    total = a.sum(axis=1)
    total[total == 0] = np.nan
    mass = a[:, impossible_idx].sum(axis=1) / total
    imp = set(impossible_idx)
    hit = np.array([len(set(np.argsort(r)[::-1][:TOP_K]) & imp) > 0 for r in a])
    return float(np.nanmean(mass)), float(np.mean(hit))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"])
    ap.add_argument("--models", nargs="+", default=["DNN", "RF", "XGB"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_path = Path(args.out or RESULTS / "impossible_mass_seeded.json")

    cfg = load_config()
    device = torch.device("cpu")
    rows, notes = [], []

    for ds in args.datasets:
        bundle = load_dataset(ds, cfg.data)
        schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), bundle.feature_names)
        if schema.protocol_index is None or not schema.tcp_only_indices:
            notes.append({"dataset": ds, "reason": "no protocol split or no TCP-only "
                                                   "features; metric undefined"})
            continue
        tcp_only = schema.tcp_only_indices

        idx_path = RESULTS / "normal" / ds / "explanations" / "explain_indices.npy"
        if not idx_path.exists():
            notes.append({"dataset": ds, "reason": f"missing {idx_path}"})
            continue
        idx = np.load(idx_path)
        X = bundle.X_test[idx]
        raw_proto = bundle.scaler.inverse_transform(X)[:, schema.protocol_index]
        udp = ~np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
        if not udp.any():
            notes.append({"dataset": ds, "reason": "no non-TCP flows among the "
                                                   "explained set"})
            continue
        Xe = np.asarray(X[udp], dtype=np.float32)
        print(f"[{ds}] {len(Xe)} non-TCP flows, {len(tcp_only)} TCP-only features",
              flush=True)

        names = list(bundle.feature_names)
        dnn, rf, xgb, _ = load_models(
            cfg.models_dir, bundle.dataset_name, bundle.X_train.shape[1],
            bundle.num_classes, cfg.dnn, device,
            models=[m.lower() for m in args.models],
            expected_split_mode=bundle.split_info.get("split_mode"))
        # load_models returns the bare estimators; the explainers need the wrappers'
        # unified predict_proba (label remapping for XGBoost, batching for the net).
        available = {}
        if dnn is not None:
            available["DNN"] = DNNWrapper(dnn, device)
        if rf is not None:
            available["RF"] = RFWrapper(rf, bundle.num_classes)
        if xgb is not None:
            # The booster is serialized with a GPU predictor. It needs a visible
            # device to deserialize, but every prediction here runs on CPU, so pin
            # it immediately: a GPU held by another process would otherwise fail
            # mid-run rather than at load.
            try:
                xgb.set_params(device="cpu")
                if hasattr(xgb, "get_booster"):
                    xgb.get_booster().set_param({"device": "cpu"})
            except (AttributeError, ValueError) as exc:
                print(f"  [{ds}] could not pin XGBoost to CPU: "
                      f"{type(exc).__name__}: {exc}", flush=True)
            available["XGB"] = XGBWrapper(xgb, bundle.num_classes)

        for model_name in args.models:
            model = available.get(model_name)
            if model is None:
                notes.append({"dataset": ds, "model": model_name,
                              "reason": "model not loaded"})
                continue
            predict_fn = model.predict_proba

            for mode in ("normal", "protocol-aware"):
                per_seed_mass, per_seed_hit = [], []
                for k in range(args.seeds):
                    lime_cfg = replace(cfg.explainer, lime_seed=k)
                    if mode == "normal":
                        res = explain_lime(predict_fn, Xe, bundle.X_train, names,
                                           bundle.num_classes, model_name, lime_cfg)
                    else:
                        res = pa_explain_lime(predict_fn, Xe, bundle.X_train,
                                              bundle.dataset_name, model_name,
                                              lime_cfg, None, None, names,
                                              bundle.scaler)
                    m, h = impossible_mass(res.attributions, tcp_only)
                    per_seed_mass.append(m)
                    per_seed_hit.append(h)
                    print(f"  [{ds}/{model_name}/{mode}] seed {k + 1}/{args.seeds} "
                          f"mass={m:.4f} top10={h:.4f}", flush=True)

                arr = np.asarray(per_seed_mass, dtype=float)
                rows.append({
                    "dataset": ds, "mode": mode, "model": model_name, "method": "LIME",
                    "n_udp_flows": int(len(Xe)), "n_tcp_only_feats": len(tcp_only),
                    "n_seeds": args.seeds,
                    "impossible_mass_frac": float(arr.mean()),
                    "impossible_mass_sd_over_seeds": float(arr.std(ddof=1))
                    if len(arr) > 1 else 0.0,
                    "impossible_mass_per_seed": [float(v) for v in arr],
                    "top10_impossible_rate": float(np.mean(per_seed_hit)),
                    "top10_per_seed": [float(v) for v in per_seed_hit],
                })
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps({"rows": rows, "skipped": notes},
                                               indent=2))
                print(f"  -> {ds}/{model_name}/{mode} mean {arr.mean():.4f} "
                      f"sd {arr.std(ddof=1) if len(arr) > 1 else 0:.4f}", flush=True)

    out_path.write_text(json.dumps({"rows": rows, "skipped": notes}, indent=2))
    print(f"wrote {out_path}: {len(rows)} cells, {len(notes)} skipped", flush=True)
    print("IMPMASS_SEEDED_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
