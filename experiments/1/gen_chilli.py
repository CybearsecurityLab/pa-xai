"""Backfill CHILLI attributions into the EXISTING normal-mode explanation dir.

Modeled on gen_std_dnn_lime.py. CHILLI (arXiv:2407.07521) is a distribution-aware
LIME variant; this script enters it into the already-run campaign WITHOUT
re-running the other explainers.

It reads the EXISTING `results/normal/{ds}/explanations/explain_indices.npy` so
CHILLI rows align 1:1 with the already-saved LIME/SHAP rows (this alignment is
what makes the paired per-flow impossible-mass CIs valid), runs `explain_chilli`
per requested model, writes ONLY `{MODEL}_CHILLI_attributions.npy`, and
APPENDS/MERGES its timing into timing.json (never overwrites — repo rule).

CHILLI is schema-blind: it receives training data only, NO protocol schema.

Run:  CUDA_VISIBLE_DEVICES="" uv run --no-sync python experiments/1/gen_chilli.py \
          --dataset nsl-kdd --models dnn
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import load_config                                  # noqa: E402
from data_loader import load_dataset                            # noqa: E402
from explainers import explain_chilli                           # noqa: E402
from models import (                                            # noqa: E402
    CNNGRUWrapper,
    CNNLSTMWrapper,
    DNNWrapper,
    RFWrapper,
    XGBWrapper,
    load_cnn_models,
    load_models,
)

# model key -> (result model_name used in the *_attributions.npy filename)
MODEL_NAMES = {
    "dnn": "DNN",
    "rf": "RF",
    "xgb": "XGB",
    "cnn-lstm": "CNN-LSTM",
    "cnn-gru": "CNN-GRU",
}


def _build_wrappers(models, config, dataset, device):
    """Return {model_key: (predict_fn, result_model_name)} for requested models."""
    out = {}
    tree_nn = [m for m in models if m in ("dnn", "rf", "xgb")]
    if tree_nn:
        dnn_model, rf_model, xgb_model, xgb_label_map = load_models(
            config.models_dir, dataset.dataset_name,
            dataset.X_train.shape[1], dataset.num_classes,
            config.dnn, device, models=tree_nn,
        )
        if "dnn" in tree_nn and dnn_model is not None:
            out["dnn"] = (DNNWrapper(dnn_model, device).predict_proba, "DNN")
        if "rf" in tree_nn and rf_model is not None:
            out["rf"] = (
                RFWrapper(rf_model, num_classes=dataset.num_classes).predict_proba, "RF",
            )
        if "xgb" in tree_nn and xgb_model is not None:
            out["xgb"] = (
                XGBWrapper(
                    xgb_model, num_classes=dataset.num_classes, label_map=xgb_label_map,
                ).predict_proba, "XGB",
            )

    if any(m in models for m in ("cnn-lstm", "cnn-gru")):
        cnn_lstm_raw, cnn_lstm_cfg, cnn_gru_raw, cnn_gru_cfg = load_cnn_models(
            config.models_dir, dataset.dataset_name, dataset.num_classes, device,
        )
        if "cnn-lstm" in models and cnn_lstm_raw is not None:
            gs = cnn_lstm_cfg.grid_size
            out["cnn-lstm"] = (
                CNNLSTMWrapper(cnn_lstm_raw, device, gs).predict_proba, "CNN-LSTM",
            )
        if "cnn-gru" in models and cnn_gru_raw is not None:
            gs = cnn_gru_cfg.input_spatial_size
            out["cnn-gru"] = (
                CNNGRUWrapper(cnn_gru_raw, device, gs).predict_proba, "CNN-GRU",
            )
    return out


def _merge_timing(timing_path: Path, entries: dict) -> None:
    """Merge CHILLI timing entries into timing.json (never wipe existing keys)."""
    existing: dict = {}
    if timing_path.exists():
        try:
            existing = json.loads(timing_path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"[gen_chilli] could not read {timing_path} ({e}); starting fresh")
    existing.update(entries)
    timing_path.write_text(json.dumps(existing, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", nargs="+", default=["dnn", "rf", "xgb"],
                    choices=list(MODEL_NAMES.keys()))
    ap.add_argument("--limit", type=int, default=None,
                    help="Explain only the first N aligned indices (smoke runs).")
    args = ap.parse_args()

    device = torch.device("cpu")  # CUDA_VISIBLE_DEVICES="" also enforces this
    config = load_config()

    print(f"[gen_chilli] loading dataset {args.dataset} ...", flush=True)
    dataset = load_dataset(args.dataset, config.data)

    explain_dir = Path("experiments/1/results/normal") / args.dataset / "explanations"
    idx_path = explain_dir / "explain_indices.npy"
    if not idx_path.exists():
        raise FileNotFoundError(
            f"{idx_path} missing — run the normal-mode explain phase first so CHILLI "
            f"rows align to the existing LIME/SHAP rows."
        )
    idx = np.load(idx_path)
    if args.limit is not None:
        idx = idx[:args.limit]
    X_explain = dataset.X_test[idx]
    print(f"[gen_chilli] X_explain shape {X_explain.shape} (n={len(idx)})", flush=True)

    print(f"[gen_chilli] loading models {args.models} (CPU) ...", flush=True)
    wrappers = _build_wrappers(args.models, config, dataset, device)

    explain_dir.mkdir(parents=True, exist_ok=True)
    timing_entries = {}
    for key in args.models:
        if key not in wrappers:
            print(f"[gen_chilli] model {key} not available on disk -> skip", flush=True)
            continue
        predict_fn, model_name = wrappers[key]
        print(f"[gen_chilli] CHILLI for {model_name} ...", flush=True)
        t0 = time.time()
        r = explain_chilli(
            predict_fn, X_explain, dataset.X_train,
            dataset.feature_names, dataset.num_classes, model_name, config.explainer,
        )
        attrs = np.asarray(r.attributions)
        expected = (len(idx), dataset.X_train.shape[1])
        if attrs.shape != expected:
            raise ValueError(
                f"Unexpected CHILLI attribution shape {attrs.shape}; expected {expected}"
            )
        if not np.isfinite(attrs).all():
            raise ValueError(f"CHILLI attributions for {model_name} contain non-finite values")
        out = explain_dir / f"{model_name}_CHILLI_attributions.npy"
        np.save(out, attrs)
        print(f"[gen_chilli] wrote {out} shape={attrs.shape} "
              f"({time.time() - t0:.1f}s)", flush=True)
        timing_entries[f"{model_name}_CHILLI"] = {
            "time_per_sample_ms": r.time_per_sample_ms,
            "total_time_s": r.total_time_s,
            "summary_plot_time_s": r.summary_plot_time_s,
        }

    if timing_entries:
        _merge_timing(explain_dir / "timing.json", timing_entries)
        print(f"[gen_chilli] merged timing keys {list(timing_entries)} into timing.json",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
