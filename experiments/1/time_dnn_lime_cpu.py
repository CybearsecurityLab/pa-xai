"""Targeted DNN-LIME latency timing on CPU for the clean re-time.

WHY: DNN-LIME OOMs on the P100 even in an exclusive run — LIME's 32 parallel
workers each open a ~486 MB CUDA context on the GPU-resident DNN model
(32 x 486 MB > 16 GB). The main.py explain pass catches that and skips the
DNN_LIME cell, so both scratch timing.json files come out missing exactly the
one number we most need to correct (the contaminated 2760 ms).

FIX: LIME is CPU-bound; the per-worker GPU context was pathological overhead,
not compute. Run the DNN model on CPU (CUDA_VISIBLE_DEVICES="") so the workers
carry no CUDA context. This times DNN-LIME faithfully for BOTH modes:
  - Std : explainers.explain_lime          (same call as main.py L580)
  - PA  : pa_explainers.pa_explain_lime     (same call as pa_explainers L692)
and MERGES only the DNN_LIME key into each scratch timing.json (main.py itself
merges by key, so the GPU-timed cells for every other method are preserved).

Run:  CUDA_VISIBLE_DEVICES="" uv run --no-sync python experiments/1/time_dnn_lime_cpu.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load_config              # noqa: E402
from data_loader import load_dataset         # noqa: E402
from models import load_models, DNNWrapper   # noqa: E402
from explainers import explain_lime          # noqa: E402
from pa_explainers import pa_explain_lime     # noqa: E402

DATASET = "cic-ids-2017"
SCRATCH = Path("experiments/1/results/latency_retime")
N_SAMPLES = 5000


def _merge_dnn_lime(mode_dir: str, result) -> None:
    """Merge ONLY the DNN_LIME cell into the scratch timing.json for a mode."""
    explain_dir = SCRATCH / mode_dir / DATASET / "explanations"
    explain_dir.mkdir(parents=True, exist_ok=True)
    timing_path = explain_dir / "timing.json"
    timing: dict = {}
    if timing_path.exists():
        with open(timing_path) as f:
            timing = json.load(f)
    timing["DNN_LIME"] = {
        "time_per_sample_ms": result.time_per_sample_ms,
        "total_time_s": result.total_time_s,
        "summary_plot_time_s": 0.0,
        "_note": "CPU-timed (model on CPU) to avoid per-worker CUDA-context OOM; "
                 "uncontended exclusive gpu001 (Intel Xeon E5-2695 v4 Broadwell).",
    }
    with open(timing_path, "w") as f:
        json.dump(timing, f, indent=2)
    print(f"[time_dnn_lime_cpu] merged DNN_LIME into {timing_path}: "
          f"{result.time_per_sample_ms:.3f} ms/sample "
          f"(total {result.total_time_s:.1f}s)", flush=True)


def main() -> int:
    if torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is visible; run with CUDA_VISIBLE_DEVICES=\"\" so LIME workers "
            "carry no GPU context (that is the whole point of this script)."
        )
    device = torch.device("cpu")
    config = load_config()

    print(f"[time_dnn_lime_cpu] loading dataset {DATASET} ...", flush=True)
    dataset = load_dataset(DATASET, config.data)

    print("[time_dnn_lime_cpu] loading DNN model (CPU) ...", flush=True)
    dnn_model, _rf, _xgb, _map = load_models(
        config.models_dir, dataset.dataset_name,
        dataset.X_train.shape[1], dataset.num_classes,
        config.dnn, device, models=["dnn"],
    )
    wrapper = DNNWrapper(dnn_model, device)

    # Reuse the scratch run's own indices when present (keeps DNN_LIME aligned
    # with the GPU-timed rows); otherwise take a deterministic first-N slice.
    idx = None
    for mode_dir in ("normal", "protocol-aware"):
        p = SCRATCH / mode_dir / DATASET / "explanations" / "explain_indices.npy"
        if p.exists():
            idx = np.load(p)
            print(f"[time_dnn_lime_cpu] using indices from {p} (n={len(idx)})", flush=True)
            break
    if idx is None:
        idx = np.arange(min(N_SAMPLES, len(dataset.X_test)))
        print(f"[time_dnn_lime_cpu] no scratch indices found; using first {len(idx)} rows", flush=True)
    X_explain = dataset.X_test[idx]

    # ---- Std DNN-LIME (mirrors main.py L580) ----
    print("[time_dnn_lime_cpu] === Std DNN-LIME (CPU) ===", flush=True)
    r_std = explain_lime(
        wrapper.predict_proba, X_explain, dataset.X_train,
        dataset.feature_names, dataset.num_classes, "DNN", config.explainer,
    )
    _merge_dnn_lime("normal", r_std)

    # ---- PA DNN-LIME (mirrors pa_explainers.py L692) ----
    print("[time_dnn_lime_cpu] === PA DNN-LIME (CPU) ===", flush=True)
    ckpt = SCRATCH / "protocol-aware" / DATASET / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    r_pa = pa_explain_lime(
        wrapper.predict_proba, X_explain, dataset.X_train,
        dataset.dataset_name, "DNN", config.explainer,
        ckpt, None,
        feature_names=dataset.feature_names, scaler=dataset.scaler,
    )
    _merge_dnn_lime("protocol-aware", r_pa)

    print(f"[time_dnn_lime_cpu] DONE. Std DNN-LIME={r_std.time_per_sample_ms:.3f} ms/sample; "
          f"PA DNN-LIME={r_pa.time_per_sample_ms:.3f} ms/sample "
          f"(vs contaminated committed 2760 ms).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
