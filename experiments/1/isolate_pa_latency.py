"""Isolate-time the remaining PA cells to separate REAL enforcement cost from
concurrency inflation in pa_generate_all_explanations.

BACKGROUND: the clean isolated PA re-run reproduced the committed ~2700 ms
cluster for PA-Occlusion/PA-SHAP, but PA-DNN-LIME timed ALONE was 18 ms while
PA-RF-LIME timed inside the concurrent pool was 2741 ms (same algorithm). That
gap can only be concurrency: pa_generate_all_explanations runs every explainer
in one ThreadPoolExecutor, and the genuinely-slow PA-Occlusion/PA-SHAP jobs
starve the concurrent PA-LIME jobs of cores.

This script runs each remaining PA method ALONE (sequentially, full cores) so
each recorded wall-clock is its TRUE isolated per-sample latency. Model on CPU
(CUDA_VISIBLE_DEVICES="") for consistency with the DNN-LIME measurement.

Writes results to results/latency_retime/isolated_pa_latency.json (no clobber
of the main timing.json files).

Run: CUDA_VISIBLE_DEVICES="" uv run --no-sync python experiments/1/isolate_pa_latency.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load_config                          # noqa: E402
from data_loader import load_dataset                     # noqa: E402
from models import load_models, DNNWrapper, RFWrapper  # noqa: E402
from pa_explainers import pa_explain_lime, pa_explain_occlusion    # noqa: E402

DATASET = "cic-ids-2017"
SCRATCH = Path("experiments/1/results/latency_retime")
OUT = SCRATCH / "isolated_pa_latency.json"
N_SAMPLES = 5000


def main() -> int:
    if torch.cuda.is_available():
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=\"\" (model must be on CPU).")
    device = torch.device("cpu")
    config = load_config()

    print(f"[isolate] loading dataset {DATASET} ...", flush=True)
    dataset = load_dataset(DATASET, config.data)
    # XGB dropped: its saved booster carries a CUDA device and fails to
    # deserialize under CUDA_VISIBLE_DEVICES="". RF is the tree corroborator;
    # XGB-LIME/XGB-Occlusion would only mirror it for the concurrency question.
    dnn_model, rf_model, _xgb, _map = load_models(
        config.models_dir, dataset.dataset_name,
        dataset.X_train.shape[1], dataset.num_classes,
        config.dnn, device, models=["dnn", "rf"],
    )
    dnn_w = DNNWrapper(dnn_model, device)
    rf_w = RFWrapper(rf_model, num_classes=dataset.num_classes)

    # Same indices the GPU pass used, for row-alignment with the other cells.
    idx = None
    for m in ("normal", "protocol-aware"):
        p = SCRATCH / m / DATASET / "explanations" / "explain_indices.npy"
        if p.exists():
            idx = np.load(p); break
    if idx is None:
        idx = np.arange(min(N_SAMPLES, len(dataset.X_test)))
    X_explain = dataset.X_test[idx]
    ds = dataset.dataset_name
    fn, sc = dataset.feature_names, dataset.scaler
    print(f"[isolate] X_explain={X_explain.shape}", flush=True)

    results: dict[str, dict] = {}

    def record(key: str, r) -> None:
        results[key] = {"time_per_sample_ms": r.time_per_sample_ms,
                        "total_time_s": r.total_time_s}
        print(f"[isolate] {key}: {r.time_per_sample_ms:.3f} ms/sample "
              f"(total {r.total_time_s:.1f}s)", flush=True)

    # --- PA-LIME (RF) run ALONE ---
    record("RF_LIME", pa_explain_lime(
        rf_w.predict_proba, X_explain, dataset.X_train, ds, "RF", config.explainer,
        None, None, feature_names=fn, scaler=sc))

    # --- PA-Occlusion (DNN, RF) run ALONE ---
    record("DNN_Occlusion", pa_explain_occlusion(
        dnn_w.predict_proba, X_explain, ds, "DNN", config.explainer,
        feature_names=fn, scaler=sc))
    record("RF_Occlusion", pa_explain_occlusion(
        rf_w.predict_proba, X_explain, ds, "RF", config.explainer,
        feature_names=fn, scaler=sc))

    OUT.write_text(json.dumps(results, indent=2))
    print(f"[isolate] wrote {OUT}", flush=True)
    print("[isolate] ISOLATE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
