"""Isolate-time the PA-SHAP cells (DNN/RF/XGB) to close the corrected PA table.

The concurrent generation pool inflated PA-SHAP-DNN to 2868 ms and PA-SHAP-XGB
to 2471 ms in the same way it inflated LIME/Occlusion. This runs each PA-SHAP
ALONE. GPU is left VISIBLE (device cuda:0): XGB's saved booster needs a CUDA
device to deserialize, DNN DeepExplainer is fast on GPU, and there are NO LIME
workers here so the per-worker-CUDA-context OOM cannot occur.

Writes results/latency_retime/isolated_pa_shap.json.

Run: uv run --no-sync python experiments/1/isolate_pa_shap.py   (GPU visible)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load_config                                    # noqa: E402
from data_loader import load_dataset                               # noqa: E402
from models import load_models                                     # noqa: E402
from pa_explainers import pa_explain_shap_dnn, pa_explain_shap_tree  # noqa: E402

DATASET = "cic-ids-2017"
SCRATCH = Path("experiments/1/results/latency_retime")
OUT = SCRATCH / "isolated_pa_shap.json"


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = load_config()
    dataset = load_dataset(DATASET, config.data)
    dnn_model, rf_model, xgb_model, _map = load_models(
        config.models_dir, dataset.dataset_name,
        dataset.X_train.shape[1], dataset.num_classes,
        config.dnn, device, models=["dnn", "rf", "xgb"],
    )

    idx = None
    for m in ("normal", "protocol-aware"):
        p = SCRATCH / m / DATASET / "explanations" / "explain_indices.npy"
        if p.exists():
            idx = np.load(p); break
    if idx is None:
        idx = np.arange(min(5000, len(dataset.X_test)))
    X_explain = dataset.X_test[idx]
    ds = dataset.dataset_name
    results: dict[str, dict] = {}

    def record(key, r):
        results[key] = {"time_per_sample_ms": r.time_per_sample_ms,
                        "total_time_s": r.total_time_s}
        print(f"[isolate-shap] {key}: {r.time_per_sample_ms:.3f} ms/sample "
              f"(total {r.total_time_s:.1f}s)", flush=True)

    cfg = config.explainer  # PA-SHAP reads shap_background_samples off the explainer config
    record("DNN_SHAP", pa_explain_shap_dnn(
        dnn_model, X_explain, dataset.X_train, dataset.y_train, ds, device, cfg))
    record("RF_SHAP", pa_explain_shap_tree(
        rf_model, X_explain, dataset.X_train, dataset.y_train, ds, cfg, "RF"))
    record("XGB_SHAP", pa_explain_shap_tree(
        xgb_model, X_explain, dataset.X_train, dataset.y_train, ds, cfg, "XGB"))

    OUT.write_text(json.dumps(results, indent=2))
    print(f"[isolate-shap] wrote {OUT}", flush=True)
    print("[isolate-shap] ISOLATE_SHAP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
