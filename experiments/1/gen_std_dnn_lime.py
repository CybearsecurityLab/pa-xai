"""Targeted generation of STANDARD DNN-LIME attributions for CIC-IDS-2017.

The full `--xai-mode n` DNN explain re-computes SHAP/IG/DeepLIFT/GradInput/
Occlusion (SHAP DeepExplainer on CPU is brutally slow) before it reaches the
one array the SOC study S7 exhibit needs.  Standard DNN-LIME also OOM'd under
B3 because its per-CPU-worker forward passes each opened a CUDA context.

This script reuses the pipeline's OWN components — `load_dataset`, `load_models`,
`DNNWrapper`, `explain_lime` — with the model pinned to CPU, and writes ONLY
`DNN_LIME_attributions.npy`, leaving B3's GPU-computed SHAP/IG/etc untouched.
X_explain is taken from the existing `explain_indices.npy` so the LIME rows align
exactly with the already-saved DNN_SHAP rows.

Run:  CUDA_VISIBLE_DEVICES="" uv run --no-sync python experiments/1/gen_std_dnn_lime.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load_config          # noqa: E402
from data_loader import load_dataset     # noqa: E402
from models import load_models, DNNWrapper  # noqa: E402
from explainers import explain_lime      # noqa: E402

DATASET = "cic-ids-2017"
EXPLAIN_DIR = Path("experiments/1/results/normal") / DATASET / "explanations"
OUT = EXPLAIN_DIR / "DNN_LIME_attributions.npy"


def main() -> int:
    device = torch.device("cpu")  # CUDA_VISIBLE_DEVICES="" also enforces this
    config = load_config()

    print(f"[gen_std_dnn_lime] loading dataset {DATASET} ...", flush=True)
    dataset = load_dataset(DATASET, config.data)

    print("[gen_std_dnn_lime] loading DNN model (CPU) ...", flush=True)
    dnn_model, _rf, _xgb, _map = load_models(
        config.models_dir, dataset.dataset_name,
        dataset.X_train.shape[1], dataset.num_classes,
        config.dnn, device, models=["dnn"],
    )
    wrapper = DNNWrapper(dnn_model, device)

    idx = np.load(EXPLAIN_DIR / "explain_indices.npy")
    X_explain = dataset.X_test[idx]
    print(f"[gen_std_dnn_lime] X_explain shape {X_explain.shape} "
          f"(indices n={len(idx)}, max={idx.max()}, X_test rows={len(dataset.X_test)})",
          flush=True)

    r = explain_lime(
        wrapper.predict_proba, X_explain, dataset.X_train,
        dataset.feature_names, dataset.num_classes, "DNN", config.explainer,
    )
    attrs = np.asarray(r.attributions)
    print(f"[gen_std_dnn_lime] LIME attributions shape {attrs.shape} "
          f"finite={np.isfinite(attrs).all()}", flush=True)

    if attrs.shape != (len(idx), dataset.X_train.shape[1]):
        raise ValueError(
            f"Unexpected attribution shape {attrs.shape}; "
            f"expected {(len(idx), dataset.X_train.shape[1])}"
        )

    np.save(OUT, attrs)
    print(f"[gen_std_dnn_lime] wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
