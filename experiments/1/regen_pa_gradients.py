"""Regenerate PA gradient attributions (IG, DeepLIFT, GradInput) with the
protocol-matched decision-boundary baseline fix. Overwrites only those .npy
in results/protocol-aware/<ds>/explanations/ for datasets with a protocol
column (cic/cse/unsw); nsl/iiot have no single protocol column so the fix is a
no-op there. DNN only (gradient methods apply to the neural model).
"""
import argparse
import sys
from pathlib import Path
from _results_root import results_root

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import load_config                       # noqa: E402
from data_loader import load_dataset                 # noqa: E402
from models import load_models                       # noqa: E402
from pa_explainers import pa_explain_ig, pa_explain_deeplift, pa_explain_gradient_input  # noqa: E402

RESULTS = results_root()
METHODS = [("IG", pa_explain_ig), ("DeepLIFT", pa_explain_deeplift), ("GradInput", pa_explain_gradient_input)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"])
    args = ap.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for ds in args.datasets:
        bundle = load_dataset(ds, cfg.data)
        dnn, _, _, _ = load_models(cfg.models_dir, bundle.dataset_name, bundle.X_train.shape[1],
                                   bundle.num_classes, cfg.dnn, device, models=["dnn"], expected_split_mode=bundle.split_info.get("split_mode"))
        expl = RESULTS / "protocol-aware" / ds / "explanations"
        idx = np.load(expl / "explain_indices.npy")
        X = bundle.X_test[idx]
        for name, fn in METHODS:
            if name == "GradInput":  # no y_train in its signature
                r = fn(dnn, X, bundle.X_train, ds, device, cfg.explainer, "DNN")
            else:
                r = fn(dnn, X, bundle.X_train, bundle.y_train, ds, device, cfg.explainer, "DNN")
            attrs = np.asarray(r.attributions)
            out = expl / f"DNN_{name}_attributions.npy"
            np.save(out, attrs)
            print(f"[{ds}] DNN/{name}: wrote {out.name} shape {attrs.shape}", flush=True)
    print("PA_GRADIENT_REGEN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
