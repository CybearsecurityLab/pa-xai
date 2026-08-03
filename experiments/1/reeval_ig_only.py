"""IG-only re-evaluation wrapper (Tables I/II IG rows) after the ig_n_steps=200
regen. Loads saved explanations, filters to IG for the requested models, and
calls phase_evaluate with merge-by-key persistence so every non-IG row (and any
model not requested) is preserved byte-for-row in evaluation_metrics.json and
summary.csv.

Default models = DNN only: the ig_n_steps 50->200 regen changed ONLY the DNN IG
arrays (CNN-LSTM/CNN-GRU IG arrays were held back pending the RNN-IG code-drift
decision -- see scratchpad/ig200/CNN_IG_ESCALATION.md). Re-evaluating unchanged
CNN IG arrays would reproduce identical rows, so restricting to DNN is both
correct and cheaper.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import load_config                       # noqa: E402
from data_loader import load_dataset                 # noqa: E402
from main import _load_explanations, phase_evaluate  # noqa: E402

ALL_DATASETS = ["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018", "cic-iiot-2025"]
MODE_DIR = {"n": "normal", "p": "protocol-aware"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--modes", nargs="+", default=["n", "p"], choices=["n", "p"])
    ap.add_argument("--models", nargs="+", default=["dnn"])
    args = ap.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"IG-only reeval: models={args.models} datasets={args.datasets} "
          f"modes={args.modes} ig_n_steps={cfg.explainer.ig_n_steps}", flush=True)

    for ds in args.datasets:
        bundle = load_dataset(ds, cfg.data)
        for mode in args.modes:
            cfg.xai_mode = mode
            cfg.output_dir = Path("experiments/1/results") / MODE_DIR[mode]
            explain_dir = cfg.output_dir / ds / "explanations"
            if not explain_dir.is_dir():
                print(f"  [{MODE_DIR[mode]}/{ds}] no explanations dir — skip", flush=True)
                continue
            idx = np.load(explain_dir / "explain_indices.npy")
            all_expl = _load_explanations(explain_dir, bundle, cfg)
            ig_only = [
                r for r in all_expl
                if r.method_name == "IG"
                and r.model_name.lower().replace("_", "-") in args.models
            ]
            if not ig_only:
                print(f"  [{MODE_DIR[mode]}/{ds}] no IG rows for {args.models} — skip", flush=True)
                continue
            print(f"  [{MODE_DIR[mode]}/{ds}] re-evaluating IG for "
                  f"{[r.model_name for r in ig_only]}", flush=True)
            phase_evaluate(
                bundle, cfg, device,
                explanation_results=ig_only,
                explain_indices=idx,
                selected_models=list(args.models),
            )
            print(f"  IG_REEVAL_DONE {MODE_DIR[mode]}/{ds}", flush=True)
        del bundle
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("IG_REEVAL_ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
