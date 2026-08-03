"""CHILLI neighborhood validity (EPV), mirroring exp_lime_default_epv.py.

CHILLI (arXiv:2407.07521) interpolates between the anchor and proximity-sampled
REAL training flows, so its neighborhoods should sit substantially closer to the
data manifold than LIME's quantile-bin sampler — but strictly below 100% (PA is
100% by construction): convex combinations break equality/conditional constraints
and interpolating between a UDP anchor and a TCP endpoint yields fractional
protocol/flag values that rounding does not always repair. We measure EPV
(feature-tier validity) of the neighborhoods `generate_neighborhood` actually
produces and write results/chilli_epv.json — directly comparable to
lime_default_epv.json.

CHILLI is schema-blind: `generate_neighborhood` takes training data only. The
schema is used HERE for SCORING the produced rows, never inside CHILLI.

Run:  uv run --no-sync python experiments/1/exp_chilli_epv.py --sigma 0.5
"""
import argparse
import json
import sys
from pathlib import Path
from _results_root import results_root

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import load_config                         # noqa: E402
from data_loader import load_dataset                   # noqa: E402
from pa_xai import get_schema                          # noqa: E402
from pa_xai.core.alignment import align_schema         # noqa: E402
from pa_xai.core.validity import validity_report       # noqa: E402
from pa_xai.lime.chilli import CHILLIExplainer         # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP           # noqa: E402

RESULTS = results_root()
DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15", "nsl-kdd", "cic-iiot-2025"]
NUM_SAMPLES = 2000
N_ANCHORS = 50
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--sigma", type=float, default=None,
                    help="Locality sigma (default: config.chilli_sigma). Use the "
                         "sigma the main run selected per (dataset, model).")
    args = ap.parse_args()

    cfg = load_config()
    sigma = args.sigma if args.sigma is not None else cfg.explainer.chilli_sigma
    out = {}
    for ds in args.datasets:
        b = load_dataset(ds, cfg.data)
        schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
        enc = schema.protocol_encoding
        # CHILLI operates in the model's (scaled) space; validate its neighborhoods
        # (the rows the model would see) in RAW units.
        explainer = CHILLIExplainer(b.X_train, sigma=sigma, seed=SEED)
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(b.X_test), min(N_ANCHORS, len(b.X_test)), replace=False)
        valids, t1s = [], []
        for i in idx:
            Z, _ = explainer.generate_neighborhood(b.X_test[i], NUM_SAMPLES)
            raw = b.scaler.inverse_transform(Z)
            rep = validity_report(raw, schema, protocol_encoding=enc)
            valids.append(rep.valid_rate)
            t1s.append(rep.tier1_rate)
        out[ds] = {"chilli_epv_mean": float(np.mean(valids)),
                   "chilli_epv_tier1": float(np.mean(t1s)),
                   "sigma": float(sigma),
                   "n_anchors": int(len(idx))}
        print(f"[{ds}] CHILLI EPV full={np.mean(valids)*100:.3f}%  "
              f"tier1={np.mean(t1s)*100:.3f}%  (sigma={sigma})", flush=True)
    (RESULTS / "chilli_epv.json").write_text(json.dumps(out, indent=2))
    print("CHILLI_EPV_DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
