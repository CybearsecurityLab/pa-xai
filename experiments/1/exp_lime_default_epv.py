"""Reviewer #7: does the validity gap hold for LIME's DEFAULT sampler, not just
raw Gaussian? LimeTabularExplainer(discretize_continuous=True) (the library
default, and the sampler this paper actually deploys) samples each continuous
feature from quantile bins using training-derived representative values, which is
closer to real marginals than raw Gaussian. We measure EPV (feature-tier validity)
of the neighborhoods the DEFAULT explainer actually generates, and compare to the
raw-Gaussian arm, on the per-flow protocol datasets.
"""
import json, sys
from pathlib import Path
from _results_root import results_root
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import load_config
from data_loader import load_dataset
from pa_xai import get_schema
from pa_xai.core.alignment import align_schema
from pa_xai.core.validity import validity_report
from pa_explainers import DATASET_SCHEMA_MAP

RESULTS = results_root()
DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15", "nsl-kdd", "cic-iiot-2025"]
NUM_SAMPLES = 2000
N_ANCHORS = 50
SEED = 42


def main():
    from lime.lime_tabular import LimeTabularExplainer
    cfg = load_config(); out = {}
    for ds in DATASETS:
        b = load_dataset(ds, cfg.data)
        schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
        enc = schema.protocol_encoding
        # LIME operates in the model's (scaled) space; its neighborhoods are the
        # `inverse` rows it feeds the model. We validate those in RAW units.
        expl = LimeTabularExplainer(
            training_data=b.X_train, feature_names=list(b.feature_names),
            class_names=[str(c) for c in range(b.num_classes)],
            mode="classification", discretize_continuous=True, random_state=SEED)
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(b.X_test), min(N_ANCHORS, len(b.X_test)), replace=False)
        valids, t1s = [], []
        for i in idx:
            # LimeTabularExplainer.__data_inverse returns (binary data, inverse);
            # `inverse` holds the actual feature vectors evaluated by the model.
            data, inverse = expl._LimeTabularExplainer__data_inverse(b.X_test[i], NUM_SAMPLES)
            raw = b.scaler.inverse_transform(inverse)
            rep = validity_report(raw, schema, protocol_encoding=enc)
            valids.append(rep.valid_rate); t1s.append(rep.tier1_rate)
        out[ds] = {"lime_default_epv_mean": float(np.mean(valids)),
                   "lime_default_epv_tier1": float(np.mean(t1s)),
                   "n_anchors": int(len(idx))}
        print(f"[{ds}] LIME-default EPV full={np.mean(valids)*100:.3f}%  tier1={np.mean(t1s)*100:.3f}%", flush=True)
    (RESULTS / "lime_default_epv.json").write_text(json.dumps(out, indent=2))
    print("LIME_DEFAULT_EPV_DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
