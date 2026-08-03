"""Reviewer #8 Major: the cross-regime LIME top-10 overlap (standard vs PA) must
be compared against LIME's OWN run-to-run overlap (a within-regime noise floor),
or it conflates the regime change with LIME's intrinsic sampling variance.

For each anchor we fit the LIME weighted-ridge surrogate (same kernel/width as the
downstream-consequence experiment) on TWO independent standard Gaussian
neighborhoods (seeds A, B) and on a PA neighborhood, then report:
  within-std : top-10 overlap between the two standard runs (the noise floor)
  cross      : top-10 overlap between standard-run-A and PA
If cross < within-std, the regime change exceeds LIME's sampling noise.
"""
import json, sys
from pathlib import Path
from _results_root import results_root
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import load_config
from data_loader import load_dataset
from models import load_models, DNNWrapper
from pa_xai import get_schema
from pa_xai.core.constraints import ConstraintEnforcer
from pa_xai.core.alignment import align_schema
from pa_xai.lime.fuzzer import DomainConstraintFuzzer
from pa_explainers import DATASET_SCHEMA_MAP
from sklearn.linear_model import Ridge

RESULTS = results_root()
SIGMA = 0.1
NUM_SAMPLES = 2000


def std_neighborhood(x_raw, n, sigma_vec, rng):
    d = x_raw.shape[0]
    nb = np.tile(x_raw, (n, 1)).astype(np.float64)
    nb[1:] += rng.normal(0.0, 1.0, size=(n, d))[1:] * sigma_vec
    nb[0] = x_raw
    return nb


def lime_surrogate(nb_scaled, probs_cls, anchor_scaled):
    d = nb_scaled.shape[1]; width = 0.75 * np.sqrt(d)
    D = np.sqrt(((nb_scaled - anchor_scaled[None, :]) ** 2).sum(axis=1))
    w = np.exp(-(D ** 2) / (width ** 2))
    m = Ridge(alpha=1.0, fit_intercept=True); m.fit(nb_scaled, probs_cls, sample_weight=w)
    return m.coef_.astype(np.float64)


def top10(a, b):
    return len(set(np.argsort(-np.abs(a))[:10]) & set(np.argsort(-np.abs(b))[:10])) / 10.0


def boot_ci(v, n_boot=2000, seed=0):
    a = np.asarray(v); rs = np.random.RandomState(seed)
    m = [a[rs.randint(0, len(a), len(a))].mean() for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    import argparse, torch
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", nargs="+",
        default=["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"]); ap.add_argument("--n-anchors", type=int, default=200)
    args = ap.parse_args()
    cfg = load_config(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for ds in args.datasets:
        b = load_dataset(ds, cfg.data)
        schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
        scaler = b.scaler; Xtr_raw = scaler.inverse_transform(b.X_train)
        sigma_vec = SIGMA * (Xtr_raw.max(0) - Xtr_raw.min(0)); d = b.X_train.shape[1]
        dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes, cfg.dnn, dev, models=["dnn"], expected_split_mode=b.split_info.get("split_mode"))
        pf = DNNWrapper(dnn, dev).predict_proba
        fuzzer = DomainConstraintFuzzer(schema, X_train=Xtr_raw)
        idx = np.load(RESULTS / "normal" / ds / "explanations" / "explain_indices.npy")[:args.n_anchors]
        within, cross = [], []
        for i in idx:
            x_raw = scaler.inverse_transform(b.X_test[i:i+1])[0]; anc = b.X_test[i]
            cls = int(np.argmax(pf(anc[None, :])[0]))
            rngA = np.random.default_rng(1000 + int(i)); rngB = np.random.default_rng(9000 + int(i))
            nbA = std_neighborhood(x_raw, NUM_SAMPLES, sigma_vec, rngA)
            nbB = std_neighborhood(x_raw, NUM_SAMPLES, sigma_vec, rngB)
            pa = fuzzer.generate(x_raw.astype(np.float64), NUM_SAMPLES, sigma_vec)
            def surro(nb):
                s = scaler.transform(nb).astype(np.float32); return lime_surrogate(s, pf(s)[:, cls], anc)
            cA, cB, cPA = surro(nbA), surro(nbB), surro(pa)
            within.append(top10(cA, cB)); cross.append(top10(cA, cPA))
        r = {"within_std_overlap": float(np.mean(within)), "within_std_ci": boot_ci(within),
             "cross_std_pa_overlap": float(np.mean(cross)), "cross_std_pa_ci": boot_ci(cross),
             "n_anchors": int(len(idx))}
        out[ds] = r
        print(f"[{ds}] within-std run-to-run overlap={r['within_std_overlap']:.3f} {r['within_std_ci']} | "
              f"cross std-vs-PA={r['cross_std_pa_overlap']:.3f} {r['cross_std_pa_ci']} "
              f"(cross < floor: {r['cross_std_pa_overlap'] < r['within_std_overlap']})", flush=True)
    (RESULTS / "lime_noisefloor.json").write_text(json.dumps(out, indent=2))
    print("LIME_NOISEFLOOR_DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
