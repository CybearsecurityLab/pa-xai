"""Bootstrap CIs for the gradient-method std-vs-PA top-10 overlap on UDP flows
(reviewer #5 minor: match the rigor of the LIME overlap CIs). Reuses the saved
exp1 attributions; only needs each dataset's protocol split."""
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
from pa_xai.core.schemas import _is_tcp
from pa_explainers import DATASET_SCHEMA_MAP

RESULTS = results_root()
DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"]


def boot_ci(vals, n_boot=2000, seed=0):
    a = np.asarray(vals); rs = np.random.RandomState(seed)
    m = [a[rs.randint(0, len(a), len(a))].mean() for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def per_flow_overlap(s, p):
    out = []
    for a, c in zip(s, p):
        if np.abs(a).sum() > 0 and np.abs(c).sum() > 0:
            ia = set(np.argsort(-np.abs(a))[:10]); ic = set(np.argsort(-np.abs(c))[:10])
            out.append(len(ia & ic) / 10.0)
    return np.array(out)


def main():
    cfg = load_config(); out = {}
    for ds in DATASETS:
        b = load_dataset(ds, cfg.data)
        sch = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
        enc = sch.protocol_encoding; pidx = sch.protocol_index
        idx = np.load(RESULTS / "normal" / ds / "explanations" / "explain_indices.npy")
        raw = b.scaler.inverse_transform(b.X_test[idx])[:, pidx]
        udp = ~np.array([_is_tcp(float(p), enc) for p in raw])
        out[ds] = {"n_udp": int(udp.sum())}
        for m in ["IG", "DeepLIFT"]:
            s = np.load(RESULTS / "normal" / ds / "explanations" / f"DNN_{m}_attributions.npy")[udp]
            p = np.load(RESULTS / "protocol-aware" / ds / "explanations" / f"DNN_{m}_attributions.npy")[udp]
            pf = per_flow_overlap(s, p)
            out[ds][m] = {"overlap_mean": float(pf.mean()), "overlap_ci": boot_ci(pf)}
            print(f"[{ds}/{m}] top10-overlap={pf.mean():.3f} CI={[round(x,3) for x in boot_ci(pf)]} (n={len(pf)})", flush=True)
    (RESULTS / "grad_overlap_ci.json").write_text(json.dumps(out, indent=2))
    print("GRAD_OVERLAP_CI_DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
