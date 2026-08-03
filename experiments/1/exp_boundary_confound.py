"""Reviewer #6 Major 3: disentangle validity correction from decision-boundary
anchoring in the gradient downstream-consequence result.

The std-vs-PA gradient top-10 overlap (0.22 to 0.48 on UDP flows) could reflect
either (a) making the reference/path realizable, or (b) changing the contrastive
question via decision-boundary anchoring. We add a realizable NON-boundary
reference (a single real benign flow, straight-line captum IG) and report top-10
overlap on UDP flows for:
  std  vs vbase : effect of a realizable (non-boundary) reference alone
  std  vs pa    : the full PA change (already reported)
  vbase vs pa   : the additional change from boundary anchoring + discrete path
If std-vs-vbase is already low, realizability alone moves the explanation; if it
is high and vbase-vs-pa is low, boundary anchoring dominates.
"""
import json, sys
from pathlib import Path
from _results_root import results_root
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import load_config
from data_loader import load_dataset
from models import load_models
from pa_xai import get_schema
from pa_xai.core.alignment import align_schema
from pa_xai.core.schemas import _is_tcp
from explainers import SoftmaxModel
from pa_explainers import DATASET_SCHEMA_MAP

RESULTS = results_root()
PERUNIT = RESULTS / "perunit"
DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"]


def captum_ig_fixedbase(model, X, baseline, dev, n_steps=50):
    from captum.attr import IntegratedGradients
    m = SoftmaxModel(model.module if isinstance(model, torch.nn.DataParallel) else model).eval()
    ig = IntegratedGradients(m)
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    with torch.no_grad():
        tgt = torch.argmax(m(Xt), dim=1)
    out = np.zeros_like(X); bs = 4096
    for i in range(0, len(X), bs):
        xb = Xt[i:i+bs].requires_grad_(True)
        bb = torch.tensor(np.tile(baseline, (len(xb), 1)), dtype=torch.float32, device=dev)
        out[i:i+bs] = ig.attribute(xb, baselines=bb, target=tgt[i:i+bs], n_steps=n_steps,
                                   internal_batch_size=bs).detach().cpu().numpy()
    return out


def overlap(A, B, k=10):
    """Per-flow top-k overlap vector (rows with zero attribution on either side
    filtered out). Returns the array; callers take ``np.mean`` for the scalar and
    dump the vector for the compute_cis bootstrap CI (S4)."""
    out = []
    for a, b in zip(A, B):
        if np.abs(a).sum() > 0 and np.abs(b).sum() > 0:
            out.append(len(set(np.argsort(-np.abs(a))[:k]) & set(np.argsort(-np.abs(b))[:k])) / k)
    return np.asarray(out, dtype=np.float64)


def main():
    cfg = load_config(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for ds in DATASETS:
        b = load_dataset(ds, cfg.data)
        sch = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
        enc = sch.protocol_encoding; pidx = sch.protocol_index
        idx = np.load(RESULTS / "normal" / ds / "explanations" / "explain_indices.npy")
        raw = b.scaler.inverse_transform(b.X_test[idx])[:, pidx]
        udp = ~np.array([_is_tcp(float(p), enc) for p in raw])
        Xu = b.X_test[idx][udp].astype(np.float32)
        d = b.X_train.shape[1]
        dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes, cfg.dnn, dev, models=["dnn"], expected_split_mode=b.split_info.get("split_mode"))
        benign = b.X_train[b.y_train == 0].astype(np.float32)
        vb = captum_ig_fixedbase(dnn, Xu, benign[np.random.RandomState(0).randint(len(benign))], dev)
        std = np.load(RESULTS / "normal" / ds / "explanations" / "DNN_IG_attributions.npy")[udp]
        pa = np.load(RESULTS / "protocol-aware" / ds / "explanations" / "DNN_IG_attributions.npy")[udp]
        ov_std_vbase = overlap(std, vb)
        ov_std_pa = overlap(std, pa)
        ov_vbase_pa = overlap(vb, pa)
        # S4: per-flow overlap vectors (shape (<= n_udp,)) for compute_cis bootstrap CI.
        PERUNIT.mkdir(parents=True, exist_ok=True)
        np.savez(PERUNIT / f"boundary_confound_perflow_{ds}.npz",
                 ov_std_vbase=ov_std_vbase, ov_std_pa=ov_std_pa, ov_vbase_pa=ov_vbase_pa)
        r = {"n_udp": int(udp.sum()),
             "ov_std_vbase": float(np.mean(ov_std_vbase)),
             "ov_std_pa": float(np.mean(ov_std_pa)),
             "ov_vbase_pa": float(np.mean(ov_vbase_pa))}
        out[ds] = r
        print(f"[{ds}] IG UDP={r['n_udp']} | top10 overlap: std-vs-vbase={r['ov_std_vbase']:.3f} "
              f"std-vs-PA={r['ov_std_pa']:.3f} vbase-vs-PA={r['ov_vbase_pa']:.3f}", flush=True)
    (RESULTS / "boundary_confound.json").write_text(json.dumps(out, indent=2))
    print("BOUNDARY_CONFOUND_DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
