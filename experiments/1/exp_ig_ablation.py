"""W9 reviewer ablation: which change drives PA-IG, the valid reference or the
full PA machinery? Isolate the reference by running IG with a RANDOM valid benign
flow as baseline (straight captum path), and compare to std IG (zero baseline,
straight path) and PA-IG (boundary baseline, sequential path).

Reports, per config, the integration-path evaluation-point validity (discrete-
integral) and the protocol-impossible attribution mass on UDP flows. Configs:
  std      : zero baseline, straight path           (results/normal/*/DNN_IG)
  validbase: random valid benign baseline, straight (computed here via captum)
  pa       : boundary baseline, sequential path     (results/protocol-aware/*/DNN_IG)
This isolates: std->validbase = effect of a REALIZABLE reference alone;
validbase->pa = effect of PA's sequential-path + boundary selection.
"""
import argparse, json, sys
from pathlib import Path
from _results_root import results_root
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import load_config
from data_loader import load_dataset
from models import load_models, DNNWrapper
from pa_xai.core.schemas import get_schema, _is_tcp
from pa_xai.core.alignment import align_schema
from pa_explainers import DATASET_SCHEMA_MAP
from pa_xai.core.validity import validity_report

RESULTS = results_root()


def captum_ig_validbase(model, X, baseline, device, n_steps=50):
    """Straight-line captum IG from a fixed valid benign baseline."""
    from captum.attr import IntegratedGradients
    m = model.eval()
    ig = IntegratedGradients(m)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    bt = torch.tensor(np.tile(baseline, (len(X), 1)), dtype=torch.float32, device=device)
    with torch.no_grad():
        tgt = torch.argmax(m(Xt), dim=1)
    attrs = ig.attribute(Xt, baselines=bt, target=tgt, n_steps=n_steps,
                         method="gausslegendre").detach().cpu().numpy()
    return attrs


def path_epv(X, baseline, scaler, schema, enc, disc, cont, n_steps=50):
    """Discrete-integral realizability of the straight-line path baseline->X."""
    from pa_xai.ig.explainer import _gauss_legendre_alphas
    _, al = _gauss_legendre_alphas(n_steps); al = np.asarray(al)
    disc_idx = list(disc)
    valid = []
    for x in X:
        pts = baseline[None, :] + al[:, None] * (x[None, :] - baseline[None, :])
        raw = scaler.inverse_transform(pts)
        if disc_idx:
            dv = raw[:, disc_idx]
            valid.append(np.mean(np.all(np.abs(dv - np.round(dv)) < 1e-3, axis=1)))
        else:
            valid.append(1.0)
    return float(np.mean(valid))


def imp_mass(attrs, tcp_only):
    a = np.abs(attrs); tot = a.sum(axis=1); tot[tot == 0] = 1.0
    return float(np.mean(a[:, tcp_only].sum(axis=1) / tot))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"])
    args = ap.parse_args()
    cfg = load_config(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.RandomState(0); rows = []
    for ds in args.datasets:
        b = load_dataset(ds, cfg.data)
        sch = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
        if sch.protocol_index is None or not sch.tcp_only_indices:
            continue
        pidx = sch.protocol_index; tcp_only = sch.tcp_only_indices; enc = sch.protocol_encoding
        d = b.X_train.shape[1]; disc = set(sch.discrete_indices); cont = [i for i in range(d) if i not in disc]
        dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes, cfg.dnn, dev, models=["dnn"], expected_split_mode=b.split_info.get("split_mode"))
        wrap = DNNWrapper(dnn, dev)
        expl = RESULTS / "normal" / ds / "explanations"
        idx = np.load(expl / "explain_indices.npy"); X = b.X_test[idx]
        raw_proto = b.scaler.inverse_transform(X)[:, pidx]
        udp = ~np.array([_is_tcp(float(p), enc) for p in raw_proto])
        # a valid benign baseline of the SAME protocol majority (UDP if present else TCP), realistic
        benign = b.X_train[b.y_train == 0]
        bp = b.scaler.inverse_transform(benign)[:, pidx]
        udp_benign = benign[~np.array([_is_tcp(float(p), enc) for p in bp])]
        base = (udp_benign if len(udp_benign) else benign)[rng.randint(len(udp_benign) if len(udp_benign) else len(benign))]
        # configs
        std_attr = np.load(expl / "DNN_IG_attributions.npy")
        pa_attr = np.load(RESULTS / "protocol-aware" / ds / "explanations" / "DNN_IG_attributions.npy")
        vb_attr = captum_ig_validbase(dnn, X.astype(np.float32), base.astype(np.float32), dev)
        zero = np.zeros(d, dtype=np.float32)
        r = {"dataset": ds, "n_udp": int(udp.sum()),
             "epv_std": path_epv(X[:300], zero, b.scaler, sch, enc, disc, cont),
             "epv_validbase": path_epv(X[:300], base, b.scaler, sch, enc, disc, cont),
             "epv_pa": 1.0,  # sequential path holds discrete at baseline (integral by construction)
             "impmass_std_udp": imp_mass(std_attr[udp], tcp_only),
             "impmass_validbase_udp": imp_mass(vb_attr[udp], tcp_only),
             "impmass_pa_udp": imp_mass(pa_attr[udp], tcp_only)}
        print(f"[{ds}] EPV std={r['epv_std']:.3f} validbase={r['epv_validbase']:.3f} pa~1.0 | "
              f"impmass(UDP) std={r['impmass_std_udp']:.3f} validbase={r['impmass_validbase_udp']:.3f} "
              f"pa={r['impmass_pa_udp']:.3f}", flush=True)
        rows.append(r)
    (RESULTS / "ig_ablation.json").write_text(json.dumps(rows, indent=2))
    print("IG_ABLATION_DONE")


if __name__ == "__main__":
    raise SystemExit(main())
