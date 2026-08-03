"""EPV for gradient explainers: Evaluation-Point Validity of the IG path.

Gradient methods build no neighborhood; they evaluate the model along a path
from a REFERENCE. Standard IG integrates the straight line from an all-zeros
baseline, so every interior point has FRACTIONAL discrete features (protocol=2.6,
a SYN count of 0.4) and broken length arithmetic -> protocol-INVALID. PA-IG holds
discrete features at a real protocol-matched prototype and interpolates only
continuous features -> every path point is a realizable network state.

This measures the fraction of the ~50 integration-path points (per explained
flow) that are protocol-valid (tier-1 hard invariants), standard vs PA. It is
the gradient-method analog of the LIME neighborhood-validity gain, on the SAME
validity predicate. Frozen design: docs/REVALIDATION_STATUS.md section H.
"""
import argparse
import json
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
from pa_xai.core.schemas import get_schema, TCP_PROTOCOL_INT   # noqa: E402
from pa_xai.core.alignment import align_schema, tcp_label_value_for  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP         # noqa: E402
from pa_xai.ig.explainer import ProtocolAwareIG, _gauss_legendre_alphas  # noqa: E402
from pa_xai.core.validity import validity_report     # noqa: E402

RESULTS = results_root()


def measure(ds, cfg, device, n_flows=300, n_steps=50):
    bundle = load_dataset(ds, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), bundle.feature_names)
    enc = schema.protocol_encoding
    dnn, _, _, _ = load_models(cfg.models_dir, bundle.dataset_name, bundle.X_train.shape[1],
                               bundle.num_classes, cfg.dnn, device, models=["dnn"], expected_split_mode=bundle.split_info.get("split_mode"))
    # Thread the scaler so the explainer round-trips the protocol column to RAW
    # units for per-protocol baseline selection (X_train / X_test are scaled).
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    ig = ProtocolAwareIG(schema, dnn, bundle.X_train,
                         scaler=bundle.scaler, tcp_label_value=tcp_label_value)
    _, alphas = _gauss_legendre_alphas(n_steps)
    alphas = np.asarray(alphas)
    d = bundle.X_train.shape[1]
    disc = set(schema.discrete_indices)
    cont = [i for i in range(d) if i not in disc]

    rng = np.random.RandomState(0)
    idx = rng.choice(len(bundle.X_test), size=min(n_flows, len(bundle.X_test)), replace=False)
    X = bundle.X_test[idx].astype(np.float32)
    with torch.no_grad():
        tgt = torch.argmax(dnn(torch.tensor(X, device=device)), dim=1).cpu().numpy()

    std_pts, pa_pts = [], []
    for x, t in zip(X, tgt):
        # standard IG: straight line alpha*x from the zeros baseline (all features)
        std_pts.append(alphas[:, None] * x[None, :])
        # PA-IG Phase-1: discrete held at protocol-matched prototype, continuous interpolated
        base = ig._select_baseline(x, int(t)).astype(np.float32)
        pp = np.tile(base, (n_steps, 1))
        pp[:, cont] = base[cont] + alphas[:, None] * (x[cont] - base[cont])
        pa_pts.append(pp)
    std_pts = np.concatenate(std_pts, axis=0)   # (n_flows*n_steps, d)
    pa_pts = np.concatenate(pa_pts, axis=0)

    std_raw = bundle.scaler.inverse_transform(std_pts)
    pa_raw = bundle.scaler.inverse_transform(pa_pts)
    std_rep = validity_report(std_raw, schema, protocol_encoding=enc)
    pa_rep = validity_report(pa_raw, schema, protocol_encoding=enc)

    # Discrete-integrality: the constraint the path DIRECTLY breaks and PA
    # directly fixes (std interpolation makes protocol=2.6, SYN=0.4; PA holds
    # discrete at a real prototype). Clean of the schema's over-rejection of
    # real cic/cse traffic. discrete valid iff all discrete raw features integral.
    disc_idx = list(disc)

    def disc_int_rate(raw):
        if not disc_idx:
            return 1.0
        dv = raw[:, disc_idx]
        return float(np.mean(np.all(np.abs(dv - np.round(dv)) < 1e-3, axis=1)))

    # Control ceiling: tier-1 validity of the REAL explained flows (raw units).
    control_tier1 = float(validity_report(
        bundle.scaler.inverse_transform(X), schema, protocol_encoding=enc).tier1_valid.mean())

    row = {
        "dataset": ds, "n_flows": int(len(X)), "n_steps": n_steps,
        "std_path_tier1_valid": float(std_rep.tier1_valid.mean()),
        "pa_path_tier1_valid": float(pa_rep.tier1_valid.mean()),
        "std_path_alltier_valid": float(np.mean(std_rep.tier1_valid & std_rep.tier2_valid)),
        "pa_path_alltier_valid": float(np.mean(pa_rep.tier1_valid & pa_rep.tier2_valid)),
        "std_path_discrete_integral": disc_int_rate(std_raw),
        "pa_path_discrete_integral": disc_int_rate(pa_raw),
        "control_real_flow_tier1_valid": control_tier1,
    }
    print(f"[{ds}] EPV tier1 std={row['std_path_tier1_valid']:.4f} pa={row['pa_path_tier1_valid']:.4f} "
          f"(real-flow ceiling {control_tier1:.4f}) | discrete-integral std={row['std_path_discrete_integral']:.4f} "
          f"pa={row['pa_path_discrete_integral']:.4f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"])
    args = ap.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for ds in args.datasets:
        try:
            rows.append(measure(ds, cfg, device))
        except Exception as e:
            print(f"[{ds}] FAILED: {type(e).__name__}: {e}", flush=True)
    (RESULTS / "gradient_path_validity.json").write_text(json.dumps(rows, indent=2))
    print("\n===== EVALUATION-POINT VALIDITY: IG integration path (tier-1) =====")
    print(f"{'dataset':16} {'std path valid':>15} {'PA path valid':>14}")
    for r in rows:
        print(f"{r['dataset']:16} {r['std_path_tier1_valid']*100:14.2f}% {r['pa_path_tier1_valid']*100:13.2f}%")
    print("EPV_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
