"""W1 reviewer baseline: is PA-LIME beaten by a trivial post-hoc mask?

A cheap competitor to PA-LIME: take a STANDARD LIME attribution and zero out the
protocol-impossible (TCP-only) features for the flow's protocol, then renormalize.
By construction this reaches 0 impossible-attribution mass at microsecond cost.
The question the reviewer poses: does PA-LIME beat this masked baseline on an
INDEPENDENT measure (faithfulness), or does it only match it on impossible mass at
1000x latency? We compare, on protocol-mismatched (UDP) flows:
  (a) impossible-attribution mass: standard, masked-standard, PA
  (b) faithfulness (protocol-VALID ablation, the paper's corrected metric):
      standard, masked-standard, PA
If PA-LIME's faithfulness on these flows exceeds masked-standard-LIME's, the engine
buys something the mask cannot; if it only ties, the mask suffices for that gain.
"""
import argparse, json, sys
from pathlib import Path
from _results_root import results_root
import numpy as np, torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import load_config
from data_loader import load_dataset
from models import load_models, DNNWrapper, RFWrapper, XGBWrapper
from pa_xai.core.schemas import get_schema
from pa_xai.core.alignment import align_schema, tcp_label_value_for
from pa_xai.core.constraints import ConstraintEnforcer
from pa_explainers import DATASET_SCHEMA_MAP
from pa_xai.core.schemas import _is_tcp

RESULTS = results_root()
PERUNIT = RESULTS / "perunit"


def valid_faithfulness(predict_fn, X, y, attrs, schema, enforcer, enc, tcp_label, proto_idx, k=10):
    """Protocol-valid single-feature-group ablation faithfulness (Pearson r of
    mean|attr| vs prob-drop), ablating to a protocol-conditional mean then
    enforcing to a valid state. Simplified per-feature version for this comparison."""
    base = predict_fn(X); yt = y.astype(int); bt = base[np.arange(len(y)), yt]
    imp = np.mean(np.abs(attrs), axis=0)
    d = X.shape[1]
    # protocol-conditional means
    gmean = X.mean(axis=0)
    drops = np.zeros(d)
    for j in range(d):
        Xm = X.copy(); Xm[:, j] = gmean[j]
        raw = enforcer.enforce(_inv(Xm, schema), protocol_value=None, protocol_encoding=enc,
                               **({"tcp_label_value": tcp_label} if tcp_label is not None else {}))
        Xv = _fwd(raw, schema)
        pm = predict_fn(Xv)
        drops[j] = np.mean(bt - pm[np.arange(len(y)), yt])
    if np.std(imp) > 0 and np.std(drops) > 0:
        return float(stats.pearsonr(imp, drops).correlation)
    return float("nan")


_SCALER = {}
def _inv(X, schema): return _SCALER['s'].inverse_transform(X)
def _fwd(X, schema): return _SCALER['s'].transform(X)


def imp_mass(attrs, tcp_only):
    """Per-flow impossible-attribution mass vector (shape (n_flows,)).

    Returns the per-row vector; callers take ``np.mean`` for the scalar reported
    in the JSON and dump the vector for the compute_cis bootstrap CI (S2b)."""
    a = np.abs(attrs); tot = a.sum(axis=1); tot[tot == 0] = 1.0
    return (a[:, tcp_only].sum(axis=1) / tot).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"])
    args = ap.parse_args()
    cfg = load_config(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for ds in args.datasets:
        b = load_dataset(ds, cfg.data); _SCALER['s'] = b.scaler
        sch = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
        if sch.protocol_index is None or not sch.tcp_only_indices:
            continue
        enf = ConstraintEnforcer(sch); enc = sch.protocol_encoding
        tcp_label = tcp_label_value_for(sch); pidx = sch.protocol_index; tcp_only = sch.tcp_only_indices
        dnn, rf, xgb, _ = load_models(cfg.models_dir, b.dataset_name, b.X_train.shape[1],
                                      b.num_classes, cfg.dnn, dev, models=["dnn"], expected_split_mode=b.split_info.get("split_mode"))
        pf = DNNWrapper(dnn, dev).predict_proba
        expl = RESULTS / "normal" / ds / "explanations"
        idx = np.load(expl / "explain_indices.npy"); X = b.X_test[idx]; y = b.y_test[idx]
        raw_proto = b.scaler.inverse_transform(X)[:, pidx]
        udp = ~np.array([_is_tcp(float(p), enc) for p in raw_proto])
        if udp.sum() == 0:
            continue
        Xu, yu = X[udp], y[udp]
        std_attr = np.load(expl / "DNN_LIME_attributions.npy")[udp]
        pa_attr = np.load(RESULTS / "protocol-aware" / ds / "explanations" / "DNN_LIME_attributions.npy")[udp]
        # masked baseline: zero TCP-only features on the standard attribution
        masked = std_attr.copy(); masked[:, tcp_only] = 0.0
        mass_std = imp_mass(std_attr, tcp_only)
        mass_masked = imp_mass(masked, tcp_only)
        mass_pa = imp_mass(pa_attr, tcp_only)
        # S2b: per-flow mass vectors (shape (n_udp,)) for compute_cis bootstrap CI.
        PERUNIT.mkdir(parents=True, exist_ok=True)
        np.savez(PERUNIT / f"masking_mass_perflow_{ds}.npz",
                 std=mass_std, masked=mass_masked, pa=mass_pa)
        r = {"dataset": ds, "n_udp": int(udp.sum()), "udp_frac": float(udp.mean()),
             "impmass_std": float(np.mean(mass_std)),
             "impmass_masked": float(np.mean(mass_masked)),
             "impmass_pa": float(np.mean(mass_pa)),
             "faith_std": valid_faithfulness(pf, Xu, yu, std_attr, sch, enf, enc, tcp_label, pidx),
             "faith_masked": valid_faithfulness(pf, Xu, yu, masked, sch, enf, enc, tcp_label, pidx),
             "faith_pa": valid_faithfulness(pf, Xu, yu, pa_attr, sch, enf, enc, tcp_label, pidx)}
        print(f"[{ds}] UDP={r['n_udp']} ({r['udp_frac']*100:.1f}%) | impmass std={r['impmass_std']:.3f} "
              f"masked={r['impmass_masked']:.3f} pa={r['impmass_pa']:.3f} | valid-faith std={r['faith_std']:.3f} "
              f"masked={r['faith_masked']:.3f} pa={r['faith_pa']:.3f}", flush=True)
        rows.append(r)
    (RESULTS / "masking_baseline.json").write_text(json.dumps(rows, indent=2))
    print("MASKING_BASELINE_DONE")


if __name__ == "__main__":
    raise SystemExit(main())
