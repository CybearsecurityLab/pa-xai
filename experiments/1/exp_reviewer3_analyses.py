"""Reviewer #3 round-3 analyses (all cheap, from saved artifacts / test data):

MB  real-flow predicate calibration: fraction of ACTUAL test flows (all classes)
    that satisfy each constraint family, per dataset. Proves the ~0.01-0.05% EPV
    of standard neighborhoods is not merely predicate miscalibration: if real
    flows pass at a high rate but random neighborhoods do not, the gap is real.

MC  within-model vs cross-model consensus: recompute inter-explainer agreement
    (Spearman of |attr|, top-10 overlap) restricted to SAME-model method pairs,
    and separately for cross-model pairs, to show the pooled statistic conflates
    two phenomena (different models SHOULD disagree).

Gradient-side consequence: std vs PA IG/DeepLIFT attributions differ on UDP flows
    (cosine, top-10 overlap), the gradient analogue of the LIME surrogate-
    divergence result (a CONSEQUENCE metric, not a correctness claim).
"""
import argparse, gc, json, sys
from pathlib import Path
from _results_root import results_root
from itertools import combinations
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import cosine as _cos

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import load_config
from data_loader import load_dataset
from pa_xai import get_schema
from pa_xai.core.alignment import align_schema
from pa_xai.core.schemas import _is_tcp
from pa_xai.core.validity import validity_report, TIER1_CATEGORIES, TIER2_CATEGORIES, ALL_CATEGORIES
from pa_explainers import DATASET_SCHEMA_MAP

RESULTS = results_root()
DATASETS = ["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018", "cic-iiot-2025"]
GRAD_DS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"]
METHODS = ["SHAP", "LIME", "IG", "DeepLIFT"]


MAX_ROWS = 50000  # cap for the calibration pass rate (ample for an estimate)


def realflow_calibration():
    cfg = load_config(); out = {}
    for ds in DATASETS:
        try:
            b = load_dataset(ds, cfg.data)
            schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
            enc = schema.protocol_encoding
            Xt = b.X_test
            if len(Xt) > MAX_ROWS:
                rng = np.random.default_rng(42)
                Xt = Xt[rng.choice(len(Xt), MAX_ROWS, replace=False)]
            Xr = b.scaler.inverse_transform(Xt).astype(np.float64)
            rep = validity_report(Xr, schema, protocol_encoding=enc)
            rates = rep.category_rates()          # fraction of rows VIOLATING each family
            inst = dict(rep.per_constraint_instances)
            fam = {c: (1.0 - rates[c]) for c in ALL_CATEGORIES if inst.get(c, 0) > 0}  # PASS rate
            out[ds] = {"n_test": int(len(Xr)), "overall_valid": rep.valid_rate,
                       "tier1_valid": rep.tier1_rate, "tier2_valid": rep.tier2_rate,
                       "family_pass": {k: round(v, 4) for k, v in fam.items()}}
            print(f"[MB {ds}] n={len(Xr)} overall={rep.valid_rate:.3f} tier1={rep.tier1_rate:.3f} "
                  f"tier2={rep.tier2_rate:.3f}", flush=True)
            for k, v in fam.items():
                print(f"        {k}: real-flow pass {100*v:.2f}%", flush=True)
            del b, Xr, Xt; gc.collect()
        except Exception as e:  # noqa: BLE001
            print(f"[MB {ds}] FAILED: {type(e).__name__}: {e}", flush=True)
            out[ds] = {"error": f"{type(e).__name__}: {e}"}
    return out


def _load_attr(regime, ds, method):
    p = RESULTS / regime / ds / "explanations" / f"DNN_{method}_attributions.npy"
    return np.load(p) if p.exists() else None


def gradient_consequence():
    cfg = load_config(); out = {}
    for ds in GRAD_DS:
        b = load_dataset(ds, cfg.data)
        schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
        enc = schema.protocol_encoding; pidx = schema.protocol_index
        idx = np.load(RESULTS / "normal" / ds / "explanations" / "explain_indices.npy")
        raw_proto = b.scaler.inverse_transform(b.X_test[idx])[:, pidx]
        udp = ~np.array([_is_tcp(float(p), enc) for p in raw_proto])
        out[ds] = {"n_udp": int(udp.sum())}
        for m in ["IG", "DeepLIFT"]:
            s = _load_attr("normal", ds, m); p = _load_attr("protocol-aware", ds, m)
            if s is None or p is None:
                continue
            su, pu = s[udp], p[udp]
            coss, ovs = [], []
            for a, c in zip(su, pu):
                if np.abs(a).sum() > 0 and np.abs(c).sum() > 0:
                    coss.append(1 - _cos(a, c))
                    ia = set(np.argsort(-np.abs(a))[:10]); ic = set(np.argsort(-np.abs(c))[:10])
                    ovs.append(len(ia & ic) / 10.0)
            out[ds][m] = {"cos_std_pa": float(np.mean(coss)), "top10_overlap": float(np.mean(ovs))}
            print(f"[GRAD {ds}/{m}] UDP={udp.sum()} cos(std,PA)={np.mean(coss):.3f} "
                  f"top10-overlap={np.mean(ovs):.3f}", flush=True)
    return out


def consensus_within_vs_cross():
    """Spearman of |attr| and top-10 overlap for SAME-model vs CROSS-model method
    pairs. Same-model uses (DNN,method) pairs on the shared instance set; cross
    uses DNN-vs-RF for methods both support (SHAP, LIME)."""
    out = {}
    for ds in GRAD_DS:
        attrs = {}
        for m in METHODS:
            a = _load_attr("normal", ds, m)
            if a is not None:
                attrs[("DNN", m)] = a
        for m in ["SHAP", "LIME"]:
            a = _load_attr("normal", ds, m.replace("DNN", ""))  # RF path
            rf = RESULTS / "normal" / ds / "explanations" / f"RF_{m}_attributions.npy"
            if rf.exists():
                attrs[("RF", m)] = np.load(rf)
        # within-model (DNN) pairs
        keys = [k for k in attrs if k[0] == "DNN"]
        wr, wo = [], []
        for (ka, kb) in combinations(keys, 2):
            A, B = attrs[ka], attrs[kb]
            n = min(len(A), len(B))
            for i in range(min(n, 300)):
                rho = spearmanr(np.abs(A[i]), np.abs(B[i])).correlation
                if rho == rho:
                    wr.append(rho)
                ia = set(np.argsort(-np.abs(A[i]))[:10]); ib = set(np.argsort(-np.abs(B[i]))[:10])
                wo.append(len(ia & ib) / 10.0)
        # cross-model pairs (DNN vs RF, same method)
        cr, co = [], []
        for m in ["SHAP", "LIME"]:
            if ("DNN", m) in attrs and ("RF", m) in attrs:
                A, B = attrs[("DNN", m)], attrs[("RF", m)]
                n = min(len(A), len(B))
                for i in range(min(n, 300)):
                    rho = spearmanr(np.abs(A[i]), np.abs(B[i])).correlation
                    if rho == rho:
                        cr.append(rho)
                    ia = set(np.argsort(-np.abs(A[i]))[:10]); ib = set(np.argsort(-np.abs(B[i]))[:10])
                    co.append(len(ia & ib) / 10.0)
        out[ds] = {
            "within_model_spearman": float(np.mean(wr)) if wr else float("nan"),
            "within_model_top10": float(np.mean(wo)) if wo else float("nan"),
            "cross_model_spearman": float(np.mean(cr)) if cr else float("nan"),
            "cross_model_top10": float(np.mean(co)) if co else float("nan"),
        }
        print(f"[CONSENSUS {ds}] within-model rho={out[ds]['within_model_spearman']:.3f} "
              f"top10={out[ds]['within_model_top10']:.3f} | cross-model rho={out[ds]['cross_model_spearman']:.3f} "
              f"top10={out[ds]['cross_model_top10']:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["calib", "grad", "consensus", "all"], default="all")
    args = ap.parse_args()
    outp = RESULTS / "reviewer3_analyses.json"
    res = json.loads(outp.read_text()) if outp.exists() else {}
    if args.part in ("calib", "all"):
        res["realflow_calibration"] = realflow_calibration()
    if args.part in ("grad", "all"):
        res["gradient_consequence"] = gradient_consequence()
    if args.part in ("consensus", "all"):
        res["consensus_within_vs_cross"] = consensus_within_vs_cross()
    outp.write_text(json.dumps(res, indent=2))
    print("REVIEWER3_ANALYSES_DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
