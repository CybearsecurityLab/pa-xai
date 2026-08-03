"""Reviewer #2 M2 + M3: does evaluating the model at INVALID neighborhood points
actually change the explanation (downstream consequence), and is any change due to
validity REPAIR or merely to resampling toward the training manifold?

Around each anchor flow we build THREE LIME neighborhoods (raw/physical units,
paper's sigma=0.1*range, num_samples=2000):
  std : classic Gaussian on every feature            (invalid by construction)
  proj: std Gaussian THEN ConstraintEnforcer.enforce (valid; NO manifold resample)
  pa  : DomainConstraintFuzzer                        (valid; protocol+discrete
        resampled from the training distribution)

M2(a) PREDICTION DIVERGENCE: the classifier's output distribution on the invalid
std cloud vs the valid clouds around the SAME anchor. If these diverge, the
surrogate summarizes model behavior in a different output regime than any real
flow of the anchor's protocol occupies. Reported: mean predicted-class prob and
class-flip rate per regime, and Jensen-Shannon divergence std-vs-valid.

M2(b) SURROGATE DIVERGENCE: fit the LIME weighted-ridge surrogate on each cloud
(same kernel/width), compare coefficient vectors: cosine similarity and top-10
feature-set overlap. Low similarity => the explanation LIME reports is driven by
model behavior at points no valid flow can reach.

M3 ISOLATION: std->proj isolates validity REPAIR alone (same Gaussian draw,
enforced); proj->pa isolates manifold RESAMPLING. Reported on UDP flows for
impossible-attribution mass and protocol-valid faithfulness, so the reviewer can
see which mechanism moves which metric.
"""
import argparse, json, os, sys
from pathlib import Path
from _results_root import results_root
import numpy as np
from scipy.spatial.distance import cosine as _cos
from scipy.stats import entropy

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import load_config
from data_loader import load_dataset
from models import load_models, DNNWrapper
from pa_xai import get_schema
from pa_xai.core.constraints import ConstraintEnforcer
from pa_xai.core.alignment import align_schema
from pa_xai.core.schemas import _is_tcp
from pa_xai.lime.fuzzer import DomainConstraintFuzzer
from pa_xai.core.validity import validity_report
from pa_explainers import DATASET_SCHEMA_MAP

RESULTS = results_root()
PERUNIT = RESULTS / "perunit"
SIGMA = 0.1
NUM_SAMPLES = 2000
SEED = 42


def std_neighborhood(x_raw, n, sigma_vec, rng):
    d = x_raw.shape[0]
    nb = np.tile(x_raw, (n, 1)).astype(np.float64)
    nb[1:] += rng.normal(0.0, 1.0, size=(n, d))[1:] * sigma_vec
    nb[0] = x_raw
    return nb


def enforce_all(enf, schema, nb, enc):
    nb = nb.copy()
    if schema.protocol_index is not None:
        for proto in np.unique(nb[:, schema.protocol_index]):
            m = nb[:, schema.protocol_index] == proto
            g = nb[m]; enf.enforce(g, protocol_value=float(proto), protocol_encoding=enc); nb[m] = g
    else:
        enf.enforce(nb, protocol_value=None, protocol_encoding=enc)
    return nb


def lime_surrogate(nb_scaled, probs_cls, anchor_scaled):
    """LIME weighted-ridge surrogate: coeffs of prob_cls ~ scaled features,
    weights = exp(-D^2 / width^2), D euclidean in scaled space (LIME default
    width = 0.75*sqrt(d))."""
    from sklearn.linear_model import Ridge
    d = nb_scaled.shape[1]
    width = 0.75 * np.sqrt(d)
    D = np.sqrt(((nb_scaled - anchor_scaled[None, :]) ** 2).sum(axis=1))
    w = np.exp(-(D ** 2) / (width ** 2))
    m = Ridge(alpha=1.0, fit_intercept=True)
    m.fit(nb_scaled, probs_cls, sample_weight=w)
    return m.coef_.astype(np.float64)


def omab_terms(Z, anchor_scaled, alpha=1.0):
    """OMAB (Theorem 1) per-anchor kernel weights + realized data-dependent gain.

    Z = the STD-design scaled neighborhood (same matrix ``lime_surrogate`` fits). Returns
    ``pi`` (weights exp(-D^2/width^2), width=0.75*sqrt(d) — the audit instrument's kernel,
    matching ``lime_surrogate``) and ``sv_max_gain`` = max_j s_j/(s_j^2+alpha) for the
    singular values of B = Pi^{1/2} X_c, X_c the Pi-weighted column-centered design (the
    data-dependent RHS constant in PAPER_THEOREMS Thm 1)."""
    Z = np.asarray(Z, dtype=np.float64)
    d = Z.shape[1]
    width = 0.75 * np.sqrt(d)
    D = np.sqrt(((Z - anchor_scaled[None, :].astype(np.float64)) ** 2).sum(axis=1))
    pi = np.exp(-(D ** 2) / (width ** 2))
    s = pi.sum()
    if s <= 0:
        return pi, float("nan")
    mu = (Z * pi[:, None]).sum(axis=0) / s
    Xc = Z - mu[None, :]
    B = np.sqrt(pi)[:, None] * Xc
    sv = np.linalg.svd(B, compute_uv=False)
    gain = float(np.max(sv / (sv ** 2 + alpha))) if sv.size else float("nan")
    return pi, gain


def topk_overlap(a, b, k=10):
    ia = set(np.argsort(-np.abs(a))[:k]); ib = set(np.argsort(-np.abs(b))[:k])
    return len(ia & ib) / float(k)


def js_div(p, q, bins=20):
    lo = min(p.min(), q.min()); hi = max(p.max(), q.max())
    if hi <= lo:
        return 0.0
    e = np.linspace(lo, hi, bins + 1)
    hp = np.histogram(p, bins=e)[0] + 1e-9; hp /= hp.sum()
    hq = np.histogram(q, bins=e)[0] + 1e-9; hq /= hq.sum()
    m = 0.5 * (hp + hq)
    return float(0.5 * entropy(hp, m) + 0.5 * entropy(hq, m))


def imp_mass(attr, tcp_only):
    a = np.abs(attr); tot = a.sum()
    return float(a[tcp_only].sum() / tot) if tot > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"])
    ap.add_argument("--n-anchors", type=int, default=120)
    ap.add_argument("--save-omab", action="store_true",
                    help="Theorem-1 (OMAB) empirical instrument: persist per-anchor w_std, "
                         "w_swap=w(std_nb, f(proj_nb)), w_proj, kernel weights pi, delta="
                         "f(z)-f(Pz), and sv_max_gain to perunit/omab_<ds>.npz (PAPER_THEOREMS "
                         "1.6). Additive-only: no existing output or RNG draw changes.")
    args = ap.parse_args()
    cfg = load_config()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for ds in args.datasets:
        b = load_dataset(ds, cfg.data)
        schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), b.feature_names)
        enc = schema.protocol_encoding
        scaler = b.scaler
        Xtr_raw = scaler.inverse_transform(b.X_train)
        feat_range = Xtr_raw.max(axis=0) - Xtr_raw.min(axis=0)
        sigma_vec = SIGMA * feat_range
        d = b.X_train.shape[1]
        dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes, cfg.dnn, dev, models=["dnn"], expected_split_mode=b.split_info.get("split_mode"))
        pf = DNNWrapper(dnn, dev).predict_proba
        enf = ConstraintEnforcer(schema)
        fuzzer = DomainConstraintFuzzer(schema, X_train=Xtr_raw)
        expl = RESULTS / "normal" / ds / "explanations"
        idx = np.load(expl / "explain_indices.npy")
        rng = np.random.default_rng(SEED)
        take = idx[:args.n_anchors]
        pidx = schema.protocol_index
        tcp_only = schema.tcp_only_indices if schema.tcp_only_indices else []
        agg = {k: [] for k in [
            "meanp_std", "meanp_proj", "meanp_pa", "flip_std", "flip_proj", "flip_pa",
            "js_std_proj", "js_std_pa", "cos_std_proj", "cos_std_pa", "cos_proj_pa",
            "ov_std_proj", "ov_std_pa", "ov_proj_pa",
            "epv_std", "epv_proj", "epv_pa"]}
        udp_agg = {k: [] for k in ["imp_std", "imp_proj", "imp_pa"]}
        # OMAB (Theorem 1) per-anchor persistence — only when --save-omab (additive; the
        # swap-arm Ridge fit and SVD consume no RNG, so all existing outputs are unchanged).
        omab = {k: [] for k in ["w_std", "w_swap", "w_proj", "pi", "delta",
                                "sv_max_gain", "anchor_idx"]}
        for i in take:
            x_raw = Xtr_raw[0] * 0 + scaler.inverse_transform(b.X_test[i:i+1])[0]
            anchor_scaled = b.X_test[i]
            cls = int(np.argmax(pf(anchor_scaled[None, :])[0]))
            std_nb = std_neighborhood(x_raw, NUM_SAMPLES, sigma_vec, rng)
            proj_nb = enforce_all(enf, schema, std_nb, enc)
            pa_nb = fuzzer.generate(x_raw.astype(np.float64), NUM_SAMPLES, sigma_vec)
            # validity (raw space)
            agg["epv_std"].append(validity_report(std_nb, schema, protocol_encoding=enc).valid_rate)
            agg["epv_proj"].append(validity_report(proj_nb, schema, protocol_encoding=enc).valid_rate)
            agg["epv_pa"].append(validity_report(pa_nb, schema, protocol_encoding=enc).valid_rate)
            out = {}
            for tag, nb in (("std", std_nb), ("proj", proj_nb), ("pa", pa_nb)):
                nb_scaled = scaler.transform(nb).astype(np.float32)
                p = pf(nb_scaled)
                pc = p[:, cls]
                out[tag] = (nb_scaled, pc, p.argmax(axis=1))
                agg[f"meanp_{tag}"].append(float(pc.mean()))
                agg[f"flip_{tag}"].append(float((p.argmax(axis=1) != cls).mean()))
            agg["js_std_proj"].append(js_div(out["std"][1], out["proj"][1]))
            agg["js_std_pa"].append(js_div(out["std"][1], out["pa"][1]))
            c_std = lime_surrogate(out["std"][0], out["std"][1], anchor_scaled)
            c_proj = lime_surrogate(out["proj"][0], out["proj"][1], anchor_scaled)
            c_pa = lime_surrogate(out["pa"][0], out["pa"][1], anchor_scaled)
            agg["cos_std_proj"].append(1 - _cos(c_std, c_proj))
            agg["cos_std_pa"].append(1 - _cos(c_std, c_pa))
            agg["cos_proj_pa"].append(1 - _cos(c_proj, c_pa))
            agg["ov_std_proj"].append(topk_overlap(c_std, c_proj))
            agg["ov_std_pa"].append(topk_overlap(c_std, c_pa))
            agg["ov_proj_pa"].append(topk_overlap(c_proj, c_pa))
            if args.save_omab:
                # Theorem-1 target-swap arm: SAME std design, targets swapped to f(proj_nb).
                # (This is the theorem's w_proj; the existing c_proj is the design-change arm,
                # saved separately for the triangle decomposition in PAPER_THEOREMS 1.5.)
                w_swap = lime_surrogate(out["std"][0], out["proj"][1], anchor_scaled)
                delta = out["std"][1].astype(np.float64) - out["proj"][1].astype(np.float64)
                pi, gain = omab_terms(out["std"][0], anchor_scaled)
                omab["w_std"].append(c_std)
                omab["w_swap"].append(w_swap)
                omab["w_proj"].append(c_proj)
                omab["pi"].append(pi)
                omab["delta"].append(delta)
                omab["sv_max_gain"].append(gain)
                omab["anchor_idx"].append(int(i))
            # impossible-mass on UDP anchors only
            raw_proto = x_raw[pidx] if pidx is not None else None
            if pidx is not None and len(tcp_only) and not _is_tcp(float(raw_proto), enc):
                udp_agg["imp_std"].append(imp_mass(c_std, tcp_only))
                udp_agg["imp_proj"].append(imp_mass(c_proj, tcp_only))
                udp_agg["imp_pa"].append(imp_mass(c_pa, tcp_only))
        # S3: dump the FULL per-anchor accumulators (agg arrays shape (n_anchors,);
        # udp_agg imp_* arrays shape (n_udp_anchors,)) so compute_cis can build the
        # paired per-anchor std-vs-valid difference CIs + Wilcoxon. Unit = anchor.
        PERUNIT.mkdir(parents=True, exist_ok=True)
        np.savez(PERUNIT / f"downstream_peranchor_{ds}.npz",
                 **{k: np.asarray(v, dtype=float) for k, v in agg.items()},
                 **{k: np.asarray(v, dtype=float) for k, v in udp_agg.items()})
        if args.save_omab and omab["anchor_idx"]:
            # LHS = ||w_std - w_swap||; RHS_free = (1/(2*sqrt(alpha)))*sqrt(sum pi*delta^2),
            # alpha=1. Theorem 1 => LHS <= RHS_free per anchor (checked at analysis time).
            omab_path = PERUNIT / f"omab_{ds}.npz"
            np.savez(
                omab_path,
                w_std=np.asarray(omab["w_std"], dtype=np.float64),
                w_swap=np.asarray(omab["w_swap"], dtype=np.float64),
                w_proj=np.asarray(omab["w_proj"], dtype=np.float64),
                pi=np.asarray(omab["pi"], dtype=np.float64),
                delta=np.asarray(omab["delta"], dtype=np.float64),
                sv_max_gain=np.asarray(omab["sv_max_gain"], dtype=np.float64),
                anchor_idx=np.asarray(omab["anchor_idx"], dtype=np.int64),
                alpha=np.asarray([1.0], dtype=np.float64),
                seed=np.asarray([SEED], dtype=np.int64),
            )
            ws = np.asarray(omab["w_std"]); wsw = np.asarray(omab["w_swap"])
            lhs = np.sqrt(((ws - wsw) ** 2).sum(axis=1))
            pi_a = np.asarray(omab["pi"]); dl = np.asarray(omab["delta"])
            rhs_free = 0.5 * np.sqrt((pi_a * dl ** 2).sum(axis=1))  # (1/(2*sqrt(1)))*...
            n_ok = int((lhs <= rhs_free + 1e-9).sum())
            print(f"    [OMAB] saved {omab_path.name}: {len(lhs)} anchors, "
                  f"LHS<=RHS_free {n_ok}/{len(lhs)} "
                  f"(max LHS={lhs.max():.4g}, med RHS/LHS="
                  f"{np.median(rhs_free / np.maximum(lhs, 1e-12)):.2f})", flush=True)
        def _boot_ci(vals, n_boot=2000, seed=0):
            if not vals:
                return [float("nan"), float("nan")]
            a = np.asarray(vals, dtype=float); rs = np.random.RandomState(seed)
            means = [a[rs.randint(0, len(a), len(a))].mean() for _ in range(n_boot)]
            return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

        r = {"dataset": ds, "n_anchors": int(len(take)), "n_udp_anchors": len(udp_agg["imp_std"])}
        for k, v in agg.items():
            r[k] = float(np.mean(v)) if v else float("nan")
        for k, v in udp_agg.items():
            r[k] = float(np.mean(v)) if v else float("nan")
        # bootstrap 95% CIs over anchors for the reviewer-requested headline metrics
        for k in ["ov_std_pa", "ov_std_proj", "cos_std_pa", "meanp_std", "meanp_pa",
                  "flip_std", "flip_pa", "js_std_pa"]:
            r[f"ci_{k}"] = _boot_ci(agg[k])
        rows.append(r)
        print(f"[{ds}] EPV std={r['epv_std']:.4f} proj={r['epv_proj']:.3f} pa={r['epv_pa']:.3f} | "
              f"meanP(cls) std={r['meanp_std']:.3f} proj={r['meanp_proj']:.3f} pa={r['meanp_pa']:.3f} | "
              f"flip std={r['flip_std']:.3f} proj={r['flip_proj']:.3f} pa={r['flip_pa']:.3f} | "
              f"JS(std,valid)={r['js_std_proj']:.3f}/{r['js_std_pa']:.3f}", flush=True)
        print(f"    surrogate cos(std,proj)={r['cos_std_proj']:.3f} cos(std,pa)={r['cos_std_pa']:.3f} "
              f"cos(proj,pa)={r['cos_proj_pa']:.3f} | top10-overlap(std,pa)={r['ov_std_pa']:.3f} | "
              f"UDP imp-mass std={r['imp_std']:.3f} proj={r['imp_proj']:.3f} pa={r['imp_pa']:.3f} "
              f"(n_udp={r['n_udp_anchors']})", flush=True)
    outp = RESULTS / "downstream_consequence.json"
    existing = json.loads(outp.read_text()) if outp.exists() else []
    existing = [e for e in existing if e["dataset"] not in {r["dataset"] for r in rows}]
    outp.write_text(json.dumps(existing + rows, indent=2))
    print("DOWNSTREAM_CONSEQUENCE_DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
