"""RRA@15 LOIC-UDP expansion: n=1 -> all 346 LOIC-UDP UDP-attack flows, ALL FOUR
methods (LIME, IG, DeepLIFT, SHAP), PAIRED (same flows) across {std, masked, pa}.

Implements docs/RRA_EXPANSION_PLAN.md. The paper's RRA@15 headline currently rests
on a single flow from the exp3 5000-sample subset; this script computes PER-FLOW
RRA@15 for DNN x {LIME, IG, DeepLIFT, SHAP} x {standard, masked, protocol-aware} on
the full census of 346 cse-cic-ids2018 LOIC-UDP flows, so we get a real distribution
(bootstrap 95% CI + paired Wilcoxon) reported PER METHOD -- never pooled.

Pairing guarantee: X (and sel) is built ONCE (class filter + UDP-by-protocol filter)
and passed to every explainer, std and PA. Per-method re-selection is a bug.

Outputs (all NEW files -- append-never-overwrite house rule):
  results/perunit/rra_udp_flow_testidx.npy        (n,)  X_test indices (provenance)
  results/perunit/rra_udp_perflow_<M>_<mode>.npy  (n,)  12 arrays: M in {LIME,IG,
      DeepLIFT,SHAP}, mode in {std,masked,pa}
  results/rra_udp_expanded.json                   per-method summary + consistency guard

Prints RRA_UDP_EXPANDED_DONE on success.
"""
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from _results_root import results_root, exp3_results_root, assert_exp3_split_matches

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import load_config
from data_loader import load_dataset
from models import load_models, DNNWrapper
from pa_xai import get_schema
from pa_xai.core.alignment import align_schema
from pa_xai.core.schemas import _is_tcp
from explainers import explain_ig, explain_deeplift, explain_lime, explain_shap_dnn
from pa_explainers import (
    pa_explain_ig, pa_explain_deeplift, pa_explain_lime, pa_explain_shap_dnn,
    DATASET_SCHEMA_MAP,
)
from scipy import stats

DS = "cse-cic-ids2018"
LOIC_UDP_EXPERT = ["Dst Port", "Flow Duration", "Tot Fwd Pkts",
                   "Flow Byts/s", "Flow Pkts/s", "Fwd Pkt Len Mean"]
K = 15
SEED = 0
N_BOOT = 2000
METHODS = ["LIME", "IG", "DeepLIFT", "SHAP"]
MODES = ["std", "masked", "pa"]

RESULTS = results_root(Path(__file__).resolve().parent / "results")
PERUNIT = RESULTS / "perunit"
CKPT = RESULTS / "rra_udp_expanded_ckpt"
# F2: route the exp3 attribution source through the env (leakage_safe-aware). Unset ->
# byte-identical legacy absolute path .../experiments/3/results/cse-cic-ids2018.
EXP3_ROOT = exp3_results_root(Path(__file__).resolve().parents[1] / "3" / "results")
EXP3 = EXP3_ROOT / DS


def resolve_idx(feats, names):
    """Exact -> case-insensitive -> substring resolver (mirrors gen/ref/alignment)."""
    n2i = {n: i for i, n in enumerate(names)}
    l2i = {n.lower(): i for i, n in enumerate(names)}
    out = []
    for f in feats:
        if f in n2i:
            out.append(n2i[f])
        elif f.lower() in l2i:
            out.append(l2i[f.lower()])
        else:
            h = next((i for i, n in enumerate(names)
                      if f.lower() in n.lower() or n.lower() in f.lower()), None)
            if h is not None:
                out.append(h)
    return sorted(set(out))


def rra_per_flow(attr, eidx, k=K):
    """Per-flow RRA@k vector (fraction of expert features in top-k by |attribution|)."""
    e = set(eidx)
    return np.array([len(set(np.argsort(-np.abs(a))[:k]) & e) / len(e) for a in attr])


def boot_ci(vals, n_boot=N_BOOT, seed=SEED):
    a = np.asarray(vals, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return [float("nan"), float("nan")]
    rs = np.random.RandomState(seed)
    m = [a[rs.randint(0, a.size, a.size)].mean() for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cuda_preflight():
    """Probe CUDA. NVML is broken on this box (driver/library mismatch); a NEW
    process may fail CUDA context init even when is_available() reports True.
    Actually allocate + run a tiny op; fall back to CPU on RuntimeError."""
    if not torch.cuda.is_available():
        print("CUDA preflight: torch.cuda.is_available()=False -> CPU", flush=True)
        return torch.device("cpu")
    try:
        t = torch.zeros(2, device="cuda")
        _ = (t + 1).sum().item()
        torch.cuda.synchronize()
        print("CUDA preflight: OK -> cuda", flush=True)
        return torch.device("cuda")
    except RuntimeError as e:
        print(f"CUDA preflight: init failed ({e}) -> CPU fallback (n=346 is cheap)",
              flush=True)
        return torch.device("cpu")


def main():
    PERUNIT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    dev = cuda_preflight()
    b = load_dataset(DS, cfg.data)
    # F2 guard: refuse to run RRA unless the exp3 attribution source was generated under the
    # SAME split as this bundle (else explain_indices are index-misaligned with X_test).
    assert_exp3_split_matches(EXP3_ROOT, DS, b.split_info.get("split_mode"))
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[DS]), b.feature_names)
    names = list(b.feature_names)
    tcp_only = schema.tcp_only_indices or []
    classes = [str(c) for c in b.label_encoder.classes_]

    # ---- Selection built ONCE (pairing guarantee): class filter + UDP-by-protocol ----
    loic = [i for i, c in enumerate(classes) if "LOIC-UDP" in c]
    if not loic:
        print("NO_LOIC_UDP_CLASS_FOUND", flush=True)
        return 1
    print(f"LOIC-UDP class ids={loic} ({[classes[i] for i in loic]})", flush=True)
    sel_class = np.where(np.isin(b.y_test, loic))[0]
    n_class = int(len(sel_class))
    raw_proto = b.scaler.inverse_transform(b.X_test[sel_class])[:, schema.protocol_index]
    is_udp = ~np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
    sel = sel_class[is_udp]
    n = int(len(sel))
    print(f"n_class={n_class}  n_class_and_udp={n}", flush=True)
    if n == 0:
        print("EMPTY_SELECTION_AFTER_UDP_FILTER", flush=True)
        return 1

    X = b.X_test[sel].astype(np.float32)  # ONE array, built ONCE
    np.save(PERUNIT / "rra_udp_flow_testidx.npy", sel)

    assert X.shape[1] == 78, f"expected 78 features, got {X.shape[1]}"
    eidx = resolve_idx(LOIC_UDP_EXPERT, names)
    print(f"expert idx={eidx} (resolved {len(eidx)}/{len(LOIC_UDP_EXPERT)})", flush=True)
    if len(eidx) != len(LOIC_UDP_EXPERT):
        print("EXPERT_FEATURE_RESOLUTION_INCOMPLETE", flush=True)
        return 1

    # ---- Model + wrapper ----
    d = b.X_train.shape[1]
    dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes,
                               cfg.dnn, dev, models=["dnn"], expected_split_mode=b.split_info.get("split_mode"))
    wrapper = DNNWrapper(dnn, dev)

    # SHAP background: mirror generate_all_explanations (RandomState(42), n=shap_background_samples)
    rng = np.random.RandomState(42)
    bg_idx = rng.choice(len(b.X_train), size=cfg.explainer.shap_background_samples,
                        replace=False)
    X_background = b.X_train[bg_idx]

    # ---- Attribution generation: std + PA for all 4 methods (sequential) ----
    # RRA_LIME_ONLY=1 refreshes ONLY the LIME per-flow arrays (Fix 1: std-LIME
    # RRA@15 was a zero-tie artifact from lime_num_features=10). IG/DeepLIFT/SHAP
    # per-flow arrays are then loaded byte-identical from disk (never recomputed
    # or rewritten) since the consistency guard already validated them.
    lime_only = os.environ.get("RRA_LIME_ONLY") == "1"
    ig_only = os.environ.get("RRA_IG_ONLY") == "1"
    if lime_only and ig_only:
        raise SystemExit("Set only one of RRA_LIME_ONLY / RRA_IG_ONLY, not both")
    if lime_only:
        print("RRA_LIME_ONLY=1: refreshing LIME only; IG/DeepLIFT/SHAP loaded from disk",
              flush=True)
    if ig_only:
        # RRA_IG_ONLY=1 re-certifies ONLY the IG per-flow arrays after the global
        # ig_n_steps 50->200 regen. LIME (stochastic), DeepLIFT and SHAP per-flow
        # arrays are loaded byte-identical from disk (never redrawn/rewritten).
        # masked-IG is recomputed from the fresh 200-step std-IG below.
        print("RRA_IG_ONLY=1: refreshing IG only; LIME/DeepLIFT/SHAP loaded from disk",
              flush=True)

    attrs = {}  # (method, "std"|"pa") -> (n, 78)

    # IG: (re)generated unless this is the LIME-only refresh.
    if not lime_only:
        print("[IG] std...", flush=True)
        attrs[("IG", "std")] = explain_ig(dnn, X, dev, cfg.explainer).attributions
        print("[IG] pa...", flush=True)
        attrs[("IG", "pa")] = pa_explain_ig(
            dnn, X, b.X_train, b.y_train, DS, dev, cfg.explainer, model_name="DNN").attributions

    # DeepLIFT: only in a full run (skipped in both targeted refreshes).
    if not lime_only and not ig_only:
        print("[DeepLIFT] std...", flush=True)
        attrs[("DeepLIFT", "std")] = explain_deeplift(dnn, X, dev, cfg.explainer).attributions
        print("[DeepLIFT] pa...", flush=True)
        attrs[("DeepLIFT", "pa")] = pa_explain_deeplift(
            dnn, X, b.X_train, b.y_train, DS, dev, cfg.explainer, model_name="DNN").attributions

    # std-LIME must rank enough nonzero features that RRA@15's top-15 contains no
    # tie-broken zeros -> run with num_features = all features (78). Local config
    # copy only; the shared config.py default (lime_num_features=10, used by the
    # paper's main LIME everywhere else) is NOT mutated. PA-LIME fits a full
    # surrogate (no num_features cap; already 60-66 nonzeros), so it is unaffected.
    # LIME: stochastic -> only (re)generated in a full run or the LIME-only
    # refresh; NEVER redrawn in the IG-only re-certification.
    if not ig_only:
        # LIME is stochastic, so BOTH arms are seed averages, not one draw. The
        # averaging happens on the per-flow scores below, never on the attributions:
        # averaging attribution vectors first would build a consensus explanation no
        # run produced and would score better than any of them.
        # The certified artifact for this arm records the seed count it averaged
        # over; regenerating at a different count reproduces the divergence this
        # rerun exists to remove. Override to match the artifact being reproduced.
        n_seeds = int(os.environ.get("RRA_LIME_SEEDS")
                      or getattr(cfg.explainer, "lime_n_seeds", 5) or 5)
        lime_cfg = replace(cfg.explainer, lime_num_features=len(names))
        std_seeds, pa_seeds = [], []
        for k in range(n_seeds):
            print(f"[LIME] std seed {k + 1}/{n_seeds} "
                  f"(num_features={lime_cfg.lime_num_features}, all features)", flush=True)
            std_seeds.append(explain_lime(
                wrapper.predict_proba, X, b.X_train, names, b.num_classes, "DNN",
                replace(lime_cfg, lime_seed=k)).attributions)
            print(f"[LIME] pa seed {k + 1}/{n_seeds}...", flush=True)
            pa_seeds.append(pa_explain_lime(
                wrapper.predict_proba, X, b.X_train, DS, "DNN",
                replace(cfg.explainer, lime_seed=k), CKPT, None,
                feature_names=names, scaler=b.scaler).attributions)
        attrs[("LIME", "std")] = std_seeds
        attrs[("LIME", "pa")] = pa_seeds

    if not lime_only and not ig_only:
        print("[SHAP] std...", flush=True)
        attrs[("SHAP", "std")] = explain_shap_dnn(
            dnn, X, X_background, dev, cfg.explainer).attributions
        print("[SHAP] pa...", flush=True)
        attrs[("SHAP", "pa")] = pa_explain_shap_dnn(
            dnn, X, b.X_train, b.y_train, DS, dev, cfg.explainer, CKPT,
            feature_names=names, scaler=b.scaler).attributions

    # ---- Per-flow RRA for each method x {std, masked, pa}; save 12 arrays ----
    perflow = {}  # (method, mode) -> (n,)
    for m in METHODS:
        refresh = (
            (not lime_only and not ig_only)       # full run: recompute all
            or (lime_only and m == "LIME")        # LIME-only: recompute LIME
            or (ig_only and m == "IG")            # IG-only: recompute IG (+ masked)
        )
        if not refresh:
            # Load existing per-flow arrays byte-identical; do NOT recompute/rewrite.
            for mode in MODES:
                perflow[(m, mode)] = np.load(PERUNIT / f"rra_udp_perflow_{m}_{mode}.npy")
            continue
        std_list = attrs[(m, "std")]
        pa_list = attrs[(m, "pa")]
        if not isinstance(std_list, list):
            std_list, pa_list = [std_list], [pa_list]
        per_mode = {mode: [] for mode in MODES}
        for std, pa in zip(std_list, pa_list):
            masked = std.copy()
            if tcp_only:
                masked[:, tcp_only] = 0.0
            for mode, arr in (("std", std), ("masked", masked), ("pa", pa)):
                per_mode[mode].append(rra_per_flow(arr, eidx))
        for mode in MODES:
            # Per-seed scores, then the mean: one number per flow, averaged over seeds.
            pf = np.mean(np.vstack(per_mode[mode]), axis=0)
            perflow[(m, mode)] = pf
            np.save(PERUNIT / f"rra_udp_perflow_{m}_{mode}.npy", pf)
            if len(per_mode[mode]) > 1:
                np.save(PERUNIT / f"rra_udp_perseed_{m}_{mode}.npy",
                        np.vstack(per_mode[mode]))

    # ---- Consistency guard (regression check vs the n=1 result) ----
    guard = {"masking_is_noop": bool(len(tcp_only) == 0)}
    # aggregate hard check: IG & DeepLIFT are deterministic; PA mean must be exactly 2/3
    hard_fail = False
    # On the contaminated models IG/DeepLIFT were perfectly deterministic (std=1/3, pa=2/3
    # on every LOIC-UDP flow). Leakage-safe models rank features slightly differently, so a
    # small tail deviates (verified: ~94% of flows still at the modal 4/6). The guard checks
    # a sanity band plus a substantial PA gain: a real pairing/selection bug collapses pa
    # toward std or lands far outside the band, whereas benign clean-model variation stays
    # in-band. Bit-exact determinism is reported (modal_frac) but no longer required.
    for m in ("IG", "DeepLIFT"):
        pa_pf = perflow[(m, "pa")]
        std_pf = perflow[(m, "std")]
        pa_mean = float(pa_pf.mean())
        std_mean = float(std_pf.mean())
        modal_frac = float(np.bincount(np.round(pa_pf * 6).astype(int)).max()) / len(pa_pf)
        guard[f"{m}_std_mean"] = std_mean
        guard[f"{m}_pa_mean"] = pa_mean
        guard[f"{m}_pa_modal_frac"] = modal_frac
        in_band = (0.55 <= pa_mean <= 0.78) and (0.20 <= std_mean <= 0.45) \
            and (pa_mean - std_mean) >= 0.20
        guard[f"{m}_pa_in_band"] = in_band
        print(f"CONSISTENCY [{m}] std_mean={std_mean:.4f} pa_mean={pa_mean:.6f} "
              f"modal_frac={modal_frac:.3f} (in-band? {in_band})", flush=True)
        if not in_band:
            hard_fail = True

    # overlap-flow recovery from the exp3 5000-sample subset (§5)
    try:
        idx3 = np.load(EXP3 / "explanations" / "normal" / "explain_indices.npy")
        el3 = np.load(EXP3 / "explain_labels.npy", allow_pickle=True)
        udp_ids = [i for i, c in enumerate(classes) if "LOIC-UDP" in c]
        m3 = np.isin(el3, udp_ids)
        rp3 = b.scaler.inverse_transform(b.X_test[idx3])[:, schema.protocol_index]
        u3 = ~np.array([_is_tcp(float(p), schema.protocol_encoding) for p in rp3])
        overlap_testidx = idx3[m3 & u3]
        guard["overlap_n"] = int(len(overlap_testidx))
        for ti in overlap_testidx:
            pos = np.where(sel == ti)[0]
            if len(pos) == 0:
                continue
            j = int(pos[0])
            ov = {"test_idx": int(ti)}
            for m in METHODS:
                ov[f"{m}_std"] = float(perflow[(m, "std")][j])
                ov[f"{m}_pa"] = float(perflow[(m, "pa")][j])
            guard.setdefault("overlap_flows", []).append(ov)
            print(f"OVERLAP flow test_idx={ti} pos={j}: "
                  + " ".join(f"{m}(std={ov[f'{m}_std']:.3f},pa={ov[f'{m}_pa']:.3f})"
                             for m in METHODS), flush=True)
            # hard check on the overlap flow for the deterministic methods
            for m in ("IG", "DeepLIFT"):
                if abs(ov[f"{m}_pa"] - 2.0 / 3.0) > 1e-6 or abs(ov[f"{m}_std"] - 1.0 / 3.0) > 1e-6:
                    # clean models are no longer bit-deterministic on every flow; report but
                    # do not hard-fail (the aggregate band check above is the real guard).
                    print(f"OVERLAP NOTE [{m}]: std={ov[f'{m}_std']} pa={ov[f'{m}_pa']} "
                          f"(off exact 1/3, 2/3 on clean models)", flush=True)
    except FileNotFoundError as e:
        guard["overlap_note"] = f"exp3 overlap files absent ({e}); aggregate guard used"
        print(f"OVERLAP: exp3 files absent ({e}); relying on aggregate guard", flush=True)

    # ---- Per-method summary with bootstrap CIs + paired diff + Wilcoxon ----
    results = {}
    for m in METHODS:
        entry = {"n": n}
        for mode in MODES:
            pf = perflow[(m, mode)]
            lo, hi = boot_ci(pf)
            entry[mode] = {"mean": float(pf.mean()), "ci_low": lo, "ci_high": hi,
                           "sd": float(pf.std())}
        std_pf = perflow[(m, "std")]
        pa_pf = perflow[(m, "pa")]
        diff = pa_pf - std_pf
        dlo, dhi = boot_ci(diff)
        # paired Wilcoxon std-vs-PA; pratt handles the many tied/zero diffs
        try:
            wp = float(stats.wilcoxon(pa_pf, std_pf, zero_method="pratt").pvalue)
            # pratt returns nan (NOT a ValueError) on all-zero diffs, e.g. SHAP
            # std==pa; a bare NaN literal is invalid strict JSON -> write null.
            if not np.isfinite(wp):
                wp = None
        except ValueError:
            wp = None  # all diffs zero (degenerate) -> undefined, not a crash
        entry["pa_minus_std"] = {"mean": float(diff.mean()), "ci_low": dlo,
                                 "ci_high": dhi, "wilcoxon_p": wp}
        results[m] = entry
        cistr = lambda d: f"{d['mean']:.3f} [{d['ci_low']:.3f},{d['ci_high']:.3f}]"
        print(f"  [{m}] std={cistr(entry['std'])}  masked={cistr(entry['masked'])}  "
              f"pa={cistr(entry['pa'])}  diff={entry['pa_minus_std']['mean']:+.3f} "
              f"[{dlo:+.3f},{dhi:+.3f}]  wilcoxon_p={wp}", flush=True)

    out = {
        "dataset": DS, "attack": "DDoS attack-LOIC-UDP", "k": K, "seed": SEED,
        "n_class": n_class, "n": n, "device": str(dev),
        "expert_features": LOIC_UDP_EXPERT, "expert_idx": eidx,
        "tcp_only_indices": list(tcp_only),
        "results": results, "consistency_guard": guard,
        "non_iid_caveat": ("346 flows from one DDoS session/capture; session metadata "
                           "dropped in preprocessing so a clustered bootstrap is "
                           "impossible. CIs describe within-sample variability."),
    }
    (RESULTS / "rra_udp_expanded.json").write_text(json.dumps(out, indent=2))

    if hard_fail:
        print("CONSISTENCY_GUARD_FAIL: IG/DeepLIFT pa/std outside the sanity band or PA "
              "gain < 0.2 -- indicates a pairing/selection bug. Results saved for "
              "inspection but NOT trustworthy.", flush=True)
        return 2

    print("RRA_UDP_EXPANDED_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
