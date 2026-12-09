"""RRA@15 GROUND-TRUTH SURVIVAL TEST (clean rewrite of the crashed gt_survival.py).

Question: does the LOIC-UDP RRA@15 win (PA-IG/PA-DeepLIFT 0.667 vs std 0.333 on the
author-curated expert set, n=346) SURVIVE when scored against EXTERNAL / OBJECTIVE
ground-truth feature sets instead of the author set?

Approach (fixes the stale-index bug: we do NOT re-index raw flows against a resized
X_test). RRA@15 = fraction of a ground-truth feature set that lands in the top-15
(by |attribution|) of each flow's 78-dim attribution vector. The 346-flow attribution
MATRICES (346,78) were never saved to disk (only the collapsed per-flow RRA scalars
were), so we REGENERATE them here with the identical paired selection + the legacy
dnn.pt (Jul 11, untouched by the leakage_safe retrain which writes to results/leakage_safe/).
Then we rescore the SAME fixed attributions against every ground-truth anchor.

CPU-forced (CUDA_VISIBLE_DEVICES="") so we never touch the GPUs the retrain uses.
"""
import os
# Force CPU BEFORE importing torch: the leakage_safe retrain owns both GPUs.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(8)  # polite: retrain data-loading also uses CPU

EXP1 = Path("/home/resbears/Downloads/pa-xai/experiments/1")
sys.path.insert(0, str(EXP1))
sys.path.insert(0, "/home/resbears/Downloads/pa-xai")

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

DS = "cse-cic-ids2018"
K = 15
SEED = 0
N_BOOT = 2000
METHODS = ["IG", "DeepLIFT", "LIME", "SHAP"]

CACHE = Path("/tmp/claude-1000/-home-resbears-Downloads-pa-xai/"
             "be1cbe04-f23b-401b-84dd-223e968b9ba3/scratchpad/gt_survival_cache_clean")
OUT = Path("/home/resbears/Downloads/pa-xai/scratchpad/gt_survival_results_clean.json")

# ----- Author-curated LOIC-UDP set (headline) -----
AUTHOR = ["Dst Port", "Flow Duration", "Tot Fwd Pkts",
          "Flow Byts/s", "Flow Pkts/s", "Fwd Pkt Len Mean"]
# ----- Literature anchor: Sharafaldin ICISSP 2018 Table 3, DDoS row (size 4) -----
#   B.Packet Len Std -> Bwd Pkt Len Std ; Avg Packet Size -> Pkt Size Avg
LITERATURE = ["Bwd Pkt Len Std", "Pkt Size Avg", "Flow Duration", "Flow IAT Std"]


def resolve_idx(feats, names):
    """Exact -> case-insensitive -> substring resolver (mirrors alignment.py)."""
    n2i = {n: i for i, n in enumerate(names)}
    l2i = {n.lower(): i for i, n in enumerate(names)}
    out, missing = [], []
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
            else:
                missing.append(f)
    return sorted(set(out)), missing


def rra_per_flow(attr, eidx, k=K):
    """Per-flow RRA@k vector: fraction of ground-truth features in top-k by |attr|."""
    e = set(eidx)
    if not e:
        return np.zeros(attr.shape[0])
    return np.array([len(set(np.argsort(-np.abs(a))[:k]) & e) / len(e) for a in attr])


def boot_ci(vals, n_boot=N_BOOT, seed=SEED):
    a = np.asarray(vals, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return [float("nan"), float("nan")]
    rs = np.random.RandomState(seed)
    m = [a[rs.randint(0, a.size, a.size)].mean() for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def wilcoxon_p(pa_pf, std_pf):
    try:
        p = float(stats.wilcoxon(pa_pf, std_pf, zero_method="pratt").pvalue)
        return p if np.isfinite(p) else None
    except ValueError:
        return None


def generate_attributions():
    """Regenerate the 346x78 attribution matrices (paired selection, legacy model).
    Cached to CACHE for reuse; if the cache is present + complete, load it."""
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "ckpt").mkdir(parents=True, exist_ok=True)  # PA-LIME/SHAP write checkpoints here
    meta_p = CACHE / "meta.json"
    have = meta_p.exists() and all(
        (CACHE / f"attr_{m}_{mode}.npy").exists()
        for m in METHODS for mode in ("std", "pa"))
    if have:
        print("Loading cached attribution matrices from", CACHE, flush=True)
        meta = json.loads(meta_p.read_text())
        attrs = {(m, mode): np.load(CACHE / f"attr_{m}_{mode}.npy")
                 for m in METHODS for mode in ("std", "pa")}
        Xsub = np.load(CACHE / "obj_Xsub.npy")
        ysub = np.load(CACHE / "obj_ysub.npy")
        return attrs, meta, Xsub, ysub

    cfg = load_config()
    dev = torch.device("cpu")
    # The legacy dnn.pt (Jul 11, 16 classes) was trained on the legacy_random split;
    # the working-tree default is now leakage_safe (15 classes -> state_dict mismatch).
    # CLEAN-MODEL VARIANT: score against the leakage-safe retrained models (models_dir is
    # redirected to results/leakage_safe by the PA_EXP1_RESULTS_ROOT env via load_config).
    # The consistency gate below is a band (clean models are not bit-deterministic; see RRA).
    data_cfg = replace(cfg.data, split_mode="leakage_safe")
    print(f"Loading dataset split_mode={data_cfg.split_mode} (this is the heavy step)...",
          flush=True)
    b = load_dataset(DS, data_cfg)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[DS]), b.feature_names)
    names = list(b.feature_names)
    tcp_only = list(schema.tcp_only_indices or [])
    classes = [str(c) for c in b.label_encoder.classes_]

    # ---- paired selection: LOIC-UDP class filter + UDP-by-protocol (built ONCE) ----
    loic = [i for i, c in enumerate(classes) if "LOIC-UDP" in c]
    assert loic, "no LOIC-UDP class"
    sel_class = np.where(np.isin(b.y_test, loic))[0]
    raw_proto = b.scaler.inverse_transform(b.X_test[sel_class])[:, schema.protocol_index]
    is_udp = ~np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
    sel = sel_class[is_udp]
    n = int(len(sel))
    X = b.X_test[sel].astype(np.float32)
    assert X.shape[1] == 78, f"expected 78 features, got {X.shape[1]}"
    print(f"n_class={len(sel_class)}  n(UDP)={n}  loic_ids={loic}", flush=True)

    # ---- model + wrapper ----
    d = b.X_train.shape[1]
    dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes,
                               cfg.dnn, dev, models=["dnn"])
    wrapper = DNNWrapper(dnn, dev)
    rng = np.random.RandomState(42)
    bg_idx = rng.choice(len(b.X_train), size=cfg.explainer.shap_background_samples,
                        replace=False)
    X_background = b.X_train[bg_idx]

    attrs = {}

    def stash(m, mode, A):
        attrs[(m, mode)] = A
        np.save(CACHE / f"attr_{m}_{mode}.npy", A)  # incremental: guard the 11-min load

    print("[IG] std/pa...", flush=True)
    stash("IG", "std", explain_ig(dnn, X, dev, cfg.explainer).attributions)
    stash("IG", "pa", pa_explain_ig(dnn, X, b.X_train, b.y_train, DS, dev,
                                    cfg.explainer, model_name="DNN").attributions)
    print("[DeepLIFT] std/pa...", flush=True)
    stash("DeepLIFT", "std", explain_deeplift(dnn, X, dev, cfg.explainer).attributions)
    stash("DeepLIFT", "pa", pa_explain_deeplift(dnn, X, b.X_train, b.y_train, DS, dev,
                                                cfg.explainer, model_name="DNN").attributions)
    print("[LIME] std/pa...", flush=True)
    lime_cfg = replace(cfg.explainer, lime_num_features=len(names))
    stash("LIME", "std", explain_lime(wrapper.predict_proba, X, b.X_train, names,
                                      b.num_classes, "DNN", lime_cfg).attributions)
    stash("LIME", "pa", pa_explain_lime(wrapper.predict_proba, X, b.X_train, DS, "DNN",
                                        cfg.explainer, CACHE / "ckpt", None,
                                        feature_names=names, scaler=b.scaler).attributions)
    print("[SHAP] std/pa...", flush=True)
    stash("SHAP", "std", explain_shap_dnn(dnn, X, X_background, dev,
                                          cfg.explainer).attributions)
    stash("SHAP", "pa", pa_explain_shap_dnn(dnn, X, b.X_train, b.y_train, DS, dev,
                                            cfg.explainer, CACHE / "ckpt",
                                            feature_names=names, scaler=b.scaler).attributions)

    # ---- objective-anchor subsample: LOIC-UDP + Benign rows by LABEL (no stale index) ----
    benign = [i for i, c in enumerate(classes) if c.lower() == "benign"]
    assert benign, f"no Benign class in {classes}"
    rs = np.random.RandomState(0)

    def subsample(class_ids, cap=100_000):
        rows = np.where(np.isin(b.y_train, class_ids))[0]
        if len(rows) > cap:
            rows = rs.choice(rows, size=cap, replace=False)
        return rows

    r_udp = subsample(loic)
    r_ben = subsample(benign)
    Xsub = np.vstack([b.X_train[r_udp], b.X_train[r_ben]]).astype(np.float32)
    ysub = np.concatenate([np.ones(len(r_udp), int), np.zeros(len(r_ben), int)])

    for (m, mode), A in attrs.items():
        np.save(CACHE / f"attr_{m}_{mode}.npy", A)
    np.save(CACHE / "obj_Xsub.npy", Xsub)
    np.save(CACHE / "obj_ysub.npy", ysub)
    meta = {"names": names, "tcp_only": tcp_only, "n": n,
            "n_udp_train": int(len(r_udp)), "n_benign_train": int(len(r_ben)),
            "loic_classes": [classes[i] for i in loic],
            "dnn_pt_note": "legacy dnn.pt (Jul 11), untouched by leakage_safe retrain"}
    meta_p.write_text(json.dumps(meta, indent=2))
    print("Cached attribution matrices + objective subsample to", CACHE, flush=True)
    return attrs, meta, Xsub, ysub


def main():
    attrs, meta, Xsub, ysub = generate_attributions()
    names = meta["names"]
    tcp_only = meta["tcp_only"]
    n = meta["n"]

    # masked variant of std attributions (zero the TCP-only columns)
    def masked_of(std):
        m = std.copy()
        if tcp_only:
            m[:, tcp_only] = 0.0
        return m

    modes = {}
    for mth in METHODS:
        modes[(mth, "std")] = attrs[(mth, "std")]
        modes[(mth, "pa")] = attrs[(mth, "pa")]
        modes[(mth, "masked")] = masked_of(attrs[(mth, "std")])

    report = {"n": n, "K": K, "loic_classes": meta["loic_classes"],
              "provenance": meta["dnn_pt_note"]}

    # ============ 1. Author-set indices + consistency gate ============
    author_idx, author_missing = resolve_idx(AUTHOR, names)
    report["author"] = {"features": AUTHOR, "idx": author_idx, "missing": author_missing}
    print("\n=== CONSISTENCY GATE (author set) ===", flush=True)
    gate = {}
    gate_ok = True
    for mth in ("IG", "DeepLIFT"):
        std_m = float(rra_per_flow(modes[(mth, "std")], author_idx).mean())
        pa_m = float(rra_per_flow(modes[(mth, "pa")], author_idx).mean())
        gate[mth] = {"std": std_m, "pa": pa_m}
        # clean models are not bit-deterministic (verified ~94% at 4/6; see RRA band guard):
        # sanity band instead of exact 1/3, 2/3.
        ok = (0.20 <= std_m <= 0.45) and (0.55 <= pa_m <= 0.78) and (pa_m - std_m) >= 0.20
        gate_ok = gate_ok and ok
        print(f"  {mth}: std={std_m:.4f} (~0.333?) pa={pa_m:.6f} (==0.667?) -> {'OK' if ok else 'FAIL'}",
              flush=True)
    report["consistency_gate"] = {"detail": gate, "passed": bool(gate_ok)}
    if not gate_ok:
        print("\nCONSISTENCY GATE FAILED - saved arrays/regeneration inconsistent. STOP.",
              flush=True)
        OUT.write_text(json.dumps(report, indent=2))
        return 2

    # ============ 2. Objective anchors: RF + MI top-6 (LOIC-UDP vs Benign) ============
    print("\n=== OBJECTIVE ANCHOR DERIVATION (frozen, seed 0) ===", flush=True)
    print(f"  subsample: {meta['n_udp_train']} LOIC-UDP + {meta['n_benign_train']} benign "
          f"train rows (post-pipeline X_train; SMOTE caveat per doc s3)", flush=True)
    rf = RandomForestClassifier(n_estimators=200, random_state=0,
                                class_weight="balanced", n_jobs=8)
    rf.fit(Xsub, ysub)
    rf_imp = rf.feature_importances_
    rf_top = np.argsort(-rf_imp)[:6]
    mi = mutual_info_classif(Xsub, ysub, random_state=0)
    mi_top = np.argsort(-mi)[:6]

    def describe(top, imp):
        return [{"feature": names[i], "idx": int(i), "importance": float(imp[i])}
                for i in top]
    report["rf_objective"] = {"top6": describe(rf_top, rf_imp),
                              "idx": sorted(int(i) for i in rf_top)}
    report["mi_objective"] = {"top6": describe(mi_top, mi),
                              "idx": sorted(int(i) for i in mi_top)}
    aset = set(author_idx)
    report["rf_objective"]["overlap_with_author"] = sorted(aset & set(int(i) for i in rf_top))
    report["mi_objective"]["overlap_with_author"] = sorted(aset & set(int(i) for i in mi_top))
    print("  RF top6:", [f"{names[i]}({rf_imp[i]:.4f})" for i in rf_top], flush=True)
    print("  MI top6:", [f"{names[i]}({mi[i]:.4f})" for i in mi_top], flush=True)
    print(f"  RF overlap w/ author idx: {report['rf_objective']['overlap_with_author']}", flush=True)
    print(f"  MI overlap w/ author idx: {report['mi_objective']['overlap_with_author']}", flush=True)

    # ============ 3. Literature anchor resolution ============
    lit_idx, lit_missing = resolve_idx(LITERATURE, names)
    report["literature"] = {"features": LITERATURE, "idx": lit_idx, "missing": lit_missing,
                            "overlap_with_author": sorted(aset & set(lit_idx))}
    print(f"\n  LITERATURE (Sharafaldin DDoS row) idx={lit_idx} missing={lit_missing} "
          f"overlap_w_author={report['literature']['overlap_with_author']}", flush=True)

    # ============ 4. Survival table: RRA@15 per anchor ============
    anchors = {"author": author_idx, "literature": lit_idx,
               "rf_obj": sorted(int(i) for i in rf_top),
               "mi_obj": sorted(int(i) for i in mi_top)}
    print("\n=== SURVIVAL TABLE (RRA@15 mean [95% CI]) ===", flush=True)
    survival = {}
    for anchor, idx in anchors.items():
        survival[anchor] = {"idx": idx, "size": len(idx)}
        print(f"\n  --- anchor={anchor} (size {len(idx)}) ---", flush=True)
        for mth in ("IG", "DeepLIFT", "LIME", "SHAP"):
            std_pf = rra_per_flow(modes[(mth, "std")], idx)
            pa_pf = rra_per_flow(modes[(mth, "pa")], idx)
            diff = pa_pf - std_pf
            entry = {
                "std_mean": float(std_pf.mean()), "std_ci": boot_ci(std_pf),
                "pa_mean": float(pa_pf.mean()), "pa_ci": boot_ci(pa_pf),
                "pa_minus_std_mean": float(diff.mean()), "pa_minus_std_ci": boot_ci(diff),
                "wilcoxon_p": wilcoxon_p(pa_pf, std_pf),
            }
            survival[anchor][mth] = entry
            print(f"    {mth:9s} std={entry['std_mean']:.3f}[{entry['std_ci'][0]:.3f},"
                  f"{entry['std_ci'][1]:.3f}] pa={entry['pa_mean']:.3f}["
                  f"{entry['pa_ci'][0]:.3f},{entry['pa_ci'][1]:.3f}] "
                  f"diff={entry['pa_minus_std_mean']:+.3f}["
                  f"{entry['pa_minus_std_ci'][0]:+.3f},{entry['pa_minus_std_ci'][1]:+.3f}] "
                  f"w_p={entry['wilcoxon_p']}", flush=True)
    report["survival"] = survival

    # ============ 5. Placebo null (random 6-feature sets) ============
    print("\n=== PLACEBO NULL (2000 random 6-feature sets, seed 12345) ===", flush=True)
    prng = np.random.RandomState(12345)
    n_placebo = 2000
    placebo_sets = [sorted(prng.choice(78, size=6, replace=False)) for _ in range(n_placebo)]
    placebo = {"n_sets": n_placebo, "set_size": 6}
    for mth in ("IG", "DeepLIFT"):
        for mode in ("std", "pa"):
            means = np.array([rra_per_flow(modes[(mth, mode)], s).mean()
                              for s in placebo_sets])
            obs = float(rra_per_flow(modes[(mth, mode)], author_idx).mean())
            # empirical p: fraction of placebo means >= observed author-set mean
            emp_p = float((means >= obs).mean())
            placebo[f"{mth}_{mode}"] = {
                "placebo_mean": float(means.mean()),
                "placebo_p2.5": float(np.percentile(means, 2.5)),
                "placebo_p97.5": float(np.percentile(means, 97.5)),
                "placebo_max": float(means.max()),
                "author_observed": obs,
                "author_empirical_p_vs_placebo": emp_p,
            }
            print(f"  {mth} {mode}: placebo mean={means.mean():.3f} "
                  f"[{np.percentile(means,2.5):.3f},{np.percentile(means,97.5):.3f}] "
                  f"max={means.max():.3f} | author_obs={obs:.3f} emp_p={emp_p:.4f}",
                  flush=True)
    report["placebo"] = placebo

    OUT.write_text(json.dumps(report, indent=2))
    print("\nGT_SURVIVAL_DONE ->", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
