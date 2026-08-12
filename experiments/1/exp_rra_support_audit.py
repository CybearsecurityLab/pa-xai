"""Empirical audit of the RRA@15 LOIC-UDP result: per-arm support sizes, zero-set
comparison, RRA@k sensitivity, and RRA on the common protocol-possible support.

Mirrors exp_rra_udp_expanded.py selection/arms EXACTLY (std IG, masked=std with
tcp_only zeroed, PA-IG). Read-only w.r.t. results; writes one JSON to scratchpad.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/home/resbears/Downloads/pa-xai")
sys.path.insert(0, str(REPO / "experiments" / "1"))
sys.path.insert(0, str(REPO))

from config import load_config
from data_loader import load_dataset
from models import load_models
from pa_xai import get_schema
from pa_xai.core.alignment import align_schema, tcp_label_value_for
from pa_xai.core.schemas import _is_tcp, TCP_PROTOCOL_INT, UDP_PROTOCOL_INT, ICMP_PROTOCOL_INT
from pa_xai.core.constraints import impossible_indices_for
from explainers import explain_ig
from pa_explainers import pa_explain_ig, DATASET_SCHEMA_MAP

DS = "cse-cic-ids2018"
EXPERT = ["Dst Port", "Flow Duration", "Tot Fwd Pkts",
          "Flow Byts/s", "Flow Pkts/s", "Fwd Pkt Len Mean"]
SCRATCH = Path("/tmp/claude-1000/-home-resbears-Downloads-pa-xai/82bfb1a9-9438-4f51-ab15-9dc2a7953851/scratchpad")
LS = REPO / "experiments" / "1" / "results" / "leakage_safe"


def resolve_idx(feats, names):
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


def rra_per_flow(attr, eidx, k):
    e = set(eidx)
    return np.array([len(set(np.argsort(-np.abs(a))[:k]) & e) / len(e) for a in attr])


def dist(v):
    v = np.asarray(v, dtype=float)
    return {"min": float(v.min()), "p25": float(np.percentile(v, 25)),
            "median": float(np.median(v)), "p75": float(np.percentile(v, 75)),
            "max": float(v.max()), "mean": float(v.mean())}


def main():
    cfg = load_config()
    dev = torch.device("cpu")
    print("loading dataset (slow)...", flush=True)
    b = load_dataset(DS, cfg.data)
    print("split_mode:", b.split_info.get("split_mode"), flush=True)
    assert b.split_info.get("split_mode") == "leakage_safe"

    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[DS]), b.feature_names)
    names = list(b.feature_names)
    tcp_only = sorted(schema.tcp_only_indices or [])
    classes = [str(c) for c in b.label_encoder.classes_]

    loic = [i for i, c in enumerate(classes) if "LOIC-UDP" in c]
    sel_class = np.where(np.isin(b.y_test, loic))[0]
    raw_proto = b.scaler.inverse_transform(b.X_test[sel_class])[:, schema.protocol_index]
    is_udp = ~np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
    sel = sel_class[is_udp]
    stored_sel = np.load(LS / "perunit" / "rra_udp_flow_testidx.npy")
    print("n =", len(sel), "matches stored testidx:", bool(np.array_equal(np.sort(sel), np.sort(stored_sel))), flush=True)
    assert np.array_equal(np.sort(sel), np.sort(stored_sel)), "selection mismatch vs stored run"
    # keep the stored order (script saved sel as produced; ours is the same construction)
    assert np.array_equal(sel, stored_sel), "order mismatch"

    X = b.X_test[sel].astype(np.float32)
    eidx = resolve_idx(EXPERT, names)
    print("expert idx:", eidx, flush=True)
    assert eidx == [0, 2, 3, 9, 15, 16]

    # per-flow protocol-impossible set from the single source of truth
    tlv = tcp_label_value_for(schema)
    tcp_lab = TCP_PROTOCOL_INT if tlv is None else tlv
    raw_p_sel = b.scaler.inverse_transform(X)[:, schema.protocol_index]
    imp_sets = [impossible_indices_for(schema, float(p), schema.protocol_encoding,
                                       tcp_label_value=tcp_lab)
                for p in raw_p_sel]
    imp_sizes = np.array([len(s) for s in imp_sets])
    all_same_imp = all(np.array_equal(imp_sets[0], s) for s in imp_sets)
    print("impossible-set sizes:", dist(imp_sizes), "all identical:", all_same_imp, flush=True)
    imp0 = set(imp_sets[0].tolist())
    print("impossible set (flow 0):", sorted(imp0), flush=True)
    print("tcp_only:", tcp_only, flush=True)

    # ---- models + attributions ----
    d = b.X_train.shape[1]
    dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes,
                               cfg.dnn, dev, models=["dnn"],
                               expected_split_mode=b.split_info.get("split_mode"))
    print("[IG] std...", flush=True)
    A_std = explain_ig(dnn, X, dev, cfg.explainer).attributions
    print("[IG] pa...", flush=True)
    A_pa = pa_explain_ig(dnn, X, b.X_train, b.y_train, DS, dev, cfg.explainer,
                         model_name="DNN").attributions
    A_masked = A_std.copy()
    A_masked[:, tcp_only] = 0.0

    np.save(SCRATCH / "audit_A_std.npy", A_std)
    np.save(SCRATCH / "audit_A_pa.npy", A_pa)

    arms = {"std": A_std, "masked": A_masked, "pa": A_pa}
    out = {"n": int(len(sel)), "expert_idx": eidx, "tcp_only": tcp_only,
           "impossible_set_flow_common": sorted(imp0),
           "impossible_set_size": dist(imp_sizes),
           "impossible_all_identical": bool(all_same_imp)}

    # 0) reproduce paper RRA@15 + compare to stored per-flow arrays
    rep = {}
    for name, A in arms.items():
        pf = rra_per_flow(A, eidx, 15)
        stored = np.load(LS / "perunit" / f"rra_udp_perflow_IG_{name}.npy")
        rep[name] = {"mean_recomputed": float(pf.mean()),
                     "mean_stored": float(stored.mean()),
                     "max_abs_perflow_diff": float(np.max(np.abs(pf - stored)))}
        print("reproduce", name, rep[name], flush=True)
    out["reproduction_rra15"] = rep

    # 1) per-arm nonzero support sizes at several tolerances
    supp = {}
    for name, A in arms.items():
        supp[name] = {}
        for tol_name, tol in (("exact_zero", 0.0), ("1e-12", 1e-12), ("1e-6", 1e-6)):
            sz = (np.abs(A) > tol).sum(axis=1)
            supp[name][tol_name] = dist(sz)
        print("support", name, supp[name]["1e-12"], flush=True)
    out["nonzero_support"] = supp

    # 2) zero-set comparison masked vs pa (per flow, tol 1e-12)
    zm = np.abs(A_masked) <= 1e-12
    zp = np.abs(A_pa) <= 1e-12
    sym = (zm ^ zp).sum(axis=1)
    only_m = (zm & ~zp).sum(axis=1)
    only_p = (~zm & zp).sum(axis=1)
    out["zero_sets"] = {
        "masked_zero_size": dist(zm.sum(axis=1)),
        "pa_zero_size": dist(zp.sum(axis=1)),
        "symmetric_difference": dist(sym),
        "zero_in_masked_only": dist(only_m),
        "zero_in_pa_only": dist(only_p),
    }
    print("zero-set symdiff:", out["zero_sets"]["symmetric_difference"], flush=True)
    # which features are zero in PA but not masked, aggregated
    pa_only_counts = (~zm & zp).sum(axis=0)
    top = np.argsort(-pa_only_counts)[:25]
    out["features_zero_in_pa_not_masked_top"] = [
        {"idx": int(j), "name": names[j], "n_flows": int(pa_only_counts[j])}
        for j in top if pa_only_counts[j] > 0]

    # top-15 overlap between masked and pa per flow (reviewer's ">=14/15" claim)
    ov = []
    for am, ap in zip(A_masked, A_pa):
        tm = set(np.argsort(-np.abs(am))[:15])
        tp = set(np.argsort(-np.abs(ap))[:15])
        ov.append(len(tm & tp))
    out["top15_overlap_masked_vs_pa"] = dist(np.array(ov))
    print("top15 overlap masked-vs-pa:", out["top15_overlap_masked_vs_pa"], flush=True)

    # 3) RRA@k sensitivity
    sens = {}
    for k in (6, 8, 10, 15):
        sens[k] = {name: float(rra_per_flow(A, eidx, k).mean()) for name, A in arms.items()}
        print(f"RRA@{k}:", sens[k], flush=True)
    out["rra_at_k"] = sens

    # 4) RRA on the common protocol-possible support (zero the impossible set in ALL arms)
    imp_arr = np.array(sorted(imp0), dtype=int)
    sens_poss = {}
    for k in (6, 8, 10, 15):
        row = {}
        for name, A in arms.items():
            Ar = A.copy()
            Ar[:, imp_arr] = 0.0
            row[name] = float(rra_per_flow(Ar, eidx, k).mean())
        sens_poss[k] = row
        print(f"RRA@{k} (possible-only):", row, flush=True)
    out["rra_at_k_protocol_possible_support"] = sens_poss

    # extra diagnostics: magnitude concentration for std IG on tcp_only features
    mass_tcp_std = np.abs(A_std[:, tcp_only]).sum(axis=1) / np.abs(A_std).sum(axis=1)
    out["std_absmass_on_tcponly"] = dist(mass_tcp_std)
    # how many tcp_only features appear in std top-15
    n_tcp_in_top15 = []
    tset = set(tcp_only)
    for a in A_std:
        n_tcp_in_top15.append(len(set(np.argsort(-np.abs(a))[:15]) & tset))
    out["std_n_tcponly_in_top15"] = dist(np.array(n_tcp_in_top15))

    (SCRATCH / "rra_support_audit.json").write_text(json.dumps(out, indent=2))
    print("AUDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
