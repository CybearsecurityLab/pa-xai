"""Reviewer #4 significance experiment: on protocol-mismatched (UDP) attack flows
with expert ground truth, does removing impossible attribution mass move the
explanation TOWARD expert-relevant features, and does protocol-aware generation
do so BEYOND a trivial post-hoc mask?

CSE-CIC-IDS2018 has a UDP DDoS attack ("DDoS attack-LOIC-UDP") whose expert
feature set (Dst Port, Flow Duration, Tot Fwd Pkts, Flow Byts/s, Flow Pkts/s,
Fwd Pkt Len Mean) is protocol-agnostic, so on these UDP flows the TCP-only
features are pure distractors. We compare RRA@15 (fraction of expert features in
the explainer's top-15 attributions) for three regimes, using the attributions
already computed for exp3:
  std    : standard attribution
  masked : standard attribution with TCP-only (protocol-impossible) features
           zeroed and renormalized (the trivial baseline)
  pa     : protocol-aware attribution
If PA > masked on RRA, the soundness correction buys expert-alignment a mask
cannot; if PA ~= masked, the impossible-mass removal is the whole story.
"""
import json, sys
from pathlib import Path
from _results_root import results_root, exp3_results_root, assert_exp3_split_matches
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import load_config
from data_loader import load_dataset
from pa_xai import get_schema
from pa_xai.core.alignment import align_schema
from pa_xai.core.schemas import _is_tcp
from pa_explainers import DATASET_SCHEMA_MAP

# LOIC-UDP expert ground truth, verbatim from experiments/3/alignment.py
# (EXPERT_GROUND_TRUTH_CSE_CIC_IDS2018["DDoS attack-LOIC-UDP"]).
LOIC_UDP_EXPERT = ["Dst Port", "Flow Duration", "Tot Fwd Pkts",
                   "Flow Byts/s", "Flow Pkts/s", "Fwd Pkt Len Mean"]


def _resolve_feature_indices(expert_features, feature_names):
    """Map expert feature names to column indices (exact, then case-insensitive,
    then substring) mirroring experiments/3/alignment.py's resolver."""
    name_to_idx = {n: i for i, n in enumerate(feature_names)}
    lower_to_idx = {n.lower(): i for i, n in enumerate(feature_names)}
    out = []
    for ef in expert_features:
        if ef in name_to_idx:
            out.append(name_to_idx[ef]); continue
        if ef.lower() in lower_to_idx:
            out.append(lower_to_idx[ef.lower()]); continue
        hit = next((i for i, n in enumerate(feature_names)
                    if ef.lower() in n.lower() or n.lower() in ef.lower()), None)
        if hit is not None:
            out.append(hit)
    return sorted(set(out))

DS = "cse-cic-ids2018"
# F2: route the exp3 attribution source through the env (leakage_safe-aware). Unset ->
# byte-identical legacy path "experiments/3/results/cse-cic-ids2018".
EXP3_ROOT = exp3_results_root()
EXP3 = EXP3_ROOT / DS
UDP_ATTACKS = ["DDoS attack-LOIC-UDP", "DDOS attack-LOIC-UDP"]
K = 15


def rra_recall(attr_rows, expert_idx, k=K):
    """Fraction of expert features appearing in the top-k by |attribution|."""
    if not expert_idx:
        return float("nan")
    e = set(expert_idx); out = []
    for a in attr_rows:
        top = set(np.argsort(-np.abs(a))[:k])
        out.append(len(top & e) / len(e))
    return float(np.mean(out))


def load_attr(regime, key):
    p = EXP3 / "explanations" / regime / f"{key}_attributions.npy"
    return np.load(p) if p.exists() else None


def main():
    cfg = load_config()
    b = load_dataset(DS, cfg.data)
    # F2 guard: RRA reads exp3 explain_indices/labels + attributions; refuse to run unless the
    # exp3 source was generated under the SAME split as this bundle (else index misalignment).
    assert_exp3_split_matches(EXP3_ROOT, DS, b.split_info.get("split_mode"))
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[DS]), b.feature_names)
    enc = schema.protocol_encoding; pidx = schema.protocol_index
    tcp_only = schema.tcp_only_indices or []
    names = list(b.feature_names)
    classes = [str(c) for c in b.label_encoder.classes_]

    idx = np.load(EXP3 / "explanations" / "normal" / "explain_indices.npy")
    el = np.load(EXP3 / "explain_labels.npy", allow_pickle=True)
    # map LOIC-UDP class ids
    udp_attack_ids = [i for i, c in enumerate(classes) if c in UDP_ATTACKS]
    print(f"classes={classes}", flush=True)
    print(f"LOIC-UDP class ids={udp_attack_ids} "
          f"({[classes[i] for i in udp_attack_ids]})", flush=True)
    sel = np.isin(el, udp_attack_ids)
    # confirm these flows are UDP by protocol
    raw_proto = b.scaler.inverse_transform(b.X_test[idx])[:, pidx]
    is_udp = ~np.array([_is_tcp(float(p), enc) for p in raw_proto])
    sel_udp = sel & is_udp
    print(f"LOIC-UDP explained flows={int(sel.sum())}, of which UDP-by-protocol={int(sel_udp.sum())}", flush=True)
    if sel_udp.sum() == 0:
        print("NO_UDP_ATTACK_FLOWS"); return 0

    # expert indices for LOIC-UDP
    expert_feats = LOIC_UDP_EXPERT
    expert_idx = _resolve_feature_indices(expert_feats, names)
    print(f"expert features={expert_feats} -> indices={expert_idx} "
          f"(resolved {len(expert_idx)}/{len(expert_feats)})", flush=True)

    methods = [("LIME", "DNN_LIME", "DNN_PA-LIME"),
               ("IG", "DNN_IG", "DNN_PA-IG"),
               ("DeepLIFT", "DNN_DeepLIFT", "DNN_PA-DeepLIFT"),
               ("SHAP", "DNN_SHAP", "DNN_PA-SHAP")]
    rows = []
    for mname, std_key, pa_key in methods:
        std = load_attr("normal", std_key); pa = load_attr("protocol-aware", pa_key)
        if std is None or pa is None:
            print(f"  {mname}: attributions missing (std={std is not None} pa={pa is not None})", flush=True)
            continue
        std_u = std[sel_udp]; pa_u = pa[sel_udp]
        masked = std_u.copy()
        if tcp_only:
            masked[:, tcp_only] = 0.0
        r = {"method": mname, "n_udp_attack": int(sel_udp.sum()),
             "rra_std": rra_recall(std_u, expert_idx),
             "rra_masked": rra_recall(masked, expert_idx),
             "rra_pa": rra_recall(pa_u, expert_idx)}
        rows.append(r)
        print(f"  [{mname}] n={r['n_udp_attack']} RRA@15 std={r['rra_std']:.3f} "
              f"masked={r['rra_masked']:.3f} pa={r['rra_pa']:.3f} "
              f"(pa-masked={r['rra_pa']-r['rra_masked']:+.3f})", flush=True)
    out = {"dataset": DS, "attack": "DDoS attack-LOIC-UDP", "k": K,
           "expert_features": expert_feats, "expert_idx": expert_idx, "results": rows}
    (results_root() / "rra_udp.json").write_text(json.dumps(out, indent=2))
    print("RRA_UDP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
