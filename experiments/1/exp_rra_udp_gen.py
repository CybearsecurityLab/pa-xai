"""Reviewer #4 significance experiment, WELL-POWERED version.

The saved exp3 explain sample contained only 1 LOIC-UDP flow. CSE-CIC-IDS2018 has
346 LOIC-UDP flows in the test set, so we GENERATE fresh standard and protocol-
aware gradient attributions (IG, DeepLIFT) on all of them and compute RRA@15
(fraction of the LOIC-UDP expert feature set in the top-15 attributions) for:
  std    : standard attribution (zero baseline)
  masked : standard attribution with TCP-only features zeroed (trivial baseline)
  pa     : protocol-aware attribution (protocol-matched reference + valid path)
The LOIC-UDP expert set is protocol-agnostic flow statistics, so on these UDP
flows the TCP-only features are pure distractors. If PA > masked, the soundness
correction buys expert alignment a post-hoc mask cannot.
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
from models import load_models, DNNWrapper
from pa_xai import get_schema
from pa_xai.core.alignment import align_schema
from explainers import explain_ig, explain_deeplift
from pa_explainers import pa_explain_ig, pa_explain_deeplift, DATASET_SCHEMA_MAP

DS = "cse-cic-ids2018"
LOIC_UDP_CLASS = None  # resolved from label encoder
LOIC_UDP_EXPERT = ["Dst Port", "Flow Duration", "Tot Fwd Pkts",
                   "Flow Byts/s", "Flow Pkts/s", "Fwd Pkt Len Mean"]
K = 15


def resolve_idx(feats, names):
    n2i = {n: i for i, n in enumerate(names)}; l2i = {n.lower(): i for i, n in enumerate(names)}
    out = []
    for f in feats:
        if f in n2i: out.append(n2i[f])
        elif f.lower() in l2i: out.append(l2i[f.lower()])
        else:
            h = next((i for i, n in enumerate(names) if f.lower() in n.lower() or n.lower() in f.lower()), None)
            if h is not None: out.append(h)
    return sorted(set(out))


def rra(attr, expert_idx, k=K):
    e = set(expert_idx); return float(np.mean([len(set(np.argsort(-np.abs(a))[:k]) & e) / len(e) for a in attr]))


def main():
    cfg = load_config()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b = load_dataset(DS, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[DS]), b.feature_names)
    names = list(b.feature_names)
    tcp_only = schema.tcp_only_indices or []
    classes = [str(c) for c in b.label_encoder.classes_]
    loic = [i for i, c in enumerate(classes) if "LOIC-UDP" in c]
    print(f"LOIC-UDP class ids={loic} ({[classes[i] for i in loic]})", flush=True)
    sel = np.where(np.isin(b.y_test, loic))[0]
    print(f"LOIC-UDP test flows: {len(sel)}", flush=True)
    X = b.X_test[sel].astype(np.float32)
    expert_idx = resolve_idx(LOIC_UDP_EXPERT, names)
    print(f"expert idx={expert_idx} ({len(expert_idx)}/{len(LOIC_UDP_EXPERT)})", flush=True)

    d = b.X_train.shape[1]
    dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes, cfg.dnn, dev, models=["dnn"], expected_split_mode=b.split_info.get("split_mode"))

    rows = []
    for mname, std_fn, pa_fn in [("IG", explain_ig, pa_explain_ig),
                                 ("DeepLIFT", explain_deeplift, pa_explain_deeplift)]:
        std = std_fn(dnn, X, dev, cfg.explainer).attributions
        pa = pa_fn(dnn, X, b.X_train, b.y_train, DS, dev, cfg.explainer, model_name="DNN").attributions
        masked = std.copy()
        if tcp_only:
            masked[:, tcp_only] = 0.0
        r = {"method": mname, "n": int(len(sel)),
             "rra_std": rra(std, expert_idx), "rra_masked": rra(masked, expert_idx),
             "rra_pa": rra(pa, expert_idx)}
        rows.append(r)
        print(f"  [{mname}] n={r['n']} RRA@15 std={r['rra_std']:.3f} masked={r['rra_masked']:.3f} "
              f"pa={r['rra_pa']:.3f} (pa-masked={r['rra_pa']-r['rra_masked']:+.3f}, "
              f"pa-std={r['rra_pa']-r['rra_std']:+.3f})", flush=True)
    (results_root() / "rra_udp_gen.json").write_text(json.dumps(
        {"dataset": DS, "attack": "DDoS attack-LOIC-UDP", "k": K, "n_flows": int(len(sel)),
         "expert_features": LOIC_UDP_EXPERT, "results": rows}, indent=2))
    print("RRA_UDP_GEN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
