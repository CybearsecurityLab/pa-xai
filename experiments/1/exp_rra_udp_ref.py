"""Reviewer #5 Major 1+2: is the LOIC-UDP RRA benefit (a) statistically robust and
(b) specific to the protocol-matched reference, or does ANY realizable reference
achieve it?

On the 346 DDoS-LOIC-UDP flows we compute RRA@15 (recall of the 6 protocol-agnostic
expert features in the top-15) PER FLOW, with 2000-resample bootstrap 95% CIs, for
IG under four references plus PA-DeepLIFT:
  std     : zero baseline (standard IG)
  masked  : std with TCP-only features zeroed (trivial baseline)
  validbase: a single REAL benign flow as baseline (any realizable reference)
  eg      : expected gradients, mean IG over 25 real benign-flow baselines
  pa_ig   : protocol-matched decision-boundary reference (PA-IG)
  pa_dl   : PA-DeepLIFT
If validbase/eg already reach PA's RRA, the benefit is "any realizable reference",
not the protocol-matched construction (honest reframe). If only PA reaches it, the
protocol-matched reference specifically matters.
Also reports a leave-one-expert-feature-out robustness range for the PA gain.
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
from models import load_models
from pa_xai import get_schema
from pa_xai.core.alignment import align_schema
from explainers import explain_ig, explain_deeplift
from pa_explainers import pa_explain_ig, pa_explain_deeplift, DATASET_SCHEMA_MAP

DS = "cse-cic-ids2018"
EXPERT = ["Dst Port", "Flow Duration", "Tot Fwd Pkts", "Flow Byts/s", "Flow Pkts/s", "Fwd Pkt Len Mean"]
K = 15
SEED = 0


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


def rra_per_flow(attr, eidx, k=K):
    e = set(eidx)
    return np.array([len(set(np.argsort(-np.abs(a))[:k]) & e) / len(e) for a in attr])


def boot_ci(vals, n_boot=2000, seed=SEED):
    a = np.asarray(vals); rs = np.random.RandomState(seed)
    m = [a[rs.randint(0, len(a), len(a))].mean() for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def captum_ig_fixedbase(model, X, baseline, dev, n_steps=50):
    from captum.attr import IntegratedGradients
    from explainers import SoftmaxModel
    m = SoftmaxModel(model.module if isinstance(model, torch.nn.DataParallel) else model).eval()
    ig = IntegratedGradients(m)
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    with torch.no_grad():
        tgt = torch.argmax(m(Xt), dim=1)
    out = np.zeros_like(X)
    bs = 4096
    for i in range(0, len(X), bs):
        xb = Xt[i:i+bs].requires_grad_(True)
        bb = torch.tensor(np.tile(baseline, (len(xb), 1)), dtype=torch.float32, device=dev)
        a = ig.attribute(xb, baselines=bb, target=tgt[i:i+bs], n_steps=n_steps,
                         internal_batch_size=bs).detach().cpu().numpy()
        out[i:i+bs] = a
    return out


def expected_gradients(model, X, benign, dev, n_base=25, n_steps=50, seed=SEED):
    rs = np.random.RandomState(seed)
    idx = rs.choice(len(benign), min(n_base, len(benign)), replace=False)
    acc = np.zeros_like(X)
    for j in idx:
        acc += captum_ig_fixedbase(model, X, benign[j], dev, n_steps=max(10, n_steps // 5))
    return acc / len(idx)


def main():
    cfg = load_config(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b = load_dataset(DS, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[DS]), b.feature_names)
    names = list(b.feature_names); tcp_only = schema.tcp_only_indices or []
    classes = [str(c) for c in b.label_encoder.classes_]
    loic = [i for i, c in enumerate(classes) if "LOIC-UDP" in c]
    sel = np.where(np.isin(b.y_test, loic))[0]
    X = b.X_test[sel].astype(np.float32)
    eidx = resolve_idx(EXPERT, names)
    print(f"LOIC-UDP flows={len(sel)} expert_idx={eidx}", flush=True)
    d = b.X_train.shape[1]
    dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes, cfg.dnn, dev, models=["dnn"], expected_split_mode=b.split_info.get("split_mode"))
    benign = b.X_train[b.y_train == 0].astype(np.float32)

    # attributions under each reference
    std = explain_ig(dnn, X, dev, cfg.explainer).attributions
    masked = std.copy()
    if tcp_only: masked[:, tcp_only] = 0.0
    rs = np.random.RandomState(SEED)
    vb_base = benign[rs.randint(len(benign))]
    validbase = captum_ig_fixedbase(dnn, X, vb_base, dev)
    eg = expected_gradients(dnn, X, benign, dev)
    pa_ig = pa_explain_ig(dnn, X, b.X_train, b.y_train, DS, dev, cfg.explainer, model_name="DNN").attributions
    pa_dl = pa_explain_deeplift(dnn, X, b.X_train, b.y_train, DS, dev, cfg.explainer, model_name="DNN").attributions

    regimes = {"std": std, "masked": masked, "validbase": validbase, "eg": eg, "pa_ig": pa_ig, "pa_dl": pa_dl}
    out = {"dataset": DS, "attack": "DDoS attack-LOIC-UDP", "n": int(len(sel)), "k": K, "regimes": {}}
    for name, attr in regimes.items():
        pf = rra_per_flow(attr, eidx)
        out["regimes"][name] = {"rra_mean": float(pf.mean()), "rra_ci": boot_ci(pf),
                                "rra_std_dev": float(pf.std())}
        print(f"  [{name}] RRA@15 mean={pf.mean():.3f} CI={[round(x,3) for x in boot_ci(pf)]} sd={pf.std():.3f}", flush=True)

    # leave-one-expert-feature-out robustness for the PA-IG gain over std
    loo = []
    for drop in range(len(eidx)):
        e2 = eidx[:drop] + eidx[drop+1:]
        g = rra_per_flow(pa_ig, e2).mean() - rra_per_flow(std, e2).mean()
        loo.append(g)
    out["pa_ig_gain_over_std_loo_range"] = [float(min(loo)), float(max(loo))]
    print(f"  PA-IG gain over std, leave-one-expert-out range: "
          f"{min(loo):+.3f} to {max(loo):+.3f}", flush=True)
    (results_root() / "rra_udp_ref.json").write_text(json.dumps(out, indent=2))
    print("RRA_UDP_REF_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
