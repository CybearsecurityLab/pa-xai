"""W1: planted-signal ground-truth validation (pre-registered, falsifiable).

Question: on models NATURALLY trained on real flows relabeled by a KNOWN sparse
rule S, do PA attributions recover S better than standard attributions?

Falsification: if standard recovers S with recall >= PA (overlapping across seeds)
on the naturally-trained models, "PA is the more-correct measurement" is falsified
and the paper's thesis retreats to validity/process evidence only.

Anti-rigging controls (frozen in docs/METRIC_VALIDATION_PREREG.md, W1):
  * S chosen with low pairwise correlation; a mix of protocol-gated flag features
    and continuous stats; weights log-spaced; ~5% label noise.
  * Models trained naturally on (X, y*), so off-manifold behavior is learned, not
    imposed.
  * Sanity gates: test accuracy near ceiling; permuting S collapses accuracy.
  * Control: logistic regression (no on/off-manifold divergence) -> predict Std~=PA.
  * The PA machinery is NEVER used to synthesize the data (real flows, planted
    labels only).
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from _results_root import results_root

import numpy as np
from dataclasses import replace
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load_config                       # noqa: E402
from data_loader import load_dataset, DatasetBundle  # noqa: E402
from models import train_dnn, train_rf, train_xgb, DNNWrapper, RFWrapper  # noqa: E402
from main import _make_explain_fn                     # noqa: E402
from pa_explainers import pa_make_explain_fn          # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("planted_gt")

RESULTS = results_root()
FLAG_HINTS = ("flag", "syn", "ack", "psh", "rst", "urg", "fin", "cwe", "ece")
CONT_HINTS = ("length", "iat", "bytes", "duration", "packets", "mean", "std")


def choose_S(X_train, feature_names, seed, k=8, max_intra=0.5, max_proxy=0.5):
    """Pick k features that are (a) low pairwise |corr| WITHIN S and (b) proxy-free
    (low max |corr| with EVERY other feature), per the pre-reg's off-S guard.

    Returns (S indices, proxy_profile dict of feature->max off-S |corr|).  The
    proxy guard is what makes 'attributions belong on S' a valid ground truth:
    without it a chosen feature can have a near-duplicate elsewhere and the model
    (and PA's duplicate-tying enforcer) can route importance onto the proxy.
    """
    rng = np.random.RandomState(seed)
    names = [n.lower() for n in feature_names]
    var = X_train.var(axis=0)
    valid = [i for i in range(len(names)) if var[i] > 1e-6]
    C = np.abs(np.nan_to_num(np.corrcoef(X_train[:, valid], rowvar=False)))
    np.fill_diagonal(C, 0.0)
    max_off = C.max(axis=1)  # proxy strength per valid feature (index into `valid`)

    flags = [j for j, i in enumerate(valid) if any(h in names[i] for h in FLAG_HINTS)]
    conts = [j for j, i in enumerate(valid)
             if any(h in names[i] for h in CONT_HINTS) and j not in flags]

    def by_proxy(pool):
        rng.shuffle(pool)                       # random tie-break
        return sorted(pool, key=lambda j: max_off[j])  # most proxy-free first

    flags, conts = by_proxy(flags), by_proxy(conts)
    order, fi, ci = [], 0, 0
    while fi < len(flags) or ci < len(conts):   # interleave flag / continuous
        if fi < len(flags):
            order.append(flags[fi]); fi += 1
        if ci < len(conts):
            order.append(conts[ci]); ci += 1

    chosen = []
    for j in order:
        if max_off[j] > max_proxy:                       # proxy guard (off-S)
            continue
        if all(C[j, c] <= max_intra for c in chosen):    # intra-S guard
            chosen.append(j)
        if len(chosen) == k:
            break
    if len(chosen) < k:
        # Fill from the most proxy-free remaining, but the proxy guard still holds.
        # It used to be dropped here, which admitted features correlated up to 0.59
        # with something outside S and quietly voided the property that makes this a
        # ground truth: importance can route onto the near-duplicate instead, and a
        # method that ties duplicates is penalised for it. A smaller S is a weaker
        # experiment; a leaky S is a wrong one.
        for j in sorted(range(len(valid)), key=lambda j: max_off[j]):
            if j in chosen or max_off[j] > max_proxy:
                continue
            if all(C[j, c] <= max_intra for c in chosen):
                chosen.append(j)
            if len(chosen) == k:
                break
        if len(chosen) < k:
            logger.warning(
                "[seed %s] only %d of %d features clear the proxy guard "
                "(max|r| <= %.2f); planting the smaller set rather than relaxing it",
                seed, len(chosen), k, max_proxy)
    S = [valid[j] for j in chosen]
    proxy_profile = {feature_names[valid[j]]: round(float(max_off[j]), 3) for j in chosen}
    return S, proxy_profile


def make_planted_bundle(base: DatasetBundle, S, w, seed, noise=0.05):
    """Relabel every split with y* = 1[sigmoid(X_S @ w) > tau] + label noise."""
    rng = np.random.RandomState(seed)
    tau = np.median(base.X_train[:, S] @ w)

    def label(X):
        z = X[:, S] @ w
        y = (1.0 / (1.0 + np.exp(-(z - tau))) > 0.5).astype(int)
        flip = rng.random(len(y)) < noise
        y[flip] = 1 - y[flip]
        return y

    le = LabelEncoder().fit(np.array([0, 1]))
    return DatasetBundle(
        X_train=base.X_train, X_val=base.X_val, X_test=base.X_test,
        y_train=label(base.X_train), y_val=label(base.X_val), y_test=label(base.X_test),
        feature_names=base.feature_names, label_encoder=le, scaler=base.scaler,
        dataset_name=base.dataset_name, num_classes=2,
    )


def recovery_metrics(mean_imp, S, w, sigma_S):
    """Top-|S| precision/recall of S + Spearman of |imp| vs the true per-feature
    influence |w_j * sigma_j| within S (pre-reg: influence scales with spread
    because z = w . x and features are min-max scaled to different spreads)."""
    k = len(S)
    top = set(np.argsort(mean_imp)[::-1][:k].tolist())
    hit = len(top & set(S))
    prec = hit / k
    rec = hit / k  # |top|==|S| so precision==recall; report both for clarity
    imp_S = mean_imp[S]
    target = np.abs(w) * np.asarray(sigma_S)
    if np.std(imp_S) > 0 and np.std(target) > 0:
        rho = stats.spearmanr(imp_S, target).correlation
    else:
        rho = float("nan")
    return {"precision_at_S": prec, "recall_at_S": rec, "spearman_impVSw": float(rho)}


def sanity(wrapper, X_test, y_test, S):
    """Test accuracy + accuracy after permuting S columns (should collapse)."""
    acc = accuracy_score(y_test, np.argmax(wrapper.predict_proba(X_test), axis=1))
    rng = np.random.RandomState(0)
    Xp = X_test.copy()
    perm = rng.permutation(len(Xp))
    Xp[:, S] = Xp[perm][:, S]
    acc_permS = accuracy_score(y_test, np.argmax(wrapper.predict_proba(Xp), axis=1))
    return {"test_acc": float(acc), "test_acc_permuted_S": float(acc_permS)}


def explain_recovery(maker, method, model_type, dnn_model, wrapper, bundle,
                     device, expl_cfg, rf_model, X_explain, S, w, sigma_S):
    fn = maker(method, model_type, dnn_model, wrapper, bundle, device, expl_cfg, rf_model=rf_model)
    attrs = np.asarray(fn(X_explain))
    if attrs.ndim == 1:
        attrs = attrs.reshape(len(X_explain), -1)
    mean_imp = np.mean(np.abs(attrs), axis=0)
    return recovery_metrics(mean_imp, S, w, sigma_S)


def run_seed(base, cfg, device, seed, n_explain=500):
    S, proxy_profile = choose_S(base.X_train, base.feature_names, seed)
    sigma_S = base.X_train[:, S].std(axis=0)
    rng = np.random.RandomState(seed)
    mags = np.logspace(0, -1.6, num=len(S))          # log-spaced |w|
    signs = rng.choice([-1.0, 1.0], size=len(S))
    w = mags * signs
    logger.info(f"[seed {seed}] S={S} names={[base.feature_names[i] for i in S]}")
    logger.info(f"[seed {seed}] |w|={np.round(np.abs(w),3).tolist()}")
    logger.info(f"[seed {seed}] off-S proxy profile (max|corr| per S feat): {proxy_profile}")

    bundle = make_planted_bundle(base, S, w, seed)
    logger.info(f"[seed {seed}] planted class balance train={np.bincount(bundle.y_train).tolist()}")

    # A smaller batch than the main pipeline's: this experiment trains a fresh model
    # per seed on a shared box, and an 8192-row batch needs ~2GB of activations that
    # are not always there. The batch is identical for both regimes, which is what
    # the paired comparison requires.
    dnn_cfg = replace(cfg.dnn, batch_size=1024)
    dnn_model, dnn_wrapper, _ = train_dnn(bundle, dnn_cfg, device)
    rf_model, rf_wrapper, _ = train_rf(bundle, cfg.rf)
    # XGBoost was the one tree family the inventory left empty. An empty cell in a
    # seven-cell design is a gap whether or not it is disclosed, so it is filled.
    # On CPU: the planted bundle is 1.8M rows and the GPU is shared, so a CUDA
    # allocation failure here would drop the cell rather than slow it down.
    xgb_cfg = replace(cfg.xgb, device="cpu")
    xgb_model, xgb_wrapper, _ = train_xgb(bundle, xgb_cfg)

    san_dnn = sanity(dnn_wrapper, bundle.X_test, bundle.y_test, S)
    san_rf = sanity(rf_wrapper, bundle.X_test, bundle.y_test, S)
    san_xgb = sanity(xgb_wrapper, bundle.X_test, bundle.y_test, S)
    logger.info(f"[seed {seed}] DNN sanity {san_dnn} | RF sanity {san_rf}")

    idx = rng.choice(len(bundle.X_test), size=min(n_explain, len(bundle.X_test)), replace=False)
    Xe = bundle.X_test[idx]

    rows = []
    plan = [
        ("DNN", dnn_model, dnn_wrapper, None, ["SHAP", "LIME", "IG", "DeepLIFT"]),
        ("RF", None, rf_wrapper, rf_model, ["SHAP", "LIME"]),
        ("XGB", None, xgb_wrapper, xgb_model, ["SHAP", "LIME"]),
    ]
    for model_type, dmodel, wrap, rfm, methods in plan:
        for method in methods:
            rec = {"seed": seed, "model": model_type, "method": method}
            for mode, maker in (("std", _make_explain_fn), ("pa", pa_make_explain_fn)):
                try:
                    r = explain_recovery(maker, method, model_type, dmodel, wrap, bundle,
                                         device, cfg.explainer, rfm, Xe, S, w, sigma_S)
                    for k, v in r.items():
                        rec[f"{mode}__{k}"] = v
                except Exception as e:
                    logger.error(f"[seed {seed}] {mode} {model_type}/{method} FAILED: {type(e).__name__}: {e}")
                    for k in ("precision_at_S", "recall_at_S", "spearman_impVSw"):
                        rec[f"{mode}__{k}"] = float("nan")
            logger.info(f"[seed {seed}] {model_type}/{method}: "
                        f"std_rec={rec.get('std__recall_at_S')} pa_rec={rec.get('pa__recall_at_S')}")
            rows.append(rec)

    # Control: logistic regression (no on/off-manifold divergence -> Std ~= PA)
    lr = LogisticRegression(max_iter=200, n_jobs=-1).fit(bundle.X_train, bundle.y_train)
    class LRWrap:
        def __init__(self, m): self.m = m
        def predict_proba(self, X): return self.m.predict_proba(X)
        def predict(self, X): return self.m.predict(X)
    lrw = LRWrap(lr)
    ctrl = {"seed": seed, "model": "LogReg", "method": "LIME"}
    for mode, maker in (("std", _make_explain_fn), ("pa", pa_make_explain_fn)):
        try:
            r = explain_recovery(maker, "LIME", "RF", None, lrw, bundle,
                                 device, cfg.explainer, lr, Xe, S, w, sigma_S)
            for k, v in r.items():
                ctrl[f"{mode}__{k}"] = v
        except Exception as e:
            logger.error(f"[seed {seed}] control {mode} FAILED: {type(e).__name__}: {e}")
    rows.append(ctrl)

    # Enforce the sanity gate as a per-model validity flag (M5c): a model's
    # S-recovery is only adjudicating if the model DEMONSTRABLY relies on S,
    # i.e. accuracy is near the noise ceiling AND permuting S collapses it.
    def gate(san):
        return bool(san["test_acc"] > 0.85 and (san["test_acc"] - san["test_acc_permuted_S"]) > 0.30)
    san_lr = sanity(lrw, bundle.X_test, bundle.y_test, S)
    valid_by_model = {"DNN": gate(san_dnn), "RF": gate(san_rf), "XGB": gate(san_xgb),
                      "LogReg": gate(san_lr)}
    logger.info(f"[seed {seed}] gate valid_by_model={valid_by_model} "
                f"(DNN {san_dnn['test_acc']:.3f}->{san_dnn['test_acc_permuted_S']:.3f}, "
                f"RF {san_rf['test_acc']:.3f}->{san_rf['test_acc_permuted_S']:.3f})")
    for r in rows:
        r["model_valid"] = valid_by_model.get(r["model"], False)
        r["sanity_dnn"] = san_dnn
        r["sanity_rf"] = san_rf
        r["sanity_xgb"] = san_xgb
        r["sanity_lr"] = san_lr
        r["proxy_profile"] = proxy_profile
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cic-ids-2017")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_dataset(args.dataset, cfg.data)

    all_rows = []
    for seed in args.seeds:
        all_rows.extend(run_seed(base, cfg, device, seed))

    out = RESULTS / f"planted_ground_truth_{args.dataset}.json"
    out.write_text(json.dumps(all_rows, indent=2))
    logger.info(f"wrote {len(all_rows)} rows -> {out}")

    # Aggregate verdict per method. Publish ALL cells (governing rule), but only
    # GATE-VALID cells (paired std+pa, both non-NaN, model relies on S) count
    # toward the falsification tally. Uses recall AND the Spearman metric.
    import statistics as st
    print("\n===== PLANTED-SIGNAL RECOVERY (mean over seeds; recall@|S| and Spearman) =====")
    print(f"{'model/method':16} {'valid':>5} {'std_rec':>7} {'pa_rec':>7} {'d_rec':>7} {'std_rho':>7} {'pa_rho':>7}")
    bykey = {}
    for r in all_rows:
        bykey.setdefault((r["model"], r["method"]), []).append(r)
    falsify_votes = 0; total = 0; control_pa_wins = 0; control_n = 0
    for (m, me), rs in bykey.items():
        paired = [x for x in rs
                  if x.get("std__recall_at_S") == x.get("std__recall_at_S")
                  and x.get("pa__recall_at_S") == x.get("pa__recall_at_S")]
        if not paired:
            continue
        n_valid = sum(1 for x in paired if x.get("model_valid"))
        sm = st.mean([x["std__recall_at_S"] for x in paired])
        pm = st.mean([x["pa__recall_at_S"] for x in paired])
        srho = st.mean([x["std__spearman_impVSw"] for x in paired
                        if x.get("std__spearman_impVSw") == x.get("std__spearman_impVSw")] or [float('nan')])
        prho = st.mean([x["pa__spearman_impVSw"] for x in paired
                        if x.get("pa__spearman_impVSw") == x.get("pa__spearman_impVSw")] or [float('nan')])
        gate_str = f"{n_valid}/{len(paired)}"
        # only gate-valid, non-control cells adjudicate
        valid_paired = [x for x in paired if x.get("model_valid")]
        if m != "LogReg" and valid_paired:
            total += 1
            if st.mean([x["std__recall_at_S"] for x in valid_paired]) >= \
               st.mean([x["pa__recall_at_S"] for x in valid_paired]):
                falsify_votes += 1
        if m == "LogReg":
            control_n += 1
            if pm > sm:
                control_pa_wins += 1
        print(f"{m+'/'+me:16} {gate_str:>5} {sm:7.3f} {pm:7.3f} {pm-sm:+7.3f} {srho:7.3f} {prho:7.3f}"
              f"{'  <-- CONTROL' if m=='LogReg' else ''}")
    print(f"\nGate-valid falsification tally (models that rely on S, STD>=PA recall): {falsify_votes}/{total}")
    if total:
        print("Thesis(2) 'PA more accurate' SUPPORTED"
              if falsify_votes < total / 2 else
              "Thesis(2) 'PA more accurate' NOT supported -> retreat to validity/process evidence (pre-reg line 61)")
    print(f"Control check (LogReg PA>Std, expect ~none): {control_pa_wins}/{control_n} "
          f"{'(clean)' if control_pa_wins == 0 else '(PA-favorable bias flag!)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
