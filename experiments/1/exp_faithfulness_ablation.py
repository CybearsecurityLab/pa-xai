"""Dual-variant, closure-aware faithfulness ablation (the pre-registered 2x2 metric).

For every (dataset, mode in {normal, protocol-aware}, model, method) that has a
saved ``*_attributions.npy``, this recomputes the faithfulness family under TWO
ablation metrics and writes both, so the paper can report the 2x2 grid
{Std, PA attributions} x {standard ablation, protocol-valid ablation}:

  * standard      -- substitute the ablated feature(s) with the GLOBAL column
                     mean, no enforcement.  Reproduces experiments/1/metrics.py.
  * protocol_valid-- substitute with the PROTOCOL-CONDITIONAL empirical mean,
                     then apply ONE ConstraintEnforcer.enforce() pass in RAW
                     physical units (inverse-transform -> enforce -> transform),
                     using ONLY the repair projector (never the PA generator).

Both are closure-aware: the enforcer re-derives cross-feature outputs, so a
single-feature ablation of a derived feature is silently undone.  We therefore
intervene on constraint-closure GROUPS jointly (cross_feature_index_tuples +
duplicate_index_pairs), and correlate closure-summed |attribution| against
closure prob-drop for the per-feature Pearson.

Predict-only over saved attributions; nothing is re-explained.  Results are
MERGED into results/<mode>/<ds>/faithfulness_ablation.json (append-never-
overwrite) and a combined CSV.  Frozen spec: docs/METRIC_VALIDATION_PREREG.md
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from _results_root import results_root

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load_config                       # noqa: E402
from data_loader import load_dataset                 # noqa: E402
from models import load_models, DNNWrapper, RFWrapper, XGBWrapper  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pa_xai.core.schemas import get_schema           # noqa: E402
from pa_xai.core.constraints import ConstraintEnforcer  # noqa: E402
from pa_xai.core.alignment import align_schema, tcp_label_value_for  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP          # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("faith_ablation")

K_VALUES = [5, 10, 15]
MODES = {"normal": "n", "protocol-aware": "p"}
RESULTS = results_root()


def build_closures(schema, n_features):
    """Union-find over cross-feature tuples + duplicate pairs -> list of index groups.

    Every feature not touched by a constraint is its own singleton group.
    """
    parent = list(range(n_features))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # cross_feature_index_tuples entries are (derived_idx, [operand_indices], relation, scale):
    # union the derived feature with its operands so enforce()'s re-derivation cannot
    # silently undo a single-feature ablation within the group.
    for tup in getattr(schema, "cross_feature_index_tuples", []):
        derived_idx, operand_indices = tup[0], tup[1]
        idxs = [int(derived_idx)] + [int(i) for i in operand_indices]
        idxs = [i for i in idxs if 0 <= i < n_features]
        for j in idxs[1:]:
            union(idxs[0], j)
    for a, b in getattr(schema, "duplicate_index_pairs", []):
        if 0 <= a < n_features and 0 <= b < n_features:
            union(a, b)

    groups = {}
    for i in range(n_features):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def protocol_conditional_means(X_train, proto_idx):
    """Return (lookup dict {proto_value: mean_vector}, global_mean).

    Means are in the SAME (scaled) space as X.  proto_idx None -> global only.
    """
    global_mean = X_train.mean(axis=0)
    if proto_idx is None:
        return {}, global_mean
    lookup = {}
    protos = X_train[:, proto_idx]
    for pv in np.unique(protos):
        lookup[float(pv)] = X_train[protos == pv].mean(axis=0)
    return lookup, global_mean


def _substitute(X, members, mode, proto_idx, proto_lookup, global_mean):
    """Return a copy of X with `members` columns replaced by the substitution value."""
    Xm = X.copy()
    if mode == "standard" or proto_idx is None or not proto_lookup:
        Xm[:, members] = global_mean[members]
        return Xm
    # protocol-conditional per-row substitution
    protos = X[:, proto_idx]
    for pv in np.unique(protos):
        rows = protos == pv
        sub = proto_lookup.get(float(pv), global_mean)
        Xm[np.ix_(rows, members)] = sub[members]
    return Xm


def _enforce_valid(Xm, scaler, enforcer, encoding, tcp_label, proto_idx):
    """Inverse-transform -> enforce PER PROTOCOL GROUP (raw units) -> transform back.

    Matches the corrected PA-LIME path (fuzzer._enforce_grouped): passing
    protocol_value=None would SKIP the protocol-gated zeroing (TCP/UDP/ICMP-only),
    so we group rows by the raw protocol column and enforce each group with its
    own protocol_value.
    """
    raw = scaler.inverse_transform(Xm).copy()
    if proto_idx is not None:
        for proto in np.unique(raw[:, proto_idx]):
            mask = raw[:, proto_idx] == proto
            group = raw[mask]
            kw = {"protocol_value": float(proto), "protocol_encoding": encoding}
            if tcp_label is not None:
                kw["tcp_label_value"] = tcp_label
            enforcer.enforce(group, **kw)
            raw[mask] = group
    else:
        enforcer.enforce(raw, protocol_value=None, protocol_encoding=encoding)
    return scaler.transform(raw)


def faithfulness_variant(predict_fn, X, y, mean_importance, groups, variant,
                         proto_idx, proto_lookup, global_mean,
                         scaler, enforcer, encoding, tcp_label):
    """Compute faithfulness_correlation + top-k F1 drop under one ablation variant."""
    base_proba = predict_fn(X)
    y_true_idx = y.astype(int)
    base_true = base_proba[np.arange(len(y)), y_true_idx]
    base_f1 = f1_score(y, np.argmax(base_proba, axis=1), average="weighted", zero_division=0)

    def ablate(members):
        Xm = _substitute(X, members, variant, proto_idx, proto_lookup, global_mean)
        if variant == "protocol_valid":
            Xm = _enforce_valid(Xm, scaler, enforcer, encoding, tcp_label, proto_idx)
        return predict_fn(Xm)

    # Per-closure prob-drop and closure-summed importance -> Pearson
    grp_importance, grp_prob_drop, nullified = [], [], 0
    for members in groups:
        Xm = _substitute(X, members, variant, proto_idx, proto_lookup, global_mean)
        if variant == "protocol_valid":
            Xm = _enforce_valid(Xm, scaler, enforcer, encoding, tcp_label, proto_idx)
            if np.allclose(Xm[:, members], X[:, members]):
                # enforcement undid the intervention -> we cannot measure this
                # group's faithfulness under protocol-valid ablation; exclude it
                # from the correlation and disclose the count (pre-reg W2).
                nullified += 1
                continue
        pm = predict_fn(Xm)
        grp_prob_drop.append(float(np.mean(base_true - pm[np.arange(len(y)), y_true_idx])))
        grp_importance.append(float(np.sum(mean_importance[members])))

    if len(grp_importance) >= 2 and np.std(grp_importance) > 0 and np.std(grp_prob_drop) > 0:
        corr, pval = stats.pearsonr(grp_importance, grp_prob_drop)
    else:
        corr, pval = float("nan"), float("nan")

    out = {
        "faithfulness_correlation": float(corr),
        "faithfulness_p_value": float(pval),
        "n_closure_groups": len(groups),
        "n_nullified_groups": int(nullified),
    }
    # Top-k F1 drop (features ranked by mean_importance; ablated jointly with closures)
    order = np.argsort(mean_importance)[::-1]
    for k in K_VALUES:
        topk = set(order[:min(k, X.shape[1])].tolist())
        # expand to full closures so derived features are not left dangling
        members = sorted({i for g in groups if topk & set(g) for i in g})
        pm = ablate(members)
        masked_f1 = f1_score(y, np.argmax(pm, axis=1), average="weighted", zero_division=0)
        out[f"f1_drop_k{k}"] = float(base_f1 - masked_f1)
    return out


def make_predict_fns(models_dir, bundle, cfg, device):
    dnn_model, rf, xgb, _ = load_models(
        models_dir, bundle.dataset_name, bundle.X_train.shape[1],
        bundle.num_classes, cfg.dnn, device, models=["dnn", "rf", "xgb"], expected_split_mode=bundle.split_info.get("split_mode"),
    )
    fns = {}
    if dnn_model is not None:
        fns["DNN"] = DNNWrapper(dnn_model, device).predict_proba
    if rf is not None:
        fns["RF"] = RFWrapper(rf).predict_proba
    if xgb is not None:
        fns["XGB"] = XGBWrapper(xgb).predict_proba
    return fns


def run_dataset(ds, cfg, device):
    bundle = load_dataset(ds, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), bundle.feature_names)
    enforcer = ConstraintEnforcer(schema)
    encoding = schema.protocol_encoding
    tcp_label = tcp_label_value_for(schema)
    proto_idx = schema.protocol_index
    n_features = bundle.X_train.shape[1]
    groups = build_closures(schema, n_features)
    proto_lookup, global_mean = protocol_conditional_means(bundle.X_train, proto_idx)
    logger.info(f"[{ds}] {n_features} features -> {len(groups)} closure groups; "
                f"proto_idx={proto_idx} encoding={encoding} tcp_label={tcp_label}")
    predict_fns = make_predict_fns(cfg.models_dir, bundle, cfg, device)

    # M3 paired-index guardrail: the 2x2 is only a PAIRED std-vs-PA comparison if
    # both modes explained the SAME test instances. Diff the index files up front.
    try:
        n_idx = np.load(RESULTS / "normal" / ds / "explanations" / "explain_indices.npy")
        p_idx = np.load(RESULTS / "protocol-aware" / ds / "explanations" / "explain_indices.npy")
        paired = bool(len(n_idx) == len(p_idx) and np.array_equal(n_idx, p_idx))
        if not paired:
            logger.warning(f"[{ds}] normal vs PA explain_indices DIFFER -> 2x2 is UNPAIRED for this dataset")
    except FileNotFoundError:
        paired = False
    logger.info(f"[{ds}] paired std/PA indices = {paired}")

    rows = []
    for mode, _flag in MODES.items():
        expl_dir = RESULTS / mode / ds / "explanations"
        idx_path = expl_dir / "explain_indices.npy"
        if not idx_path.exists():
            logger.warning(f"[{ds}/{mode}] no explain_indices.npy; skipping")
            continue
        idx = np.load(idx_path)
        X = bundle.X_test[idx]
        y = bundle.y_test[idx]
        for npy in sorted(expl_dir.glob("*_attributions.npy")):
            model, method = npy.stem.replace("_attributions", "").split("_", 1)
            if model not in predict_fns:
                continue
            attrs = np.load(npy)
            if attrs.shape[0] != len(idx):
                logger.warning(f"[{ds}/{mode}] {npy.name} shape {attrs.shape} != {len(idx)}; skip")
                continue
            mean_importance = np.mean(np.abs(attrs), axis=0)
            rec = {"dataset": ds, "mode": mode, "model": model, "method": method,
                   "paired_std_pa_indices": paired}
            for variant in ("standard", "protocol_valid"):
                res = faithfulness_variant(
                    predict_fns[model], X, y, mean_importance, groups, variant,
                    proto_idx, proto_lookup, global_mean,
                    bundle.scaler, enforcer, encoding, tcp_label,
                )
                for kk, vv in res.items():
                    rec[f"{variant}__{kk}"] = vv
            logger.info(f"[{ds}/{mode}] {model}/{method}: "
                        f"std_r={rec['standard__faithfulness_correlation']:.3f} "
                        f"pv_r={rec['protocol_valid__faithfulness_correlation']:.3f} "
                        f"(nullified {rec['protocol_valid__n_nullified_groups']})")
            rows.append(rec)

    out = RESULTS / f"faithfulness_ablation_{ds}.json"
    prior = json.loads(out.read_text()) if out.exists() else []
    key = lambda r: (r["dataset"], r["mode"], r["model"], r["method"])
    merged = {key(r): r for r in prior}
    merged.update({key(r): r for r in rows})
    out.write_text(json.dumps(list(merged.values()), indent=2))
    logger.info(f"[{ds}] wrote {len(rows)} records -> {out}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018", "cic-iiot-2025"])
    args = ap.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    for ds in args.datasets:
        try:
            all_rows.extend(run_dataset(ds, cfg, device))
        except Exception as e:
            logger.error(f"[{ds}] FAILED: {type(e).__name__}: {e}", exc_info=True)
    # combined CSV
    if all_rows:
        import csv
        cols = sorted({k for r in all_rows for k in r})
        lead = ["dataset", "mode", "model", "method"]
        cols = lead + [c for c in cols if c not in lead]
        csv_path = RESULTS / "faithfulness_ablation_all.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(all_rows)
        logger.info(f"wrote combined CSV -> {csv_path} ({len(all_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
