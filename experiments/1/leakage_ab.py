"""Leakage-inflation A/B for CIC-IDS-2017 (same-source, per-class F1).

Measures how much a conventional random flow-level split overstates detection
scores relative to the leakage-safe (dedup + per-class temporal split over
Flow-ID groups) protocol. Both arms are trained and evaluated on the SAME
source rows so ONLY the split protocol differs:

  * source: GeneratedLabelledFlows / TrafficLabelling CSVs (real Protocol,
    Flow ID, 12h-corrected Timestamp) for BOTH arms. The earlier A/B compared
    MLCVE (heuristic Protocol) against TrafficLabelling, which confounded the
    inflation with a source/feature change (Fable R4.2); this fixes that.
  * model: RandomForest (matches the other datasets' committed A/B; disclosed).
  * leakage_safe arm: global exact-duplicate removal, then the group-aware
    per-class temporal split (``_temporal_per_class_group_split``).
  * legacy_random arm: the historical protocol on the same source — NO dedup,
    random stratified ``train_test_split``. We also report the number of exact
    (features,label) rows shared train<->test (the leakage mechanism).

Emits aggregate accuracy / macro-F1 / weighted-F1 AND per-class F1 + support
for both arms, plus the inflation deltas, merged into
``<results>/leakage_ab.json`` (append-safe per dataset) with a companion
``leakage_ab_per_class.json``.

Run (from repo root):
    PA_XAI_DATA_ROOT=/path/to/data \
    uv run --no-sync python experiments/1/leakage_ab.py \
        --results-dir experiments/1/results/leakage_safe
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DataConfig, RFConfig  # noqa: E402
import data_loader as dl  # noqa: E402


def _prep_source(cfg: DataConfig):
    """Load TrafficLabelling once, returning deduped-agnostic raw arrays.

    Returns ``(X_all, y_all_encoded, ts, flow_ids, le, feature_names)`` where
    rows are cleaned (numeric-coerced, inf/NaN median-imputed, unimputable rows
    dropped) but NOT yet deduplicated — each arm applies its own protocol.
    """
    cfg.split_mode = "leakage_safe"  # forces the TrafficLabelling source
    df, ts, flow_ids, _ = dl._load_cic_ids_2017(cfg)

    label_col = next(c for c in ["Label", "label", " Label"] if c in df.columns)
    drop_cols = [label_col] + [c for c in dl._FLOW_META_COLS if c in df.columns]
    y_raw = df[label_col].astype(str).str.strip()
    X_df = df.drop(columns=drop_cols)
    for col in X_df.columns:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
        vals = X_df[col].to_numpy()
        m = ~np.isfinite(vals)
        if m.any():
            X_df.loc[m, col] = np.nan
    if int(X_df.isna().sum().sum()) > 0:
        X_df = X_df.fillna(X_df.median())
    valid = X_df.notna().all(axis=1).to_numpy()

    feature_names = X_df.columns.tolist()
    X = X_df.to_numpy(dtype=np.float32)[valid]
    ts = ts[valid]
    flow_ids = flow_ids[valid]
    le = LabelEncoder()
    y = le.fit_transform(y_raw.to_numpy()[valid])
    return X, y, ts, flow_ids, le, feature_names


def _fit_eval(X_tr, y_tr, X_te, y_te, rf_cfg: RFConfig, classes: np.ndarray):
    """Scale (train-fit), train RF, return aggregate + per-class metrics."""
    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=rf_cfg.n_estimators, max_depth=rf_cfg.max_depth,
        min_samples_split=rf_cfg.min_samples_split, criterion=rf_cfg.criterion,
        n_jobs=-1, random_state=42,
    )
    rf.fit(X_tr, y_tr)
    pred = rf.predict(X_te)
    elapsed = time.time() - t0

    per_class_f1 = f1_score(y_te, pred, labels=classes, average=None, zero_division=0)
    _, supports = np.unique(y_te, return_counts=True)
    support_map = dict(zip(*np.unique(y_te, return_counts=True)))
    agg = {
        "accuracy": float(accuracy_score(y_te, pred)),
        "f1_macro": float(f1_score(y_te, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_te, pred, average="weighted", zero_division=0)),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "fit_predict_s": round(elapsed, 1),
    }
    per_class = {
        int(c): {"f1": float(per_class_f1[i]),
                 "support": int(support_map.get(c, 0))}
        for i, c in enumerate(classes)
    }
    return agg, per_class


def run_cic_ab(cfg: DataConfig, rf_cfg: RFConfig) -> dict:
    X, y, ts, flow_ids, le, _ = _prep_source(cfg)
    classes = np.arange(len(le.classes_))
    class_names = {int(c): str(le.classes_[c]) for c in classes}
    print(f"  source rows (cleaned, pre-dedup): {len(X)}")

    # ---- leakage_safe arm: dedup + group-aware temporal split ----
    kept, removed = dl._dedup_rows(X, y, ts)
    Xk, yk, tsk, fidk = X[kept], y[kept], ts[kept], flow_ids[kept]
    tr, va, te, gdiag = dl._temporal_per_class_group_split(
        tsk, yk, fidk, cfg.test_size, cfg.val_split
    )
    # Fold val into train for the A/B (matches a single train/test comparison).
    tr = np.concatenate([tr, va])
    ls_agg, ls_pc = _fit_eval(Xk[tr], yk[tr], Xk[te], yk[te], rf_cfg, classes)
    ls_agg["dedup_removed"] = int(removed)
    ls_agg["train_only_classes"] = [class_names[c] for c in gdiag["train_only_classes"]]
    print(f"  leakage_safe: acc={ls_agg['accuracy']:.4f} "
          f"macroF1={ls_agg['f1_macro']:.4f}")

    # ---- legacy_random arm: same source, NO dedup, random stratified split ----
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
    )
    lr_agg, lr_pc = _fit_eval(Xtr, ytr, Xte, yte, rf_cfg, classes)
    # Leakage mechanism: exact (features,label) rows shared train<->test.
    def _row_bytes(Xa, ya):
        xb = np.ascontiguousarray(Xa.astype(np.float32)).view(np.uint8).reshape(len(Xa), -1)
        yb = np.ascontiguousarray(ya.astype(np.int64)).view(np.uint8).reshape(len(ya), -1)
        return np.ascontiguousarray(np.hstack([xb, yb]))
    tr_keys = set(map(bytes, _row_bytes(Xtr, ytr)))
    overlap = sum(1 for r in map(bytes, _row_bytes(Xte, yte)) if r in tr_keys)
    print(f"  legacy_random: acc={lr_agg['accuracy']:.4f} "
          f"macroF1={lr_agg['f1_macro']:.4f}; exact tr<->te overlap={overlap}")

    # ---- COMMON-CLASS-SET macro-F1 (the honest CIC headline) ----
    # sklearn's average="macro" averages over each arm's own present labels, so
    # the safe arm (Heartbleed train-only -> absent from test) is a 14-class
    # macro while the legacy arm is a 15-class macro that includes Heartbleed at
    # F1=1.0 on support=2. That asymmetry is the entire +1.72pp macro artifact
    # (Fable RR4). Recompute both arms over ONLY the classes present in BOTH
    # test sets so the comparison is apples-to-apples; this yields the honest
    # ~0/negative CIC delta. Uses the already-fit per-class F1 (no refit).
    common = sorted(
        int(c) for c in classes
        if ls_pc[c]["support"] > 0 and lr_pc[c]["support"] > 0
    )
    excluded = sorted(
        class_names[int(c)] for c in classes
        if not (ls_pc[c]["support"] > 0 and lr_pc[c]["support"] > 0)
    )
    ls_macro_common = (
        float(np.mean([ls_pc[c]["f1"] for c in common])) if common else 0.0)
    lr_macro_common = (
        float(np.mean([lr_pc[c]["f1"] for c in common])) if common else 0.0)
    inflation_macro_common_pp = round((lr_macro_common - ls_macro_common) * 100, 3)
    print(f"  common-class-set ({len(common)} classes): "
          f"legacy macroF1={lr_macro_common:.4f} vs "
          f"safe macroF1={ls_macro_common:.4f} -> "
          f"{inflation_macro_common_pp:+.3f} pp")

    entry = {
        "source": "TrafficLabelling (same source both arms)",
        "model": "RandomForest",
        "leakage_safe": ls_agg,
        "legacy_random": lr_agg,
        "inflation_accuracy_pp": round(
            (lr_agg["accuracy"] - ls_agg["accuracy"]) * 100, 3),
        # Per-arm macro over each arm's OWN present classes — retained for
        # provenance but NOT the headline: it is a class-set artifact (RR4).
        "inflation_f1_macro_pp": round(
            (lr_agg["f1_macro"] - ls_agg["f1_macro"]) * 100, 3),
        "inflation_f1_weighted_pp": round(
            (lr_agg["f1_weighted"] - ls_agg["f1_weighted"]) * 100, 3),
        # Common-class-set macro (both arms over the classes present in BOTH
        # test sets) — the honest, quotable CIC macro comparison.
        "common_class_set": [class_names[c] for c in common],
        "common_class_set_excluded": excluded,
        "leakage_safe_f1_macro_common": round(ls_macro_common, 4),
        "legacy_random_f1_macro_common": round(lr_macro_common, 4),
        "inflation_f1_macro_common_pp": inflation_macro_common_pp,
        "legacy_train_test_exact_overlap": int(overlap),
    }
    per_class = {
        class_names[c]: {
            "leakage_safe": ls_pc[c],
            "legacy_random": lr_pc[c],
            "f1_inflation_pp": round(
                (lr_pc[c]["f1"] - ls_pc[c]["f1"]) * 100, 3),
        }
        for c in classes
    }
    return entry, per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="experiments/1/results/leakage_safe")
    args = ap.parse_args()

    cfg = DataConfig()
    cfg.apply_smote = False  # A/B isolates the split, not resampling
    rf_cfg = RFConfig()

    print("=== CIC-IDS-2017 leakage-inflation A/B (same-source, RF) ===")
    entry, per_class = run_cic_ab(cfg, rf_cfg)

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ab_path = out_dir / "leakage_ab.json"
    existing = json.load(open(ab_path)) if ab_path.exists() else {}
    existing["cic-ids-2017"] = entry
    with open(ab_path, "w") as f:
        json.dump(existing, f, indent=2)

    pc_path = out_dir / "leakage_ab_per_class.json"
    existing_pc = json.load(open(pc_path)) if pc_path.exists() else {}
    existing_pc["cic-ids-2017"] = per_class
    with open(pc_path, "w") as f:
        json.dump(existing_pc, f, indent=2)

    print(f"\nInflation (legacy_random - leakage_safe):")
    print(f"  accuracy         : {entry['inflation_accuracy_pp']:+.3f} pp")
    print(f"  macro-F1 (own set): {entry['inflation_f1_macro_pp']:+.3f} pp "
          f"(class-set artifact — NOT the headline)")
    print(f"  macro-F1 (common) : {entry['inflation_f1_macro_common_pp']:+.3f} pp "
          f"over {len(entry['common_class_set'])} shared classes "
          f"(excludes {', '.join(entry['common_class_set_excluded']) or 'none'})")
    print(f"  weighted-F1      : {entry['inflation_f1_weighted_pp']:+.3f} pp")
    print(f"  legacy exact tr<->te overlap: {entry['legacy_train_test_exact_overlap']}")
    print(f"Wrote {ab_path} and {pc_path}")


if __name__ == "__main__":
    main()
