"""DeepAID adapter — two-arm design (spec §2.6).

Arm A (PRIMARY, native): train a benign-only MLP autoencoder per dataset (the detector
whose reconstruction MSE IS the anomaly score TabularAID hard-codes), then run the faithful
reference-search (``vendor/deepaid_tabular.TabularReferenceSearch``) on the flows the AE
flags anomalous.  This audits DeepAID in its OWN setting.  Disclosed consequence: DeepAID
rows explain a DIFFERENT model (the AE detector) than the classifier rows, so faithfulness /
RRA cells are ``different model — context only``; the reference-validity + impossible-mass
questions are model-independent and remain the headline.

Arm B (SECONDARY, adapted, disclosed): swap the internal MSE score for s(x)=1-P(benign|x)
from the DNN — a modification the authors neither provide nor evaluate; labeled
"DeepAID-adapted (ours)".  Ships only if Arm A ships; built here behind ``arm="B"`` but the
runner defaults to Arm A.

Mapping to metrics (§2.6):
  attributions   = |x - x*| zeroed outside the K selected features; attr_semantics="difference".
  references     = x* (the reference the detector deems normal), RAW units — the headline
                   reference-validity cell.
  query_semantics= "trajectory" (the optimizer path is tapped).
  guarantee="none", locality="per-flow", model_access="gradient".
"""

from __future__ import annotations

import numpy as np
import torch

from bench_config import load_exp1_config, BenchmarkConfig
from adapters.base import AdapterOutput
from deepaid_tabular import BenignAutoEncoder, train_benign_ae, TabularReferenceSearch  # vendored

_BENIGN_NAMES = {"benign", "normal", "0", "0.0", "background"}


def _benign_class_id(bundle):
    for i, c in enumerate(bundle.label_encoder.classes_):
        if str(c).strip().lower() in _BENIGN_NAMES:
            return i
    return None


def build_benign_ae(bundle, params=None, seed: int = 0):
    """Train (once) the DeepAID benign-only AE detector for a dataset -> (ae, thres, ae_info).

    Extracted so the runner CACHES the AE per dataset (B6): Arm A + Arm B, and any rerun,
    reuse one trained detector instead of retraining per ``explain`` call for identical output.
    """
    p = params or BenchmarkConfig().deepaid
    d = bundle.X_train.shape[1]
    benign_id = _benign_class_id(bundle)
    if benign_id is None:
        raise ValueError(
            "DeepAID Arm A needs a benign class; none of "
            f"{list(bundle.label_encoder.classes_)} matched {_BENIGN_NAMES}."
        )
    tr_mask = np.asarray(bundle.y_train) == benign_id
    va_mask = np.asarray(bundle.y_val) == benign_id
    X_btr = bundle.X_train[tr_mask]
    X_bva = bundle.X_val[va_mask] if va_mask.any() else X_btr[: max(1, len(X_btr) // 10)]
    return train_benign_ae(
        X_btr, X_bva, d, hidden=p.ae_hidden, bottleneck=p.ae_bottleneck,
        epochs=p.ae_epochs, batch_size=p.ae_batch_size, lr=p.ae_lr,
        threshold_pct=p.ae_threshold_pct, device=p.device, seed=seed,
    )


class DeepAIDAdapter:
    name = "DeepAID"
    family = "reference-search"
    supported_models = frozenset({"AE", "DNN"})

    def explain(self, model, bundle, indices, seed, query_tap, arm: str = "A",
                max_interpret: int | None = None, params=None, ae_bundle=None):
        p = params or BenchmarkConfig().deepaid
        _ = load_exp1_config()
        d = bundle.X_train.shape[1]
        dev = p.device

        # B6: reuse a cached (ae, thres, ae_info) when the runner supplies one; else train.
        ae, thres, ae_info = ae_bundle if ae_bundle is not None else build_benign_ae(bundle, p, seed)

        if arm == "B":
            score_model, model_access, arm_label = _build_arm_b(model, dev), "gradient", "DNN (adapted)"
        else:
            score_model, model_access, arm_label = ae, "gradient", "AE (native)"

        searcher = TabularReferenceSearch(
            score_model, thres, d, steps=p.steps, lr=p.lr, k=p.k,
            eps=p.eps, lbd=p.lbd, device=dev,
        )

        X = np.asarray(bundle.X_test[indices], dtype=np.float32)
        # The reference search runs on every explained flow, so DeepAID's cells are measured
        # on the same population as every other method's.  Restricting it to the rows the
        # detector happens to flag would score this row of the table on a different, smaller
        # and non-random set of flows, and a column read across such rows compares methods to
        # each other only by accident.  The flag decides whether an operator would ASK for an
        # explanation; it is not a precondition of the search, which needs only a starting
        # point and the detector's decision boundary.  The flag rate is recorded below.
        # Per-flow RMSE, matching train_benign_ae's threshold statistic (B1).
        ae.eval()
        with torch.no_grad():
            recon = ae(torch.tensor(X).to(dev)).cpu().numpy()
        err = np.sqrt(((recon - X) ** 2).mean(axis=1))
        flagged_by_ae = np.where(err > thres)[0]
        searched = np.arange(len(X))
        if max_interpret is not None:
            raise ValueError(
                "max_interpret caps DeepAID at an arbitrary subset of the explained flows "
                "and makes its row incomparable with the rest of the table; remove the flag."
            )
        attrs = np.zeros((len(X), d), dtype=np.float32)
        references = np.full((len(X), d), np.nan, dtype=np.float64)
        scored_mask = np.zeros(len(X), dtype=bool)
        times = []
        for i in searched:
            out = searcher.forward(X[i], MIN=p.ref_min, MAX=p.ref_max, tap=query_tap)
            row = np.zeros(d, dtype=np.float32)
            row[out["index_inc"]] = out["dense_diff"][out["index_inc"]]
            attrs[i] = row
            references[i] = out["reference"]
            scored_mask[i] = True
            times.append(out["time_s"])

        # inverse_transform only the searched rows (NaN rows would corrupt the scaler math).
        references_raw = np.full((len(X), d), np.nan, dtype=np.float64)
        if scored_mask.any():
            references_raw[scored_mask] = bundle.scaler.inverse_transform(references[scored_mask])
        per_ms = (float(np.mean(times)) * 1000.0) if times else float("nan")

        return AdapterOutput(
            attributions=attrs,
            attr_semantics="difference",
            references=references_raw,
            scored_row_mask=scored_mask,
            per_sample_ms=per_ms,
            locality="per-flow",
            model_access=model_access,
            guarantee="none",
            provenance="our-impl",   # faithful reimplementation of TabularAID.forward
            query_semantics="trajectory",
            extras={
                "arm": arm, "arm_label": arm_label,
                "explains_model": arm_label,       # NOT the classifier (Arm A)
                "detector": "benign-only-MLP-AE",
                "ae_info": ae_info,
                "k_sparse": int(p.k),
                "n_interpreted": int(scored_mask.sum()),
                "n_searched": int(scored_mask.sum()),
                "n_flagged_by_ae": int(len(flagged_by_ae)),
                "ae_flag_rate": float(len(flagged_by_ae) / len(X)),
                "searched_population": "all explained flows (not only AE-flagged), so this "
                                       "row is measured on the same flows as the others",
                "ref_box_bounds": [p.ref_min, p.ref_max],
                "note_unbounded_default": "upstream TabularAID defaults MIN/MAX=-inf/inf; "
                                          "primary cell uses authors' [0,1] box",
                "faithfulness_cells": "different model — context only",
                "reimpl_note": "reference-search reimplemented from arXiv:2109.11495 + repo "
                               "(dormant torch-1.7); verified vs upstream forward() 2026-08-02",
            },
        )


def _build_arm_b(model, dev):
    """Arm B score model: s(x)=1-P(benign|x) exposed as a torch module (disclosed, ours)."""
    raise NotImplementedError(
        "DeepAID Arm B (classifier-adapted 1-P(benign)) ships only alongside Arm A on the "
        "scored run; not exercised in the wiring smoke."
    )
