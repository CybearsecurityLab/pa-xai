"""CHILLI adapter — wraps the FAITHFUL-GO ``pa_xai/lime/chilli.py`` (spec §2.4).

Applies the four Fable review advisories (docs/CHILLI_IMPL_SPEC.md §5 / benchmark spec §2.4):
  A1. Equal data budget — pass the FULL training pool (max_pool=len) so CHILLI and
      std-LIME see the same rows; only the shared >200k -> 100k subsample (rng(0)) is
      applied, identical to the LIME/PA-LIME arms.
  A2. Report σ per (dataset, model) — the campaign-selected σ AND the full grid R^2 curve
      are recorded in ``extras``, with a grid-edge/flatness flag so "barely-local CHILLI"
      cannot be alleged.
  A3. EPV σ matches the scored arm — the SAME ``CHILLIExplainer`` instance (same σ) that
      produces the attributions also generates the tapped neighborhoods, so query-validity
      is measured at the scored σ by construction (no separate σ that could drift).
  A4. Campaign-selected σ used (never an arbitrary un-tuned σ) — via ``select_chilli_sigma``
      (the paper's own lowest-proxy-error criterion), excluded from latency like LIME's
      auto-tune.

CHILLI is schema-blind: it receives training data only, NO protocol schema (guarantee="none").
"""

from __future__ import annotations

import time

import numpy as np

from bench_config import load_exp1_config
from adapters.base import AdapterOutput
from pa_xai.lime.chilli import CHILLIExplainer, select_chilli_sigma


class ChilliAdapter:
    name = "CHILLI"
    family = "perturbation"
    supported_models = frozenset({"DNN", "RF", "XGB"})

    def explain(self, model, bundle, indices, seed, query_tap):
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]
        predict = model.wrapper.predict_proba

        # A1: equal data budget — mirror the LIME/PA-LIME >200k -> 100k subsample only.
        pool = bundle.X_train
        if pool.shape[0] > 200_000:
            rng = np.random.default_rng(0)
            pool = pool[rng.choice(pool.shape[0], 100_000, replace=False)]

        # A4/A2: campaign σ selection on a seeded probe (raw predict — kept OUT of the tap
        # and OUT of the latency timer, exactly like LIME's auto-tune).
        grid = tuple(getattr(cfg, "chilli_sigma_grid", (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)))
        n_probe = min(10, len(X))
        probe = X[np.random.RandomState(42).choice(len(X), size=n_probe, replace=False)]
        if getattr(cfg, "chilli_sigma_auto", True):
            sigma, sigma_r2 = select_chilli_sigma(
                pool, probe, predict, grid=grid,
                num_samples=cfg.chilli_num_samples, seed=42,
            )
        else:
            sigma, sigma_r2 = float(cfg.chilli_sigma), {}
        at_edge = bool(sigma_r2) and sigma in (min(grid), max(grid))
        curve_flat = bool(sigma_r2) and (max(sigma_r2.values()) - min(sigma_r2.values()) < 0.01)

        # A3: the SAME explainer (same σ) produces attributions AND tapped neighborhoods.
        explainer = CHILLIExplainer(pool, sigma=sigma, max_pool=len(pool), seed=seed)
        t0 = time.time()
        results = explainer.explain_batch(
            X, query_tap, num_samples=cfg.chilli_num_samples,
            predict_batch_size=cfg.lime_predict_batch_size,
            feature_names=list(bundle.feature_names),
        )
        elapsed = time.time() - t0
        attributions = np.vstack([np.asarray(r.attributions) for r in results])
        r2s = [r.r_squared for r in results if r.r_squared is not None and np.isfinite(r.r_squared)]

        return AdapterOutput(
            attributions=attributions,
            attr_semantics="additive",
            references=None,
            per_sample_ms=(elapsed / len(X)) * 1000.0,
            locality="per-flow",
            model_access="black-box",
            guarantee="none",
            provenance="our-impl",
            query_semantics="perturbation",
            extras={
                "sigma_selected": float(sigma),
                "sigma_grid_r2": {str(k): float(v) for k, v in sigma_r2.items()},
                "sigma_at_grid_edge": at_edge,        # A2 advisory flag
                "sigma_curve_flat": curve_flat,       # A2 advisory flag (Δ<0.01)
                "data_budget_rows": int(len(pool)),   # A1: equal to LIME's pool
                "mean_local_r2": float(np.mean(r2s)) if r2s else float("nan"),
                "num_samples": int(cfg.chilli_num_samples),
            },
        )
