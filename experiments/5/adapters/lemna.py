"""LEMNA adapter (Guo et al., CCS 2018) for the cross-method validity benchmark.

LEMNA is the canonical security-tailored explanation method, motivated by the
observation that generic perturbation-based explainers misbehave on security
data. It is the natural comparison for this paper, because it addresses that
observation in the *surrogate* (mixture regression with a fused lasso) while
leaving the *sampling* domain-blind.

The neighborhood is the reference implementation's masking scheme, reproduced
exactly, and it is generated through the query tap, so validity is scored on what
the method actually evaluates the model on rather than on what its description
implies.

LEMNA receives no protocol schema (guarantee="none").
"""

from __future__ import annotations

import time

import numpy as np

from adapters._parallel import explain_batch_parallel
from adapters.base import AdapterOutput
from bench_config import load_exp1_config
from pa_xai.baselines.lemna import LemnaExplainer


class LemnaAdapter:
    name = "LEMNA"
    family = "perturbation"
    supported_models = frozenset({"DNN", "RF", "XGB"})

    def explain(self, model, bundle, indices, seed, query_tap):
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]
        predict = model.wrapper.predict_proba

        # Match the neighborhood budget the other perturbation arms are given, so
        # a validity difference cannot be attributed to sample count.
        n_samples = int(getattr(cfg, "lime_num_samples", 2000))

        explainer = LemnaExplainer(
            predict_fn=predict,
            n_samples=n_samples,
            n_components=3,
            seed=seed,
        )

        targets = np.asarray(predict(X)).argmax(axis=1)
        t0 = time.time()
        # Neighborhoods are built in this process so the query tap sees them; only
        # the fits are farmed out. Identical output to the serial loop.
        attributions = explain_batch_parallel(explainer, X, targets, query_tap)
        elapsed = time.time() - t0

        return AdapterOutput(
            attributions=attributions.astype(np.float32),
            attr_semantics="additive",
            references=None,
            per_sample_ms=(elapsed / max(len(X), 1)) * 1000.0,
            locality="per-flow",
            model_access="black-box",
            guarantee="none",
            provenance="our-impl",
            query_semantics="perturbation",
            extras={
                "num_samples": n_samples,
                "n_components": 3,
                "neighborhood": "zero-masking of a random-sized random subset "
                                "(reference implementation)",
                "estimator": "mixture regression with fused lasso, reimplemented "
                             "(reference uses R genlasso via rpy2)",
                "penalties": "lam_fused=0.1, lam_l1=0.01, re-tuned for min-max "
                             "features; the reference reads coefficients at "
                             "sqrt(n log p) on a token-valued design matrix",
            },
        )
