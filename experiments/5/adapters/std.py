"""std-LIME and std-SHAP adapters — in-repo "free rows" (spec §2.2).

Reuse ``experiments/1/explainers.py`` unchanged for the authoritative attributions.

QueryTap capture policy (disclosed in ``extras["query_capture"]``):
  * std-LIME's live neighborhood queries happen inside loky workers (the loky memory
    rule — never threading), so a parent-process tap cannot see them.  The adapter keeps
    loky for the authoritative attributions AND runs a SEPARATE in-parent regeneration
    pass that rebuilds the identical ``LimeTabularExplainer`` and calls ``explain_instance``
    through the tap on a capped subset of anchors — the SAME sampler std-LIME uses, so its
    neighborhood validity is audited exactly (query_capture="in-parent-regen").
  * std Deep/TreeSHAP have no sampling neighborhood — query-validity cell is
    ``n/a (no perturbation neighborhood)`` (query_semantics="none"); their REFERENCE
    validity IS scored on the background set (raw units).
"""

from __future__ import annotations

import numpy as np

from bench_config import load_exp1_config
from adapters.base import AdapterOutput


def _lime_explainer(X_train, feature_names, num_classes):
    from lime.lime_tabular import LimeTabularExplainer
    if X_train.shape[0] > 200_000:
        rng = np.random.default_rng(0)
        X_train = X_train[rng.choice(X_train.shape[0], 100_000, replace=False)]
    return LimeTabularExplainer(
        training_data=X_train,
        feature_names=list(feature_names),
        class_names=[str(c) for c in range(num_classes)],
        mode="classification",
        discretize_continuous=True,
    )


class StdLimeAdapter:
    name = "std-LIME"
    family = "perturbation"
    supported_models = frozenset({"DNN", "RF", "XGB"})

    def explain(self, model, bundle, indices, seed, query_tap, capture_anchors: int | None = None):
        from explainers import explain_lime
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]

        # Authoritative attributions (exp1 loky path, memory-rule compliant).
        r = explain_lime(
            model.wrapper.predict_proba, X, bundle.X_train,
            list(bundle.feature_names), bundle.num_classes, model.name, cfg,
        )

        # In-parent query capture: regenerate the identical sampler through the tap.
        # Every anchor, not a subset: the neighborhood validity of sixteen anchors
        # was standing in for all 1,396, and the flows left out are not a random
        # slice of the audit's population once the rate is weighted per flow.
        expl = _lime_explainer(bundle.X_train, bundle.feature_names, bundle.num_classes)
        preds = np.argmax(model.wrapper.predict_proba(X), axis=1)
        n_cap = len(X) if capture_anchors is None else min(capture_anchors, len(X))
        cap_idx = (np.arange(len(X)) if n_cap == len(X) else
                   np.random.RandomState(seed).choice(len(X), size=n_cap, replace=False))
        for i in cap_idx:
            expl.explain_instance(
                X[i], query_tap, num_features=cfg.lime_num_features,
                num_samples=cfg.lime_num_samples, labels=(int(preds[i]),),
            )

        return AdapterOutput(
            attributions=r.attributions,
            attr_semantics="additive",
            references=None,
            per_sample_ms=r.time_per_sample_ms,
            locality="per-flow",
            model_access="black-box",
            guarantee="none",
            provenance="in-repo",
            query_semantics="perturbation",
            extras={"query_capture": "in-parent-regen over every anchor", "n_capture_anchors": int(n_cap),
                    "num_samples": int(cfg.lime_num_samples)},
        )


class StdShapAdapter:
    name = "std-SHAP"
    family = "perturbation"
    supported_models = frozenset({"DNN", "RF", "XGB"})

    def explain(self, model, bundle, indices, seed, query_tap):
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]

        if model.name in ("RF", "XGB"):
            from explainers import explain_shap_rf
            r = explain_shap_rf(model.wrapper.model, X, cfg)
            # Path-dependent TreeSHAP takes no explicit background: the contrast is
            # the training distribution recorded in the node counts. The reference
            # population is therefore that whole distribution, and scoring a leading
            # slice of it would report a number for rows the method never singled
            # out. Every training row, no truncation.
            bg = bundle.X_train
            ref_kind = "training-distribution (path-dependent TreeSHAP)"
        else:  # DNN — DeepExplainer / GradientExplainer
            from explainers import explain_shap_dnn
            # Hand the explainer exactly the rows reported as its references, so the
            # two cannot drift: the explainer truncates to the first
            # shap_background_samples of whatever it is given.
            rng = np.random.default_rng(seed)
            n_bg = min(int(cfg.shap_background_samples), len(bundle.X_train))
            bg = bundle.X_train[rng.choice(len(bundle.X_train), size=n_bg, replace=False)]
            r = explain_shap_dnn(model.torch_model, X, bg, model.device, cfg)
            ref_kind = "deep-explainer background"

        references = bundle.scaler.inverse_transform(np.asarray(bg, dtype=np.float64))

        return AdapterOutput(
            attributions=r.attributions,
            attr_semantics="additive",
            references=references,
            per_sample_ms=r.time_per_sample_ms,
            locality="per-flow",
            model_access="gradient" if model.name == "DNN" else "black-box",
            guarantee="none",
            provenance="in-repo",
            query_semantics="none",   # no perturbation neighborhood -> query validity n/a
            extras={"reference_kind": ref_kind,
                    "n_background": int(len(references))},
        )


class StdIGAdapter:
    """Integrated Gradients with the all-zeros baseline, as published.

    The comparison arm for PA-IG. Its evaluation points are the interpolation
    path; the reference is the all-zeros vector, which is not a realizable flow,
    and that is the defect the protocol-aware construction addresses.
    """

    name = "std-IG"
    family = "gradient"
    supported_models = frozenset({"DNN"})

    def explain(self, model, bundle, indices, seed, query_tap):
        from explainers import explain_ig

        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]
        r = explain_ig(model.torch_model, X, model.device, cfg)

        # The all-zeros baseline, expressed in raw units so it is scored on the
        # same footing as every other reference in the table.
        zeros = np.zeros((1, X.shape[1]), dtype=np.float64)
        references = bundle.scaler.inverse_transform(zeros)

        # Log the points this method actually evaluates the model at. PA-IG taps
        # its integration path, and scoring one gradient method on its path while
        # the other is scored on its endpoints alone compares two different
        # questions. Captum evaluates the straight line at the quadrature nodes of
        # its approximation method, which for a zero baseline are alpha * x, so
        # the tapped points are the ones the attribution integrates over, not a
        # reconstruction of them.
        if getattr(query_tap, "capacity", 0) > 1:
            from captum.attr._utils.approximation_methods import (
                approximation_parameters,
            )
            _, alphas_fn = approximation_parameters("gausslegendre")
            alphas = np.asarray(list(alphas_fn(cfg.ig_n_steps)), dtype=np.float64)
            Xf = np.asarray(X, dtype=np.float64)
            for a in alphas:
                query_tap.log_raw_points(bundle.scaler.inverse_transform(a * Xf))

        return AdapterOutput(
            attributions=r.attributions,
            attr_semantics="additive",
            references=references,
            per_sample_ms=r.time_per_sample_ms,
            locality="per-flow",
            model_access="gradient",
            guarantee="none",
            provenance="in-repo",
            query_semantics="trajectory",
            extras={"reference_kind": "all-zeros baseline",
                    "path": f"straight line, {cfg.ig_n_steps} Gauss-Legendre nodes"},
        )


class StdDeepLiftAdapter:
    """DeepLIFT with the all-zeros reference, as published.

    A two-point method: the model is evaluated at the flow and at the reference,
    and nowhere else.
    """

    name = "std-DeepLIFT"
    family = "gradient"
    supported_models = frozenset({"DNN"})

    def explain(self, model, bundle, indices, seed, query_tap):
        from explainers import explain_deeplift

        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]
        r = explain_deeplift(model.torch_model, X, model.device, cfg)

        zeros = np.zeros((1, X.shape[1]), dtype=np.float64)
        references = bundle.scaler.inverse_transform(zeros)

        return AdapterOutput(
            attributions=r.attributions,
            attr_semantics="additive",
            references=references,
            per_sample_ms=r.time_per_sample_ms,
            locality="per-flow",
            model_access="gradient",
            guarantee="none",
            provenance="in-repo",
            query_semantics="none",
            extras={"reference_kind": "all-zeros reference",
                    "query_na_reason": "a two-point method evaluates the model only at "
                                       "the flow and its reference"},
        )
