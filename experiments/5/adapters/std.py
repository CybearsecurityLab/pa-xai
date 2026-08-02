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

    def explain(self, model, bundle, indices, seed, query_tap, capture_anchors: int = 16):
        from explainers import explain_lime
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]

        # Authoritative attributions (exp1 loky path, memory-rule compliant).
        r = explain_lime(
            model.wrapper.predict_proba, X, bundle.X_train,
            list(bundle.feature_names), bundle.num_classes, model.name, cfg,
        )

        # In-parent query capture: regenerate the identical sampler through the tap.
        expl = _lime_explainer(bundle.X_train, bundle.feature_names, bundle.num_classes)
        preds = np.argmax(model.wrapper.predict_proba(X), axis=1)
        n_cap = min(capture_anchors, len(X))
        cap_idx = np.random.RandomState(seed).choice(len(X), size=n_cap, replace=False)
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
            extras={"query_capture": "in-parent-regen", "n_capture_anchors": int(n_cap),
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
            # TreeSHAP background = the training distribution itself (path-dependent);
            # score the anchors' own model-space reference as the SHAP reference proxy.
            bg = bundle.X_train[: cfg.shap_background_samples]
        else:  # DNN — DeepExplainer / GradientExplainer
            from explainers import explain_shap_dnn
            r = explain_shap_dnn(model.torch_model, X, bundle.X_train, model.device, cfg)
            bg = bundle.X_train[: cfg.shap_background_samples]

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
            extras={"reference_kind": "shap-background",
                    "n_background": int(len(references))},
        )
