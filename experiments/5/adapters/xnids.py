"""xNIDS adapter (Wei et al., USENIX Security 2023) for the cross-method benchmark.

xNIDS is the closest prior work on the axis this paper measures: it explains
deep-learning NIDS while respecting the dependency structure of network inputs,
via a sparse group lasso over a locally sampled neighborhood.

Scope, stated because it bounds the comparison: xNIDS is built for detectors
whose input is a sequence of historical records, and its history-search step is a
no-op for the single-flow classifiers in this benchmark. We therefore run its
single-record case. This is a positioning reference, not a like-for-like
evaluation of the method in its native setting, and the paper says so.

Feature groups are derived from the schema's constraint families, which is the
closest available analogue of the dependency groups the method expects. Groups
carry dependency structure, not realizability: xNIDS receives no protocol
schema, and its neighborhood is scored for validity exactly like every other
perturbation arm (guarantee="none").
"""

from __future__ import annotations

import time

import numpy as np

from adapters._parallel import explain_batch_parallel
from adapters.base import AdapterOutput
from bench_config import load_exp1_config
from pa_xai.baselines.xnids import XnidsExplainer


def schema_group_index(schema, n_features: int) -> np.ndarray:
    """Per-feature group labels: one label per constraint family, else a singleton.

    Grouping is what makes this a *group* lasso rather than a plain one, so it is
    the defining component of the method. Families are NOT contiguous in the
    CICFlowMeter column order (an IAT family reads Mean, Std, Max, Min, so the
    hierarchical triple is interrupted), and asgl accepts non-contiguous labels,
    so the labels are emitted directly. A run-length encoding over the feature
    order would silently fragment a third of the families into separate groups.
    """
    assigned: dict[int, int] = {}
    gid = 1
    families = []
    if schema is not None:
        families = [
            list(tr) for tr in getattr(schema, "hierarchical_index_triples", [])
        ] + [
            list(tr) for tr in getattr(schema, "std_range_index_triples", [])
        ] + [
            [cf[0]] + list(cf[1]) for cf in getattr(schema, "cross_feature_index_tuples", [])
        ]
    for fam in families:
        members = [j for j in fam if 0 <= j < n_features and j not in assigned]
        if not members:
            continue
        for j in members:
            assigned[j] = gid
        gid += 1
    labels = np.empty(n_features, dtype=int)
    for j in range(n_features):
        if j in assigned:
            labels[j] = assigned[j]
        else:
            labels[j] = gid
            gid += 1
    return labels


class XnidsAdapter:
    name = "xNIDS"
    family = "perturbation"
    supported_models = frozenset({"DNN", "RF", "XGB"})

    def explain(self, model, bundle, indices, seed, query_tap):
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]
        predict = model.wrapper.predict_proba
        n_samples = int(getattr(cfg, "lime_num_samples", 2000))

        # The bundle carries no schema; the harness resolves and ALIGNS one to the
        # bundle's own feature order, which is what the group indices must match.
        from scoring import schema_for

        schema = schema_for(bundle.dataset_name, bundle)
        group_index = schema_group_index(schema, X.shape[1])
        n_groups = int(len(np.unique(group_index)))
        n_family_groups = int(sum(1 for g in np.unique(group_index)
                                  if int((group_index == g).sum()) > 1))

        explainer = XnidsExplainer(
            predict_fn=predict,
            group_index=group_index,
            n_samples=n_samples,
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
                "n_groups": n_groups,
                "n_multi_feature_groups": n_family_groups,
                "neighborhood": "zero-restore of a weighted random subset "
                                "(reference implementation, single-record case)",
                "estimator": "sparse group lasso via asgl (the reference solver), "
                             "with lambda1 and alpha selected per instance by "
                             "5-fold cross-validation as the reference does. The "
                             "grid keeps the reference's log spacing but is "
                             "anchored to lambda_max, because the reference's "
                             "absolute values sit above lambda_max on min-max "
                             "features with a probability response and zero every "
                             "fit; degenerate candidates are rejected during "
                             "selection and the final fit steps down the penalty "
                             "path to a floor of lambda_max/1000",
                "penalty_stepdowns_last_fit": int(getattr(explainer, "last_stepdowns", 0)),
                "scope": "run outside its sequential setting; the history search "
                         "is a no-op for single-flow classifiers",
            },
        )
