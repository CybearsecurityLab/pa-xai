"""Scorer — imports EXISTING authorities only (spec §1.1 single-source-of-truth).

Given one adapter's :class:`AdapterOutput` (attributions on the master ``explained`` index
set) + its :class:`QueryTap`, produce a per-(dataset, model, method) metrics record.  The
metric-applicability matrix (§2.7) is enforced here: cells that don't apply carry
``{"value": None, "na": "<reason>"}`` and are printed ``n/a`` with that reason — never
silently dropped.

Authorities imported (never reimplemented):
  validity_report        pa_xai/core/validity.py           (query + reference validity)
  impossible_mass        experiments/1/exp_impossible_mass.py
  rra_recall, expert set experiments/1/exp_rra_udp.py
  faithfulness           experiments/1/metrics.py
"""

from __future__ import annotations

import numpy as np

from pa_xai.core.validity import quantization_steps, validity_report
from pa_xai.core.schemas import get_schema, _is_tcp
from pa_xai.core.alignment import align_schema
from pa_explainers import DATASET_SCHEMA_MAP

from exp_impossible_mass import impossible_mass
from exp_rra_udp import rra_recall, _resolve_feature_indices, LOIC_UDP_EXPERT
from metrics import faithfulness

TOP_K_RRA = 15


def _na(reason):
    return {"value": None, "na": reason}


def _val(value, **extra):
    d = {"value": value, "na": None}
    d.update(extra)
    return d


def schema_for(dataset: str, bundle):
    return align_schema(get_schema(DATASET_SCHEMA_MAP[dataset]), bundle.feature_names)


def score_method(dataset, model_name, adapter, ao, tap, bundle, idx, wrapper) -> dict:
    """Score one AdapterOutput.  ``idx`` is the loaded benchmark_indices dict.

    ``adapter`` supplies the row label (``adapter.name``) and ``adapter.family`` — those
    live on the adapter, not the (result-only) AdapterOutput.
    """
    schema = schema_for(dataset, bundle)
    explained = np.asarray(idx["explained"])
    n_explained = len(explained)
    attrs = ao.attributions
    semantics = ao.attr_semantics
    rank_only = semantics == "path-count"          # magnitude cells become context-only
    diff_footnote = semantics == "difference"
    method_name = adapter.name

    # B6: refuse a short-row adapter — a shape mismatch would silently misalign every
    # np.isin mask against ``explained``.  Fail loudly instead of publishing garbage.
    if attrs is not None and attrs.shape[0] != n_explained:
        raise ValueError(
            f"{method_name}: attributions rows {attrs.shape[0]} != len(explained) "
            f"{n_explained}; every metric mask would misalign (spec §1.3)."
        )
    if ao.scored_row_mask is not None and len(ao.scored_row_mask) != n_explained:
        raise ValueError(
            f"{method_name}: scored_row_mask len {len(ao.scored_row_mask)} != "
            f"len(explained) {n_explained}."
        )

    # B2: some adapters (DeepAID) only produce a real explanation for a SUBSET of rows.
    # Every attribution/reference metric below is restricted to these rows; ``None`` = all.
    scored = (np.asarray(ao.scored_row_mask, dtype=bool)
              if ao.scored_row_mask is not None else np.ones(n_explained, dtype=bool))
    n_scored = int(scored.sum())

    # DeepAID rows explain the AE detector, not the classifier (spec §2.6): label the row
    # with the arm's model, not the handle name the runner happened to pass.
    row_model = ao.extras.get("arm_label", model_name) if method_name == "DeepAID" else model_name

    rec: dict = {
        "dataset": dataset, "model": row_model, "method": method_name,
        "attr_semantics": semantics, "guarantee": ao.guarantee,
        "locality": ao.locality, "model_access": ao.model_access,
        "provenance": ao.provenance, "family": adapter.family,
        "n_explained": n_explained, "n_scored_rows": n_scored,
        "extras": ao.extras,
    }

    # ---- evaluation-point validity -----------------------------------------
    # The column asks where the model was evaluated, and every method evaluates it
    # somewhere, so every method has a rate. The set is everything the model saw:
    # the explained flow, whatever the method synthesized for it (perturbation
    # neighborhood, coalition rows, integration path), and the reference rows it
    # contrasts against.
    #
    # Each component is scored separately and then weighted by how many points it
    # contributes PER EXPLAINED FLOW. Pooling the rows instead lets the flow count
    # drown a small component: a method whose only unrealizable point is one shared
    # all-zeros reference would score that reference once against 1,396 valid flows
    # and read 0.999, while a method that interpolates 200 points per flow has its
    # unrealizable points counted 200 times over. Per-flow weighting asks the same
    # question of both: of the points used to explain one flow, what share could be
    # real traffic.
    flows_raw = bundle.scaler.inverse_transform(
        np.asarray(bundle.X_test[explained], dtype=np.float64))
    fsteps = quantization_steps(bundle.scaler)

    def _rate(M):
        if M is None or len(M) == 0:
            return None
        vr_ = validity_report(np.asarray(M, dtype=np.float64), schema,
                              protocol_encoding=schema.protocol_encoding,
                              feature_steps=fsteps)
        return float(vr_.valid_rate), int(vr_.n_rows)

    n_flows = max(1, len(flows_raw))
    components = []          # (name, rate, points_per_flow, n_rows)
    r = _rate(flows_raw)
    components.append(("explained_flows", r[0], 1.0, r[1]))

    raw_q = tap.sampled_matrix_raw()
    if raw_q.size:
        r = _rate(raw_q)
        # The reservoir is a SAMPLE, used to estimate the rate. The weight must be
        # the number of points the method actually generated per flow, which is the
        # stream the reservoir sampled from. Weighting by the sample size instead
        # capped every heavy method at capacity/n_flows and made the weight a
        # property of the harness: 200 integration steps read as 143, and a
        # 2,000-sample neighborhood read as 23.
        n_seen = int(getattr(tap, "n_rows_seen", 0)) or int(r[1])
        components.append(("synthesized_points", r[0], n_seen / n_flows, r[1]))
        sources_extra = {"n_points_generated": n_seen, "n_points_sampled": int(r[1])}

    if ao.references is not None and len(ao.references):
        refs = np.atleast_2d(np.asarray(ao.references, dtype=np.float64))
        refs = refs[~np.isnan(refs).any(axis=1)]
        if len(refs):
            r = _rate(refs)
            # A per-flow reference table contributes one point per flow; a shared
            # background is consulted for every flow, so it contributes all of them.
            per_flow = 1.0 if len(refs) == n_flows else float(len(refs))
            components.append(("reference_rows", r[0], per_flow, r[1]))

    sources = {name: {"valid_rate": rate, "points_per_flow": w, "n_rows": n}
               for name, rate, w, n in components}
    if "synthesized_points" in sources:
        # Record the population alongside the sample, so a truncated stream is
        # visible in the artifact rather than implied by a round number.
        sources["synthesized_points"].update(sources_extra)
    total_w = sum(w for _, _, w, _ in components)
    if total_w <= 0:
        rec["query_validity_full"] = _na("no evaluation points captured")
        rec["query_validity_tier1"] = _na("no evaluation points captured")
    else:
        combined = sum(rate * w for _, rate, w, _ in components) / total_w
        n_rows_total = sum(n for _, _, _, n in components)
        rec["query_validity_full"] = _val(combined, n=n_rows_total, kind=ao.query_semantics)
        rec["query_validity_tier1"] = _val(combined, n=n_rows_total, kind=ao.query_semantics)
        rec["eval_point_sources"] = sources

    # ---- is a zero impossible mass a guarantee, or a dead column? -----------
    # Two methods can both report exactly 0 mass on protocol-impossible features
    # for entirely different reasons. For a UDP flow those features are already
    # zero, so a neighborhood built by zero-masking never varies them; a constant
    # column carries no signal and any linear surrogate gives it exactly zero
    # weight. That zero says nothing about the method. A construction-level
    # guarantee is the other case: the protocol-aware fuzzer RESAMPLES protocol,
    # so those columns DO vary in its neighborhood and the surrogate still cannot
    # place mass on them. Recording the variance the method's own tapped
    # neighborhood shows on those columns separates the two without touching any
    # method: near-zero variance means a reported zero is vacuous.
    if schema.protocol_index is None or not schema.tcp_only_indices:
        rec["impossible_feature_variance"] = _na("no protocol split / no tcp_only features")
    elif ao.query_semantics == "none":
        rec["impossible_feature_variance"] = _na(ao.extras.get("query_na_reason", "no perturbation neighborhood"))
    else:
        raw_q = tap.sampled_matrix_raw()
        if raw_q.size == 0:
            rec["impossible_feature_variance"] = _na("no queries captured")
        else:
            cols = np.asarray(schema.tcp_only_indices, dtype=int)
            var = np.var(raw_q[:, cols], axis=0)
            rec["impossible_feature_variance"] = _val(
                float(np.max(var)) if var.size else 0.0,
                n=int(raw_q.shape[0]),
                mean_variance=float(np.mean(var)) if var.size else 0.0,
                n_columns=int(cols.size),
            )

    # ---- reference validity -------------------------------------------------
    if ao.references is None:
        # B5: a method may PROMISE a reference cell it cannot yet surface (PA-SHAP/IG/
        # DeepLIFT protocol-matched prototypes need a pa_explainers hook — deferred).  Carry
        # the explicit reason so the promised cell is honestly n/a, never silently empty.
        reason = ao.extras.get("reference_na_reason", "no reference")
        rec["reference_validity_full"] = _na(reason)
        rec["reference_validity_tier1"] = _na(reason)
    else:
        refs = np.asarray(ao.references)
        # B2: restrict to searched rows (DeepAID) when the reference array is row-aligned to
        # ``explained``; a broadcast (1,d) reference is used as-is.
        if refs.shape[0] == n_explained:
            refs = refs[scored]
        if refs.shape[0] == 0:
            rec["reference_validity_full"] = _na("no searched rows")
            rec["reference_validity_tier1"] = _na("no searched rows")
        else:
            # Same tolerance as the evaluation-point column: scoring the references
            # with no float32 slack while the points beside them get it reported
            # real training flows as invalid. Measured directly, the protocol-matched
            # references are valid at 1.000.
            vr = validity_report(refs, schema, protocol_encoding=schema.protocol_encoding,
                                 feature_steps=quantization_steps(bundle.scaler))
            rec["reference_validity_full"] = _val(vr.valid_rate, n=int(vr.n_rows))
            rec["reference_validity_tier1"] = _val(vr.tier1_rate, n=int(vr.n_rows))

    # ---- impossible mass (magnitude) + top-10 rate on UDP flows -------------
    if schema.protocol_index is None or not schema.tcp_only_indices:
        rec["impossible_mass"] = _na("no protocol split / no tcp_only features")
        rec["top10_impossible"] = _na("no protocol split / no tcp_only features")
    elif attrs is None:
        rec["impossible_mass"] = _na("no attributions")
        rec["top10_impossible"] = _na("no attributions")
    else:
        pidx = schema.protocol_index
        raw_proto = bundle.scaler.inverse_transform(bundle.X_test[explained])[:, pidx]
        is_tcp = np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
        udp_mask = (~is_tcp) & scored          # B2: only searched rows carry attributions
        n_udp = int(udp_mask.sum())
        if n_udp == 0:
            rec["impossible_mass"] = _na("no UDP flows in explained set")
            rec["top10_impossible"] = _na("no UDP flows in explained set")
        else:
            mass, tophit, _mv, _th = impossible_mass(attrs[udp_mask], schema.tcp_only_indices)
            if rank_only:
                rec["impossible_mass"] = _na("path-count: magnitude context-only",
                                             ) | {"context_value": float(mass), "n_udp": n_udp}
            else:
                rec["impossible_mass"] = _val(float(mass), n_udp=n_udp,
                                              footnote="difference-semantics" if diff_footnote else None)
            rec["top10_impossible"] = _val(float(tophit), n_udp=n_udp)

    # ---- RRA@15 on LOIC-UDP flows ------------------------------------------
    rra_set = np.asarray(idx["rra_set"])
    if rra_set.size == 0:
        rec["rra15"] = _na("no LOIC-UDP flows (dataset)")
    elif attrs is None:
        rec["rra15"] = _na("no attributions")
    else:
        rra_mask = np.isin(explained, rra_set) & scored   # B2: only searched rows
        if not rra_mask.any():
            rec["rra15"] = _na("LOIC-UDP flows not in explained set")
        else:
            expert_idx = _resolve_feature_indices(LOIC_UDP_EXPERT, list(bundle.feature_names))
            rec["rra15"] = _val(rra_recall(attrs[rra_mask], expert_idx, k=TOP_K_RRA),
                                n=int(rra_mask.sum()), expert_idx=expert_idx)

    # ---- faithfulness (Pearson + top-k f1 drop) -----------------------------
    anchors = np.asarray(idx["anchors"])
    anc_mask = np.isin(explained, anchors)
    if attrs is None or not anc_mask.any():
        rec["faithfulness_corr"] = _na("no attributions")
        rec["faithfulness_f1drop"] = _na("no attributions")
    elif method_name == "DeepAID":
        rec["faithfulness_corr"] = _na("different model (AE) — context only")
        rec["faithfulness_f1drop"] = _na("different model (AE) — context only")
    else:
        Xa = bundle.X_test[explained][anc_mask].astype(np.float32)
        ya = np.asarray(bundle.y_test)[explained][anc_mask]
        f = faithfulness(wrapper.predict_proba, Xa, ya, attrs[anc_mask],
                         k_values=[5], num_classes=bundle.num_classes)
        corr = f.get("faithfulness_correlation")
        f1d = f.get("f1_drop_k5")
        if rank_only or diff_footnote:
            rec["faithfulness_corr"] = _na(f"{semantics}: context only") | {"context_value": corr}
            rec["faithfulness_f1drop"] = _na(f"{semantics}: context only") | {"context_value": f1d}
        else:
            rec["faithfulness_corr"] = _val(float(corr) if corr == corr else None)
            rec["faithfulness_f1drop"] = _val(float(f1d))

    # ---- latency ------------------------------------------------------------
    lat = {"per_sample_ms": ao.per_sample_ms}
    if "distill_s" in ao.extras:
        lat["distill_s"] = ao.extras["distill_s"]
    rec["latency"] = _val(lat)

    return rec
