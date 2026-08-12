"""By-NAME schema alignment shared across experiments and explainers.

A :class:`~pa_xai.core.schemas.DatasetSchema` declares its constraints by
feature NAME but applies them by positional INDEX (the enforcer, fuzzer and
validity predicate all index columns).  The *actual* preprocessed data matrix a
model sees may reorder columns or one-hot-expand categoricals (e.g. NSL-KDD's
``protocol_type``/``service``/``flag`` become dozens of indicator columns and
the features are sorted alphabetically), so applying the schema by its own index
order silently mismatches columns.

:func:`align_schema` rebuilds the schema so ``feature_names`` matches the data's
column order.  All constraint *definitions* (by name) are preserved;
``DatasetSchema.__post_init__`` recomputes indices against the data columns and
drops any constraint referencing an absent feature (e.g. NSL-KDD's collapsed
protocol column after one-hot encoding).
"""

from __future__ import annotations

from dataclasses import replace

from pa_xai.core.schemas import DatasetSchema


def align_schema(schema: DatasetSchema, data_feature_names) -> DatasetSchema:
    """Return a copy of ``schema`` whose feature order matches ``data_feature_names``.

    Args:
        schema: The built-in (name-authoritative) DatasetSchema.
        data_feature_names: Ordered column names of the actual data matrix.

    Returns:
        A new DatasetSchema with ``feature_names`` set to ``data_feature_names``;
        constraints whose features are absent from the data are dropped.
    """
    return replace(schema, feature_names=list(data_feature_names))


def alignment_diagnostics(schema: DatasetSchema, data_feature_names) -> dict:
    """Human-readable diff between a schema's declared features and the data's."""
    schema_set = set(schema.feature_names)
    data_set = set(data_feature_names)
    return {
        "n_schema_features": len(schema.feature_names),
        "n_data_features": len(list(data_feature_names)),
        "identical_order": list(schema.feature_names) == list(data_feature_names),
        "schema_only": sorted(schema_set - data_set)[:20],
        "data_only": sorted(data_set - schema_set)[:20],
        "protocol_feature": schema.protocol_feature,
        "protocol_present": (
            schema.protocol_feature in data_set if schema.protocol_feature else False
        ),
    }


def tcp_label_value_for(schema: DatasetSchema) -> int | None:
    """TCP label value to pass to the fuzzer/enforcer for this schema's encoding.

    String-encoded (label-encoded) protocol columns map TCP to 0 (alphabetical
    ``tcp`` after label encoding in NSL-KDD); integer-encoded columns use the
    CICFlowMeter default (6), signalled by returning None.
    """
    return 0 if schema.protocol_encoding == "string" else None
