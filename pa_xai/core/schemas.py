"""Dataset schemas for PA-XAI: protocol-aware feature metadata for NIDS datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Protocol integer encodings (as used by CICFlowMeter)
TCP_PROTOCOL_INT: int = 6
UDP_PROTOCOL_INT: int = 17
ICMP_PROTOCOL_INT: int = 1

# Sentinel set for string-encoded protocol detection:
# NSL-KDD encodes protocol_type as 0=tcp, 1=udp, 2=icmp after label encoding
_STRING_ENCODED_PROTOCOL_SENTINEL: set[int] = {0, 1, 2}

# Absolute tolerance below which a value is treated as "zero" for the M3
# co-occurrence constraints (all-or-nothing groups and antecedent-zero
# implications).  Deliberately a FIXED module constant — shared verbatim by the
# enforcer (constraints.py) and the validity predicate (validity.py) — so the
# two always agree on which entries count as zero, independent of the caller's
# general-purpose ``atol``.  1e-6 absorbs benign float noise while sitting far
# below the smallest non-zero physical count/length in any shipped schema.
COOC_ATOL: float = 1e-6


@dataclass(frozen=True)
class HierarchicalConstraint:
    """Represents the constraint max_feature >= mean_feature >= min_feature.

    Attributes:
        max_feature: Name of the maximum-value feature.
        mean_feature: Name of the mean-value feature.
        min_feature: Name of the minimum-value feature.
    """

    max_feature: str
    mean_feature: str
    min_feature: str


@dataclass(frozen=True)
class BoundedRangeConstraint:
    """Clamps a feature to [lower, upper], optionally admitting sentinel values.

    ``sentinels`` are discrete out-of-band values that are physically valid in
    addition to the ``[lower, upper]`` interval.  CICFlowMeter, for instance,
    writes ``-1`` into ``Init_Win_bytes_*`` when the field is undefined (no TCP
    window observed); ~29-49% of real benign flows carry it, so a plain
    ``[0, 65535]`` bound would (wrongly) flag them invalid.  The validity
    predicate treats a value equal (within atol) to any sentinel as satisfying
    the bound; the enforcer preserves sentinel-valued entries instead of
    clipping them.
    """
    feature: str
    lower: float
    upper: float
    sentinels: tuple[float, ...] = ()


@dataclass(frozen=True)
class CrossFeatureConstraint:
    """Enforces arithmetic relationships between features.

    Relations (``scale`` multiplies the reconstructed value, default 1.0):
      - "ratio": derived = scale * operands[0] / operands[1]
      - "sum_ratio": derived = scale * (operands[0] + operands[1]) / operands[2]
      - "square": derived = scale * operands[0] ** 2
      - "equal": derived = scale * operands[0]

    ``scale`` exists because CICFlowMeter reports *rates* per SECOND while its
    time operand (Flow Duration) is in MICROSECONDS: e.g.
    ``Flow Bytes/s = 1e6 * (fwd_bytes + bwd_bytes) / flow_duration_us``.
    Omitting the 1e6 makes the reconstruction off by exactly 1e6 and real
    benign traffic fails the constraint.
    """
    derived_feature: str
    relation: str
    operands: list[str]
    scale: float = 1.0


@dataclass(frozen=True)
class StdRangeConstraint:
    """Enforces std <= max - min for a statistical group."""
    std_feature: str
    max_feature: str
    min_feature: str


@dataclass(frozen=True)
class AllOrNothingConstraint:
    """M3 co-occurrence: a group of features that are jointly zero or jointly
    non-zero (never a mix of the two).

    Expresses joint-presence invariants a single BoundedRange / Hierarchical /
    CrossFeature constraint cannot: e.g. CICFlowMeter's three forward *bulk*
    features (Bytes/Bulk, Packets/Bulk, Bulk Rate) are either all zero (the
    common case — no bulk transfer was observed) or all populated together;
    a partially-populated bulk group is physically impossible.

    Enforcement (see ConstraintEnforcer): the only data-free, idempotent,
    magnitude-preserving repair is to ZERO THE WHOLE GROUP when ANY member is
    already ~0.  A group whose members are all non-zero is left untouched.  This
    biases an inconsistent group toward the empty state (never fabricates a
    magnitude) and is exactly the predicate the validity checker enforces, so
    enforcer and predicate agree by construction.

    Attributes:
        features: The group of feature names.  Order is irrelevant; at least two
            members must resolve for the constraint to be active.
    """

    features: tuple[str, ...]


@dataclass(frozen=True)
class ImplicationZeroConstraint:
    """M3 co-occurrence: ``antecedent == 0  =>  every consequent == 0``.

    A logical implication among features.  Canonical use is *directional
    emptiness*: if a flow carried zero forward packets
    (``Total Fwd Packets == 0``) then every forward per-packet statistic
    (Fwd Packet Length Max/Min/Mean/Std, Total Length of Fwd Packets, ...) must
    also be zero — there were no packets to measure.

    Enforcement is naturally idempotent: mask the rows whose ``antecedent`` is
    ~0 and set the consequents to 0 (a second pass is a no-op).  The antecedent
    itself is only READ, never written, so implications never fight the
    discrete/bounded steps that shape the antecedent.

    Attributes:
        antecedent: The trigger feature; when it is ~0 the implication fires.
        consequents: Features forced to 0 when the antecedent is ~0.  At least
            one must resolve for the constraint to be active.
    """

    antecedent: str
    consequents: tuple[str, ...]


@dataclass
class DatasetSchema:
    """Metadata schema for a network intrusion detection dataset.

    Attributes:
        name: Human-readable dataset identifier.
        feature_names: Ordered list of feature column names.
        protocol_feature: Name of the protocol column, or None if absent.
        non_negative_features: Features that are physically non-negative.
        tcp_only_features: Features that are only meaningful for TCP flows.
        discrete_features: Features with discrete/categorical values.
        hierarchical_constraints: List of max >= mean >= min constraints.
        protocol_encoding: One of "integer", "string", or "auto".

    Computed attributes (set in __post_init__):
        protocol_index: Index of protocol_feature in feature_names, or None.
        non_negative_indices: Indices of non_negative_features.
        tcp_only_indices: Indices of tcp_only_features.
        discrete_indices: Indices of discrete_features.
        hierarchical_index_triples: List of (max_idx, mean_idx, min_idx) tuples.
    """

    # Init fields
    name: str
    feature_names: list[str]
    protocol_feature: Optional[str]
    non_negative_features: list[str]
    tcp_only_features: list[str]
    discrete_features: list[str]
    hierarchical_constraints: list[HierarchicalConstraint]
    protocol_encoding: str
    bounded_range_constraints: list[BoundedRangeConstraint] = field(default_factory=list)
    cross_feature_constraints: list[CrossFeatureConstraint] = field(default_factory=list)
    std_range_constraints: list[StdRangeConstraint] = field(default_factory=list)
    udp_only_features: list[str] = field(default_factory=list)
    icmp_only_features: list[str] = field(default_factory=list)
    connection_only_features: list[str] = field(default_factory=list)
    duplicate_features: list[tuple[str, str]] = field(default_factory=list)
    all_or_nothing_constraints: list[AllOrNothingConstraint] = field(default_factory=list)
    implication_zero_constraints: list[ImplicationZeroConstraint] = field(default_factory=list)

    # Computed fields
    protocol_index: Optional[int] = field(init=False)
    non_negative_indices: list[int] = field(init=False)
    tcp_only_indices: list[int] = field(init=False)
    discrete_indices: list[int] = field(init=False)
    hierarchical_index_triples: list[tuple[int, int, int]] = field(init=False)
    bounded_range_index_bounds: list[tuple[int, float, float]] = field(init=False)
    bounded_range_sentinels: dict[int, tuple[float, ...]] = field(init=False)
    cross_feature_index_tuples: list[tuple] = field(init=False)
    std_range_index_triples: list[tuple[int, int, int]] = field(init=False)
    udp_only_indices: list[int] = field(init=False)
    icmp_only_indices: list[int] = field(init=False)
    connection_only_indices: list[int] = field(init=False)
    duplicate_index_pairs: list[tuple[int, int]] = field(init=False)
    all_or_nothing_index_groups: list[tuple[int, ...]] = field(init=False)
    implication_zero_index_tuples: list[tuple[int, tuple[int, ...]]] = field(init=False)

    def __post_init__(self) -> None:
        valid_encodings = {"integer", "string", "auto"}
        if self.protocol_encoding not in valid_encodings:
            raise ValueError(
                f"protocol_encoding must be one of {valid_encodings!r}, "
                f"got {self.protocol_encoding!r}"
            )

        fn = self.feature_names
        idx = {name: i for i, name in enumerate(fn)}

        self.protocol_index = idx.get(self.protocol_feature) if self.protocol_feature else None
        self.non_negative_indices = [idx[f] for f in self.non_negative_features if f in idx]
        self.tcp_only_indices = [idx[f] for f in self.tcp_only_features if f in idx]
        self.discrete_indices = [idx[f] for f in self.discrete_features if f in idx]
        self.hierarchical_index_triples = [
            (idx[hc.max_feature], idx[hc.mean_feature], idx[hc.min_feature])
            for hc in self.hierarchical_constraints
            if hc.max_feature in idx and hc.mean_feature in idx and hc.min_feature in idx
        ]
        self.bounded_range_index_bounds = [
            (idx[brc.feature], brc.lower, brc.upper)
            for brc in self.bounded_range_constraints
            if brc.feature in idx
        ]
        self.bounded_range_sentinels = {
            idx[brc.feature]: tuple(brc.sentinels)
            for brc in self.bounded_range_constraints
            if brc.feature in idx and brc.sentinels
        }
        self.cross_feature_index_tuples = []
        for cfc in self.cross_feature_constraints:
            if cfc.derived_feature not in idx:
                continue
            operand_indices = [idx[op] for op in cfc.operands if op in idx]
            if len(operand_indices) == len(cfc.operands):
                self.cross_feature_index_tuples.append(
                    (idx[cfc.derived_feature], operand_indices, cfc.relation, cfc.scale)
                )
        self.std_range_index_triples = [
            (idx[src.std_feature], idx[src.max_feature], idx[src.min_feature])
            for src in self.std_range_constraints
            if src.std_feature in idx and src.max_feature in idx and src.min_feature in idx
        ]
        self.udp_only_indices = [idx[f] for f in self.udp_only_features if f in idx]
        self.icmp_only_indices = [idx[f] for f in self.icmp_only_features if f in idx]
        self.connection_only_indices = [idx[f] for f in self.connection_only_features if f in idx]
        self.duplicate_index_pairs = [
            (idx[a], idx[b])
            for a, b in self.duplicate_features
            if a in idx and b in idx
        ]
        # M3 co-occurrence: resolve only present feature names (guarding missing
        # ones exactly like the constraints above).  An all-or-nothing group
        # needs >= 2 resolvable members to be meaningful; an implication needs a
        # resolvable antecedent and >= 1 resolvable consequent.
        self.all_or_nothing_index_groups = []
        for aon in self.all_or_nothing_constraints:
            members = tuple(idx[f] for f in aon.features if f in idx)
            if len(members) >= 2:
                self.all_or_nothing_index_groups.append(members)
        self.implication_zero_index_tuples = []
        for imp in self.implication_zero_constraints:
            if imp.antecedent not in idx:
                continue
            cons = tuple(idx[c] for c in imp.consequents if c in idx)
            if cons:
                self.implication_zero_index_tuples.append((idx[imp.antecedent], cons))

    def index_dict(self) -> dict:
        """Plain-data view of the resolved constraint indices.

        Feature names are already resolved to column indices at this point, so the
        result contains only ints, floats and strings.  This is what crosses into
        the compiled backend: name resolution and schema alignment stay here, which
        keeps the compiled side ignorant of column naming and therefore unable to
        introduce an alignment bug of its own.
        """
        return {
            "n_features": len(self.feature_names),
            "protocol_index": self.protocol_index,
            "protocol_encoding": self.protocol_encoding,
            "non_negative": [int(i) for i in self.non_negative_indices],
            "discrete": [int(i) for i in self.discrete_indices],
            "bounded": [
                (
                    int(feat_i),
                    float(lower),
                    float(upper),
                    [float(s) for s in self.bounded_range_sentinels.get(feat_i, ())],
                )
                for feat_i, lower, upper in self.bounded_range_index_bounds
            ],
            "hier": [
                (int(a), int(b), int(c)) for a, b, c in self.hierarchical_index_triples
            ],
            "std_range": [
                (int(a), int(b), int(c)) for a, b, c in self.std_range_index_triples
            ],
            "cross": [
                (int(derived), [int(o) for o in ops], str(relation), float(scale))
                for derived, ops, relation, scale in self.cross_feature_index_tuples
            ],
            "tcp_only": [int(i) for i in self.tcp_only_indices],
            "udp_only": [int(i) for i in self.udp_only_indices],
            "icmp_only": [int(i) for i in self.icmp_only_indices],
            "connection_only": [int(i) for i in self.connection_only_indices],
            "duplicates": [(int(a), int(b)) for a, b in self.duplicate_index_pairs],
            "all_or_nothing": [
                [int(i) for i in group] for group in self.all_or_nothing_index_groups
            ],
            "implications": [
                (int(a), [int(c) for c in cons])
                for a, cons in self.implication_zero_index_tuples
            ],
        }


def detect_protocol_encoding(
    row: np.ndarray,
    protocol_feature: str,
    feature_names: list[str],
) -> str:
    """Heuristically detect whether the protocol column uses integer or string encoding.

    CICFlowMeter datasets use integer protocol numbers (TCP=6, UDP=17, ICMP=1).
    NSL-KDD and UNSW-NB15 native use string-encoded protocols (tcp, udp, icmp)
    which after label-encoding map to small integers {0, 1, 2}.

    A protocol value in {0, 1, 2} is treated as string-encoded; otherwise integer.

    Args:
        row: A single sample as a 1-D numpy array.
        protocol_feature: The name of the protocol column.
        feature_names: Ordered list of feature names matching row indices.

    Returns:
        "integer" or "string"
    """
    idx = {name: i for i, name in enumerate(feature_names)}
    proto_idx = idx.get(protocol_feature)
    if proto_idx is None:
        return "integer"

    proto_val = float(row[proto_idx])
    if proto_val in _STRING_ENCODED_PROTOCOL_SENTINEL:
        return "string"
    return "integer"


def _is_tcp(protocol_value: float, encoding: str, tcp_int: int = TCP_PROTOCOL_INT) -> bool:
    """Return True if the given protocol value represents TCP.

    Args:
        protocol_value: Numeric value of the protocol feature.
        encoding: "integer" or "string" encoding mode.
        tcp_int: The integer value for TCP (default 6).
    """
    if encoding == "integer":
        return int(protocol_value) == tcp_int
    # string encoding: TCP maps to 0 after label encoding (alphabetical: tcp < udp)
    return int(protocol_value) == 0


# ---------------------------------------------------------------------------
# CIC-IDS-2017
# ---------------------------------------------------------------------------

_CIC_2017_FEATURES = [
    "Destination Port", "Protocol", "Flow Duration",
    "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# Recalibrated from 200k real benign CIC-IDS-2017 flows: every listed flag
# feature is 0 on 100% of non-TCP benign rows.  Init_Win_bytes_forward/backward
# are DELIBERATELY EXCLUDED — they carry the CICFlowMeter -1 "undefined" sentinel
# (not 0) on non-TCP flows, so protocol-gated zeroing to 0 would corrupt them.
_CIC_2017_TCP_ONLY = [
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count",
]

_CIC_2017_NON_NEGATIVE = [
    "Flow Duration",
    "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

_CIC_2017_DISCRETE = [
    "Destination Port", "Protocol",
    "Total Fwd Packets", "Total Backward Packets",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count",
    "Subflow Fwd Packets", "Subflow Bwd Packets",
    "act_data_pkt_fwd",
]

_CIC_2017_HIERARCHICAL = [
    HierarchicalConstraint("Fwd Packet Length Max", "Fwd Packet Length Mean", "Fwd Packet Length Min"),
    HierarchicalConstraint("Bwd Packet Length Max", "Bwd Packet Length Mean", "Bwd Packet Length Min"),
    HierarchicalConstraint("Max Packet Length", "Packet Length Mean", "Min Packet Length"),
    HierarchicalConstraint("Flow IAT Max", "Flow IAT Mean", "Flow IAT Min"),
    HierarchicalConstraint("Fwd IAT Max", "Fwd IAT Mean", "Fwd IAT Min"),
    HierarchicalConstraint("Bwd IAT Max", "Bwd IAT Mean", "Bwd IAT Min"),
    HierarchicalConstraint("Active Max", "Active Mean", "Active Min"),
    HierarchicalConstraint("Idle Max", "Idle Mean", "Idle Min"),
]

# Init_Win_bytes_* admit the CICFlowMeter -1 "undefined" sentinel in addition to
# the 16-bit window range; ~44%/58% of benign rows carry -1 (validated on 200k).
_CIC_2017_BOUNDED_RANGE = [
    # A flow record exists because packets were observed, so a record with zero
    # forward packets describes nothing. Measured across three independent
    # captures and 25.4 million real flows (CIC-IDS-2017 5,661,486;
    # CSE-CIC-IDS2018 16,232,943; UNSW-NB15 CICFlowMeter export 3,540,241) the
    # minimum is 1 and no flow carries 0; see min_packet_invariant.json. Without
    # this the all-zeros gradient reference passes the feature-level check, and
    # the audit scores a vector that no capture could produce as a valid flow.
    BoundedRangeConstraint("Total Fwd Packets", 1.0, float("inf")),
    BoundedRangeConstraint("Destination Port", 0.0, 65535.0),
    BoundedRangeConstraint("Init_Win_bytes_forward", 0.0, 65535.0, sentinels=(-1.0,)),
    BoundedRangeConstraint("Init_Win_bytes_backward", 0.0, 65535.0, sentinels=(-1.0,)),
]

# Flow *rates* are per-second while Flow Duration is in MICROSECONDS, so the
# reconstruction carries scale=1e6 (validated: recovers >=99% benign vs ~0-12%
# without it).
_CIC_2017_CROSS_FEATURE = [
    CrossFeatureConstraint("Flow Bytes/s", "sum_ratio", ["Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Flow Packets/s", "sum_ratio", ["Total Fwd Packets", "Total Backward Packets", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Fwd Packets/s", "ratio", ["Total Fwd Packets", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Bwd Packets/s", "ratio", ["Total Backward Packets", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Packet Length Variance", "square", ["Packet Length Std"]),
    CrossFeatureConstraint("Subflow Fwd Packets", "equal", ["Total Fwd Packets"]),
    CrossFeatureConstraint("Subflow Fwd Bytes", "equal", ["Total Length of Fwd Packets"]),
    CrossFeatureConstraint("Subflow Bwd Packets", "equal", ["Total Backward Packets"]),
    CrossFeatureConstraint("Subflow Bwd Bytes", "equal", ["Total Length of Bwd Packets"]),
]

# "Idle Std" DROPPED: CICFlowMeter reports Idle Std >> (Idle Max - Idle Min) on
# ~1.5% of benign rows (p99 overshoot ~1e13, i.e. a genuine tool inconsistency,
# not float noise), below the 99.5% keep gate.  The other std<=range triples all
# hold on >=99.8% of benign flows.
_CIC_2017_STD_RANGE = [
    StdRangeConstraint("Fwd Packet Length Std", "Fwd Packet Length Max", "Fwd Packet Length Min"),
    StdRangeConstraint("Bwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min"),
    StdRangeConstraint("Packet Length Std", "Max Packet Length", "Min Packet Length"),
    StdRangeConstraint("Flow IAT Std", "Flow IAT Max", "Flow IAT Min"),
    StdRangeConstraint("Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min"),
    StdRangeConstraint("Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min"),
    StdRangeConstraint("Active Std", "Active Max", "Active Min"),
]

# M3 co-occurrence (validated on 2,273,097 real benign CIC-IDS-2017 flows, all
# satisfied at 100.0000%):
#   * The three Fwd / three Bwd bulk features are jointly zero or jointly
#     non-zero (benign traffic almost never populates a bulk group, and never
#     populates one partially).
#   * Zero packets in a direction => that direction's per-packet length stats
#     AND total length are zero (nothing to measure).  Total Length of Fwd/Bwd
#     Packets is included as a consequent; the co-occurrence step runs BEFORE
#     cross-feature derivation so Flow Bytes/s and Subflow *Bytes recompute from
#     the zeroed operand (idempotent).
_CIC_2017_ALL_OR_NOTHING = [
    AllOrNothingConstraint(("Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate")),
    AllOrNothingConstraint(("Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate")),
]
_CIC_2017_IMPLICATION_ZERO = [
    ImplicationZeroConstraint(
        "Total Fwd Packets",
        ("Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
         "Fwd Packet Length Std", "Total Length of Fwd Packets"),
    ),
    ImplicationZeroConstraint(
        "Total Backward Packets",
        ("Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
         "Bwd Packet Length Std", "Total Length of Bwd Packets"),
    ),
]

CIC_IDS_2017 = DatasetSchema(
    name="CIC-IDS-2017",
    feature_names=_CIC_2017_FEATURES,
    protocol_feature="Protocol",
    non_negative_features=_CIC_2017_NON_NEGATIVE,
    tcp_only_features=_CIC_2017_TCP_ONLY,
    discrete_features=_CIC_2017_DISCRETE,
    hierarchical_constraints=_CIC_2017_HIERARCHICAL,
    protocol_encoding="integer",
    bounded_range_constraints=_CIC_2017_BOUNDED_RANGE,
    cross_feature_constraints=_CIC_2017_CROSS_FEATURE,
    std_range_constraints=_CIC_2017_STD_RANGE,
    duplicate_features=[("Fwd Header Length", "Fwd Header Length.1")],
    all_or_nothing_constraints=_CIC_2017_ALL_OR_NOTHING,
    implication_zero_constraints=_CIC_2017_IMPLICATION_ZERO,
)


# ---------------------------------------------------------------------------
# CSE-CIC-IDS2018
# ---------------------------------------------------------------------------

_CIC_2018_FEATURES = [
    "Dst Port", "Protocol", "Flow Duration",
    "Tot Fwd Pkts", "Tot Bwd Pkts",
    "TotLen Fwd Pkts", "TotLen Bwd Pkts",
    "Fwd Pkt Len Max", "Fwd Pkt Len Min", "Fwd Pkt Len Mean", "Fwd Pkt Len Std",
    "Bwd Pkt Len Max", "Bwd Pkt Len Min", "Bwd Pkt Len Mean", "Bwd Pkt Len Std",
    "Flow Byts/s", "Flow Pkts/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Tot", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Tot", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Len", "Bwd Header Len",
    "Fwd Pkts/s", "Bwd Pkts/s",
    "Pkt Len Min", "Pkt Len Max", "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
    "FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt", "ACK Flag Cnt", "URG Flag Cnt",
    "CWE Flag Count", "ECE Flag Cnt",
    "Down/Up Ratio", "Pkt Size Avg", "Fwd Seg Size Avg", "Bwd Seg Size Avg",
    "Fwd Byts/b Avg", "Fwd Pkts/b Avg", "Fwd Blk Rate Avg",
    "Bwd Byts/b Avg", "Bwd Pkts/b Avg", "Bwd Blk Rate Avg",
    "Subflow Fwd Pkts", "Subflow Fwd Byts", "Subflow Bwd Pkts", "Subflow Bwd Byts",
    "Init Fwd Win Byts", "Init Bwd Win Byts",
    "Fwd Act Data Pkts", "Fwd Seg Size Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# Recalibrated on 200k real benign CSE-CIC-IDS2018 flows (see CIC-2017 note):
# flag features are 0 on 100% of non-TCP benign rows; Init Fwd/Bwd Win Byts
# EXCLUDED (they carry the -1 sentinel on non-TCP flows, not 0).
_CIC_2018_TCP_ONLY = [
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt", "ACK Flag Cnt", "URG Flag Cnt",
    "CWE Flag Count", "ECE Flag Cnt",
]

_CIC_2018_NON_NEGATIVE = [
    "Flow Duration",
    "Tot Fwd Pkts", "Tot Bwd Pkts",
    "TotLen Fwd Pkts", "TotLen Bwd Pkts",
    "Fwd Pkt Len Max", "Fwd Pkt Len Min", "Fwd Pkt Len Mean", "Fwd Pkt Len Std",
    "Bwd Pkt Len Max", "Bwd Pkt Len Min", "Bwd Pkt Len Mean", "Bwd Pkt Len Std",
    "Flow Byts/s", "Flow Pkts/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Tot", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Tot", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Len", "Bwd Header Len",
    "Fwd Pkts/s", "Bwd Pkts/s",
    "Pkt Len Min", "Pkt Len Max", "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
    "FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt", "ACK Flag Cnt", "URG Flag Cnt",
    "CWE Flag Count", "ECE Flag Cnt",
    "Down/Up Ratio", "Pkt Size Avg", "Fwd Seg Size Avg", "Bwd Seg Size Avg",
    "Fwd Byts/b Avg", "Fwd Pkts/b Avg", "Fwd Blk Rate Avg",
    "Bwd Byts/b Avg", "Bwd Pkts/b Avg", "Bwd Blk Rate Avg",
    "Subflow Fwd Pkts", "Subflow Fwd Byts", "Subflow Bwd Pkts", "Subflow Bwd Byts",
    "Fwd Act Data Pkts", "Fwd Seg Size Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

_CIC_2018_DISCRETE = [
    "Dst Port", "Protocol",
    "Tot Fwd Pkts", "Tot Bwd Pkts",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt", "ACK Flag Cnt", "URG Flag Cnt",
    "CWE Flag Count", "ECE Flag Cnt",
    "Subflow Fwd Pkts", "Subflow Bwd Pkts",
    "Fwd Act Data Pkts",
]

_CIC_2018_HIERARCHICAL = [
    HierarchicalConstraint("Fwd Pkt Len Max", "Fwd Pkt Len Mean", "Fwd Pkt Len Min"),
    HierarchicalConstraint("Bwd Pkt Len Max", "Bwd Pkt Len Mean", "Bwd Pkt Len Min"),
    HierarchicalConstraint("Pkt Len Max", "Pkt Len Mean", "Pkt Len Min"),
    HierarchicalConstraint("Flow IAT Max", "Flow IAT Mean", "Flow IAT Min"),
    HierarchicalConstraint("Fwd IAT Max", "Fwd IAT Mean", "Fwd IAT Min"),
    HierarchicalConstraint("Bwd IAT Max", "Bwd IAT Mean", "Bwd IAT Min"),
    HierarchicalConstraint("Active Max", "Active Mean", "Active Min"),
    HierarchicalConstraint("Idle Max", "Idle Mean", "Idle Min"),
]

# Init Fwd/Bwd Win Byts admit the -1 sentinel (~28%/48% of benign carry it).
_CIC_2018_BOUNDED_RANGE = [
    # A flow record exists because packets were observed, so a record with zero
    # forward packets describes nothing. Measured across three independent
    # captures and 25.4 million real flows (CIC-IDS-2017 5,661,486;
    # CSE-CIC-IDS2018 16,232,943; UNSW-NB15 CICFlowMeter export 3,540,241) the
    # minimum is 1 and no flow carries 0; see min_packet_invariant.json. Without
    # this the all-zeros gradient reference passes the feature-level check, and
    # the audit scores a vector that no capture could produce as a valid flow.
    BoundedRangeConstraint("Tot Fwd Pkts", 1.0, float("inf")),
    BoundedRangeConstraint("Dst Port", 0.0, 65535.0),
    BoundedRangeConstraint("Init Fwd Win Byts", 0.0, 65535.0, sentinels=(-1.0,)),
    BoundedRangeConstraint("Init Bwd Win Byts", 0.0, 65535.0, sentinels=(-1.0,)),
]

# Per-second rates over a microsecond Flow Duration -> scale=1e6 (validated:
# recovers >=99.95% benign).
_CIC_2018_CROSS_FEATURE = [
    CrossFeatureConstraint("Flow Byts/s", "sum_ratio", ["TotLen Fwd Pkts", "TotLen Bwd Pkts", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Flow Pkts/s", "sum_ratio", ["Tot Fwd Pkts", "Tot Bwd Pkts", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Fwd Pkts/s", "ratio", ["Tot Fwd Pkts", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Bwd Pkts/s", "ratio", ["Tot Bwd Pkts", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Pkt Len Var", "square", ["Pkt Len Std"]),
    CrossFeatureConstraint("Subflow Fwd Pkts", "equal", ["Tot Fwd Pkts"]),
    CrossFeatureConstraint("Subflow Fwd Byts", "equal", ["TotLen Fwd Pkts"]),
    CrossFeatureConstraint("Subflow Bwd Pkts", "equal", ["Tot Bwd Pkts"]),
    CrossFeatureConstraint("Subflow Bwd Byts", "equal", ["TotLen Bwd Pkts"]),
]

# "Flow IAT Std", "Fwd IAT Std", "Idle Std" DROPPED: CICFlowMeter reports these
# > (max-min) on 0.8-2.0% of benign rows (genuine tool inconsistency, p99
# overshoot ~1e12-1e13), below the 99.5% keep gate.  Retained triples hold on
# >=99.76% of benign flows.
_CIC_2018_STD_RANGE = [
    StdRangeConstraint("Fwd Pkt Len Std", "Fwd Pkt Len Max", "Fwd Pkt Len Min"),
    StdRangeConstraint("Bwd Pkt Len Std", "Bwd Pkt Len Max", "Bwd Pkt Len Min"),
    StdRangeConstraint("Pkt Len Std", "Pkt Len Max", "Pkt Len Min"),
    StdRangeConstraint("Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min"),
    StdRangeConstraint("Active Std", "Active Max", "Active Min"),
]

# M3 co-occurrence (validated on 762,384 real benign CSE-CIC-IDS2018 flows, all
# satisfied at 100.0000%).  Same two families as CIC-2017 with this dataset's
# abbreviated feature names.
_CIC_2018_ALL_OR_NOTHING = [
    AllOrNothingConstraint(("Fwd Byts/b Avg", "Fwd Pkts/b Avg", "Fwd Blk Rate Avg")),
    AllOrNothingConstraint(("Bwd Byts/b Avg", "Bwd Pkts/b Avg", "Bwd Blk Rate Avg")),
]
_CIC_2018_IMPLICATION_ZERO = [
    ImplicationZeroConstraint(
        "Tot Fwd Pkts",
        ("Fwd Pkt Len Max", "Fwd Pkt Len Min", "Fwd Pkt Len Mean",
         "Fwd Pkt Len Std", "TotLen Fwd Pkts"),
    ),
    ImplicationZeroConstraint(
        "Tot Bwd Pkts",
        ("Bwd Pkt Len Max", "Bwd Pkt Len Min", "Bwd Pkt Len Mean",
         "Bwd Pkt Len Std", "TotLen Bwd Pkts"),
    ),
]

CSE_CIC_IDS2018 = DatasetSchema(
    name="CSE-CIC-IDS2018",
    feature_names=_CIC_2018_FEATURES,
    protocol_feature="Protocol",
    non_negative_features=_CIC_2018_NON_NEGATIVE,
    tcp_only_features=_CIC_2018_TCP_ONLY,
    discrete_features=_CIC_2018_DISCRETE,
    hierarchical_constraints=_CIC_2018_HIERARCHICAL,
    protocol_encoding="integer",
    bounded_range_constraints=_CIC_2018_BOUNDED_RANGE,
    cross_feature_constraints=_CIC_2018_CROSS_FEATURE,
    std_range_constraints=_CIC_2018_STD_RANGE,
    all_or_nothing_constraints=_CIC_2018_ALL_OR_NOTHING,
    implication_zero_constraints=_CIC_2018_IMPLICATION_ZERO,
)


# ---------------------------------------------------------------------------
# NSL-KDD
# ---------------------------------------------------------------------------

_NSL_KDD_FEATURES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login",
    "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

_NSL_KDD_NON_NEGATIVE = [
    "duration",
    "src_bytes", "dst_bytes", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "num_compromised",
    "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

_NSL_KDD_DISCRETE = [
    "protocol_type", "service", "flag",
    "land", "wrong_fragment", "urgent",
    "num_failed_logins", "logged_in",
    "root_shell", "su_attempted",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login",
    "count", "srv_count",
    "dst_host_count", "dst_host_srv_count",
]

_NSL_KDD_BOUNDED_RANGE = [
    BoundedRangeConstraint("serror_rate", 0.0, 1.0),
    BoundedRangeConstraint("srv_serror_rate", 0.0, 1.0),
    BoundedRangeConstraint("rerror_rate", 0.0, 1.0),
    BoundedRangeConstraint("srv_rerror_rate", 0.0, 1.0),
    BoundedRangeConstraint("same_srv_rate", 0.0, 1.0),
    BoundedRangeConstraint("diff_srv_rate", 0.0, 1.0),
    BoundedRangeConstraint("srv_diff_host_rate", 0.0, 1.0),
    BoundedRangeConstraint("dst_host_same_srv_rate", 0.0, 1.0),
    BoundedRangeConstraint("dst_host_diff_srv_rate", 0.0, 1.0),
    BoundedRangeConstraint("dst_host_same_src_port_rate", 0.0, 1.0),
    BoundedRangeConstraint("dst_host_srv_diff_host_rate", 0.0, 1.0),
    BoundedRangeConstraint("dst_host_serror_rate", 0.0, 1.0),
    BoundedRangeConstraint("dst_host_srv_serror_rate", 0.0, 1.0),
    BoundedRangeConstraint("dst_host_rerror_rate", 0.0, 1.0),
    BoundedRangeConstraint("dst_host_srv_rerror_rate", 0.0, 1.0),
    BoundedRangeConstraint("land", 0.0, 1.0),
    BoundedRangeConstraint("logged_in", 0.0, 1.0),
    BoundedRangeConstraint("root_shell", 0.0, 1.0),
    BoundedRangeConstraint("su_attempted", 0.0, 1.0),
    BoundedRangeConstraint("is_host_login", 0.0, 1.0),
    BoundedRangeConstraint("is_guest_login", 0.0, 1.0),
]

_NSL_KDD_CONNECTION_ONLY = [
    "num_failed_logins", "logged_in", "root_shell", "su_attempted",
    "num_shells", "num_access_files",
]

NSL_KDD = DatasetSchema(
    name="NSL-KDD",
    feature_names=_NSL_KDD_FEATURES,
    protocol_feature="protocol_type",
    non_negative_features=_NSL_KDD_NON_NEGATIVE,
    tcp_only_features=["urgent"],
    discrete_features=_NSL_KDD_DISCRETE,
    hierarchical_constraints=[],
    protocol_encoding="string",
    bounded_range_constraints=_NSL_KDD_BOUNDED_RANGE,
    connection_only_features=_NSL_KDD_CONNECTION_ONLY,
)


# ---------------------------------------------------------------------------
# UNSW-NB15 Native (Argus/Bro)
# ---------------------------------------------------------------------------

_UNSW_NATIVE_FEATURES = [
    "dur", "proto", "service", "state",
    "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt",
    "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin",
    "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd",
    "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports", "Srcport", "Dstport",
]

_UNSW_NATIVE_TCP_ONLY = [
    "swin", "stcpb", "dtcpb", "dwin",
    "tcprtt", "synack", "ackdat",
]

_UNSW_NATIVE_NON_NEGATIVE = [
    "dur",
    "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt",
    "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin",
    "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "ct_ftp_cmd",
    "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "Srcport", "Dstport",
]

_UNSW_NATIVE_DISCRETE = [
    "proto", "service", "state",
    "spkts", "dpkts",
    "sloss", "dloss",
    "swin", "dwin",
    "trans_depth",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd",
    "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports", "Srcport", "Dstport",
]

_UNSW_NATIVE_BOUNDED_RANGE = [
    BoundedRangeConstraint("sttl", 0.0, 255.0),
    BoundedRangeConstraint("dttl", 0.0, 255.0),
    BoundedRangeConstraint("swin", 0.0, 65535.0),
    BoundedRangeConstraint("dwin", 0.0, 65535.0),
    BoundedRangeConstraint("Srcport", 0.0, 65535.0),
    BoundedRangeConstraint("Dstport", 0.0, 65535.0),
    BoundedRangeConstraint("is_ftp_login", 0.0, 1.0),
    BoundedRangeConstraint("is_sm_ips_ports", 0.0, 1.0),
]

_UNSW_NATIVE_CONNECTION_ONLY = [
    "trans_depth", "response_body_len", "is_ftp_login",
    "ct_ftp_cmd", "ct_flw_http_mthd",
]

UNSW_NB15_NATIVE = DatasetSchema(
    name="UNSW-NB15-Native",
    feature_names=_UNSW_NATIVE_FEATURES,
    protocol_feature="proto",
    non_negative_features=_UNSW_NATIVE_NON_NEGATIVE,
    tcp_only_features=_UNSW_NATIVE_TCP_ONLY,
    discrete_features=_UNSW_NATIVE_DISCRETE,
    hierarchical_constraints=[],
    protocol_encoding="string",
    bounded_range_constraints=_UNSW_NATIVE_BOUNDED_RANGE,
    connection_only_features=_UNSW_NATIVE_CONNECTION_ONLY,
)


# ---------------------------------------------------------------------------
# UNSW-NB15 CICFlowMeter
# ---------------------------------------------------------------------------

_UNSW_CIC_FEATURES = [
    "Protocol", "Flow Duration",
    "Total Fwd Packet", "Total Bwd packets",
    "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s",
    "Packet Length Min", "Packet Length Max", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWR Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Fwd Segment Size Avg", "Bwd Segment Size Avg",
    "Fwd Bytes/Bulk Avg", "Fwd Packet/Bulk Avg", "Fwd Bulk Rate Avg",
    "Bwd Bytes/Bulk Avg", "Bwd Packet/Bulk Avg", "Bwd Bulk Rate Avg",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "FWD Init Win Bytes", "Bwd Init Win Bytes",
    "Fwd Act Data Pkts", "Fwd Seg Size Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

_UNSW_CIC_TCP_ONLY = [
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWR Flag Count", "ECE Flag Count",
    "FWD Init Win Bytes", "Bwd Init Win Bytes",
]

_UNSW_CIC_NON_NEGATIVE = [
    "Flow Duration",
    "Total Fwd Packet", "Total Bwd packets",
    "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s",
    "Packet Length Min", "Packet Length Max", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWR Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Fwd Segment Size Avg", "Bwd Segment Size Avg",
    "Fwd Bytes/Bulk Avg", "Fwd Packet/Bulk Avg", "Fwd Bulk Rate Avg",
    "Bwd Bytes/Bulk Avg", "Bwd Packet/Bulk Avg", "Bwd Bulk Rate Avg",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Fwd Act Data Pkts", "Fwd Seg Size Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

_UNSW_CIC_DISCRETE = [
    "Protocol",
    "Total Fwd Packet", "Total Bwd packets",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWR Flag Count", "ECE Flag Count",
    "Subflow Fwd Packets", "Subflow Bwd Packets",
    "Fwd Act Data Pkts",
]

_UNSW_CIC_HIERARCHICAL = [
    HierarchicalConstraint("Fwd Packet Length Max", "Fwd Packet Length Mean", "Fwd Packet Length Min"),
    HierarchicalConstraint("Bwd Packet Length Max", "Bwd Packet Length Mean", "Bwd Packet Length Min"),
    HierarchicalConstraint("Packet Length Max", "Packet Length Mean", "Packet Length Min"),
    HierarchicalConstraint("Flow IAT Max", "Flow IAT Mean", "Flow IAT Min"),
    HierarchicalConstraint("Fwd IAT Max", "Fwd IAT Mean", "Fwd IAT Min"),
    HierarchicalConstraint("Bwd IAT Max", "Bwd IAT Mean", "Bwd IAT Min"),
    HierarchicalConstraint("Active Max", "Active Mean", "Active Min"),
    HierarchicalConstraint("Idle Max", "Idle Mean", "Idle Min"),
]

_UNSW_CIC_BOUNDED_RANGE = [
    # A flow record exists because packets were observed, so a record with zero
    # forward packets describes nothing. Measured across three independent
    # captures and 25.4 million real flows (CIC-IDS-2017 5,661,486;
    # CSE-CIC-IDS2018 16,232,943; UNSW-NB15 CICFlowMeter export 3,540,241) the
    # minimum is 1 and no flow carries 0; see min_packet_invariant.json. Without
    # this the all-zeros gradient reference passes the feature-level check, and
    # the audit scores a vector that no capture could produce as a valid flow.
    BoundedRangeConstraint("Total Fwd Packet", 1.0, float("inf")),
    BoundedRangeConstraint("FWD Init Win Bytes", 0.0, 65535.0),
    BoundedRangeConstraint("Bwd Init Win Bytes", 0.0, 65535.0),
]

# Per-second rates over microsecond Flow Duration -> scale=1e6 (validated:
# recovers 100% benign).  The four Subflow==Total "equal" constraints are
# DROPPED: in this dataset's CICFlowMeter build the Subflow columns are NOT
# copies of the Total columns (they match on only 2-47% of benign rows), so
# asserting equality would fail real benign traffic.
_UNSW_CIC_CROSS_FEATURE = [
    CrossFeatureConstraint("Flow Bytes/s", "sum_ratio", ["Total Length of Fwd Packet", "Total Length of Bwd Packet", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Flow Packets/s", "sum_ratio", ["Total Fwd Packet", "Total Bwd packets", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Fwd Packets/s", "ratio", ["Total Fwd Packet", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Bwd Packets/s", "ratio", ["Total Bwd packets", "Flow Duration"], scale=1e6),
    CrossFeatureConstraint("Packet Length Variance", "square", ["Packet Length Std"]),
]

_UNSW_CIC_STD_RANGE = [
    StdRangeConstraint("Fwd Packet Length Std", "Fwd Packet Length Max", "Fwd Packet Length Min"),
    StdRangeConstraint("Bwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min"),
    StdRangeConstraint("Packet Length Std", "Packet Length Max", "Packet Length Min"),
    StdRangeConstraint("Flow IAT Std", "Flow IAT Max", "Flow IAT Min"),
    StdRangeConstraint("Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min"),
    StdRangeConstraint("Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min"),
    StdRangeConstraint("Active Std", "Active Max", "Active Min"),
    StdRangeConstraint("Idle Std", "Idle Max", "Idle Min"),
]

# M3 co-occurrence (validated on 358,332 real benign UNSW-NB15-CICFlowMeter
# flows, all satisfied at 100.0000%).  Note: unlike CIC-2017/2018, the four
# Subflow==Total "equal" cross-feature constraints were DROPPED for this
# dataset's build, but the directional-emptiness implication onto Total Length
# of Fwd/Bwd Packet still holds exactly, so it is shipped here too.
_UNSW_CIC_ALL_OR_NOTHING = [
    AllOrNothingConstraint(("Fwd Bytes/Bulk Avg", "Fwd Packet/Bulk Avg", "Fwd Bulk Rate Avg")),
    AllOrNothingConstraint(("Bwd Bytes/Bulk Avg", "Bwd Packet/Bulk Avg", "Bwd Bulk Rate Avg")),
]
_UNSW_CIC_IMPLICATION_ZERO = [
    ImplicationZeroConstraint(
        "Total Fwd Packet",
        ("Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
         "Fwd Packet Length Std", "Total Length of Fwd Packet"),
    ),
    ImplicationZeroConstraint(
        "Total Bwd packets",
        ("Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
         "Bwd Packet Length Std", "Total Length of Bwd Packet"),
    ),
]

UNSW_NB15_CIC = DatasetSchema(
    name="UNSW-NB15-CICFlowMeter",
    feature_names=_UNSW_CIC_FEATURES,
    protocol_feature="Protocol",
    non_negative_features=_UNSW_CIC_NON_NEGATIVE,
    tcp_only_features=_UNSW_CIC_TCP_ONLY,
    discrete_features=_UNSW_CIC_DISCRETE,
    hierarchical_constraints=_UNSW_CIC_HIERARCHICAL,
    protocol_encoding="integer",
    bounded_range_constraints=_UNSW_CIC_BOUNDED_RANGE,
    cross_feature_constraints=_UNSW_CIC_CROSS_FEATURE,
    std_range_constraints=_UNSW_CIC_STD_RANGE,
    all_or_nothing_constraints=_UNSW_CIC_ALL_OR_NOTHING,
    implication_zero_constraints=_UNSW_CIC_IMPLICATION_ZERO,
)


# ---------------------------------------------------------------------------
# CIC-IIoT-2025 (per-device windowed traffic/log aggregate)
# ---------------------------------------------------------------------------
#
# Structure differs fundamentally from the CICFlowMeter families above: each
# row is a *per-device time-window aggregate* (avg/max/min/std of packet-level
# fields plus event counts), NOT a single bidirectional flow.  Consequences for
# the schema:
#   * No single-protocol column.  A window mixes TCP/UDP/ICMP (the raw
#     ``network_protocols_*`` fields are LISTS), so protocol-gated zeroing does
#     not apply and ``protocol_feature`` is None.  TCP-flag counts legitimately
#     appear in benign windows, so gating them to zero would fail real traffic.
#   * No per-flow derived arithmetic (Flow Bytes/s = (fwd+bwd)/dur etc.).  The
#     window aggregates are not algebraic functions of other columns, so NO
#     cross_feature_arithmetic constraints are declared — asserting them would
#     reproduce the CIC-flow miscalibration where real benign rows failed.
# The physically-guaranteed invariants that survive on real benign IoT rows are
# the statistical-group orderings (max>=avg>=min), std<=range, non-negativity of
# physical quantities, bounded packet-field ranges, and integrality of counts —
# all validated at 100% on real benign rows before shipping.

_CIC_IIOT_2025_FEATURES = [
    "log_data-ranges_avg", "log_data-ranges_max", "log_data-ranges_min", "log_data-ranges_std_deviation",
    "log_data-types_count", "log_interval-messages", "log_messages_count",
    "network_fragmentation-score", "network_fragmented-packets",
    "network_header-length_avg", "network_header-length_max", "network_header-length_min", "network_header-length_std_deviation",
    "network_interval-packets",
    "network_ip-flags_avg", "network_ip-flags_max", "network_ip-flags_min", "network_ip-flags_std_deviation",
    "network_ip-length_avg", "network_ip-length_max", "network_ip-length_min", "network_ip-length_std_deviation",
    "network_ips_all_count", "network_ips_dst_count", "network_ips_src_count",
    "network_macs_all_count", "network_macs_dst_count", "network_macs_src_count",
    "network_mss_avg", "network_mss_max", "network_mss_min", "network_mss_std_deviation",
    "network_packet-size_avg", "network_packet-size_max", "network_packet-size_min", "network_packet-size_std_deviation",
    "network_packets_all_count", "network_packets_dst_count", "network_packets_src_count",
    "network_payload-length_avg", "network_payload-length_max", "network_payload-length_min", "network_payload-length_std_deviation",
    "network_ports_all_count", "network_ports_dst_count", "network_ports_src_count",
    "network_protocols_all_count", "network_protocols_dst_count", "network_protocols_src_count",
    "network_tcp-flags-ack_count", "network_tcp-flags-fin_count", "network_tcp-flags-psh_count",
    "network_tcp-flags-rst_count", "network_tcp-flags-syn_count", "network_tcp-flags-urg_count",
    "network_tcp-flags_avg", "network_tcp-flags_max", "network_tcp-flags_min", "network_tcp-flags_std_deviation",
    "network_time-delta_avg", "network_time-delta_max", "network_time-delta_min", "network_time-delta_std_deviation",
    "network_ttl_avg", "network_ttl_max", "network_ttl_min", "network_ttl_std_deviation",
    "network_window-size_avg", "network_window-size_max", "network_window-size_min", "network_window-size_std_deviation",
]

# Physically non-negative quantities.  Excludes the log data-range group and the
# inter-arrival time-delta group (avg/max/min can be negative: sensor readings
# and clock skew), keeping only their std (always >= 0).
_CIC_IIOT_2025_NON_NEGATIVE = [
    "log_data-ranges_std_deviation",
    "log_data-types_count", "log_interval-messages", "log_messages_count",
    "network_fragmentation-score", "network_fragmented-packets",
    "network_header-length_avg", "network_header-length_max", "network_header-length_min", "network_header-length_std_deviation",
    "network_interval-packets",
    "network_ip-flags_avg", "network_ip-flags_max", "network_ip-flags_min", "network_ip-flags_std_deviation",
    "network_ip-length_avg", "network_ip-length_max", "network_ip-length_min", "network_ip-length_std_deviation",
    "network_ips_all_count", "network_ips_dst_count", "network_ips_src_count",
    "network_macs_all_count", "network_macs_dst_count", "network_macs_src_count",
    "network_mss_avg", "network_mss_max", "network_mss_min", "network_mss_std_deviation",
    "network_packet-size_avg", "network_packet-size_max", "network_packet-size_min", "network_packet-size_std_deviation",
    "network_packets_all_count", "network_packets_dst_count", "network_packets_src_count",
    "network_payload-length_avg", "network_payload-length_max", "network_payload-length_min", "network_payload-length_std_deviation",
    "network_ports_all_count", "network_ports_dst_count", "network_ports_src_count",
    "network_protocols_all_count", "network_protocols_dst_count", "network_protocols_src_count",
    "network_tcp-flags-ack_count", "network_tcp-flags-fin_count", "network_tcp-flags-psh_count",
    "network_tcp-flags-rst_count", "network_tcp-flags-syn_count", "network_tcp-flags-urg_count",
    "network_tcp-flags_avg", "network_tcp-flags_max", "network_tcp-flags_min", "network_tcp-flags_std_deviation",
    "network_time-delta_std_deviation",
    "network_ttl_avg", "network_ttl_max", "network_ttl_min", "network_ttl_std_deviation",
    "network_window-size_avg", "network_window-size_max", "network_window-size_min", "network_window-size_std_deviation",
]

# Integer-valued discrete features. Restricted to fields whose GLOBAL max stays
# below ~16k so the pipeline's float32 storage of the MinMax-scaled value still
# round-trips to an integer (validated: raw float64 integrality holds for every
# candidate, but high-volume counters — packet/flag counts up to ~1.5M, window
# size up to 65535 — lose integer precision under float32 and are deliberately
# EXCLUDED rather than flagged as false violations of real flood traffic).
_CIC_IIOT_2025_DISCRETE = [
    "log_data-types_count", "log_messages_count",
    "network_header-length_max", "network_header-length_min",
    "network_ip-flags_max", "network_ip-flags_min",
    "network_ip-length_max", "network_ip-length_min",
    "network_ips_all_count", "network_ips_dst_count", "network_ips_src_count",
    "network_macs_all_count", "network_macs_dst_count", "network_macs_src_count",
    "network_mss_max", "network_mss_min",
    "network_packet-size_max", "network_packet-size_min",
    "network_payload-length_max", "network_payload-length_min",
    "network_protocols_all_count", "network_protocols_dst_count", "network_protocols_src_count",
    "network_tcp-flags-urg_count",
    "network_tcp-flags_max", "network_tcp-flags_min",
    "network_ttl_max", "network_ttl_min",
]

# max >= avg >= min for every statistical group in the window aggregate.
_CIC_IIOT_2025_HIERARCHICAL = [
    HierarchicalConstraint("log_data-ranges_max", "log_data-ranges_avg", "log_data-ranges_min"),
    HierarchicalConstraint("network_header-length_max", "network_header-length_avg", "network_header-length_min"),
    HierarchicalConstraint("network_ip-flags_max", "network_ip-flags_avg", "network_ip-flags_min"),
    HierarchicalConstraint("network_ip-length_max", "network_ip-length_avg", "network_ip-length_min"),
    HierarchicalConstraint("network_mss_max", "network_mss_avg", "network_mss_min"),
    HierarchicalConstraint("network_packet-size_max", "network_packet-size_avg", "network_packet-size_min"),
    HierarchicalConstraint("network_payload-length_max", "network_payload-length_avg", "network_payload-length_min"),
    HierarchicalConstraint("network_tcp-flags_max", "network_tcp-flags_avg", "network_tcp-flags_min"),
    HierarchicalConstraint("network_time-delta_max", "network_time-delta_avg", "network_time-delta_min"),
    HierarchicalConstraint("network_ttl_max", "network_ttl_avg", "network_ttl_min"),
    HierarchicalConstraint("network_window-size_max", "network_window-size_avg", "network_window-size_min"),
]

# std <= (max - min) for every statistical group.
_CIC_IIOT_2025_STD_RANGE = [
    StdRangeConstraint("log_data-ranges_std_deviation", "log_data-ranges_max", "log_data-ranges_min"),
    StdRangeConstraint("network_header-length_std_deviation", "network_header-length_max", "network_header-length_min"),
    StdRangeConstraint("network_ip-flags_std_deviation", "network_ip-flags_max", "network_ip-flags_min"),
    StdRangeConstraint("network_ip-length_std_deviation", "network_ip-length_max", "network_ip-length_min"),
    StdRangeConstraint("network_mss_std_deviation", "network_mss_max", "network_mss_min"),
    StdRangeConstraint("network_packet-size_std_deviation", "network_packet-size_max", "network_packet-size_min"),
    StdRangeConstraint("network_payload-length_std_deviation", "network_payload-length_max", "network_payload-length_min"),
    StdRangeConstraint("network_tcp-flags_std_deviation", "network_tcp-flags_max", "network_tcp-flags_min"),
    StdRangeConstraint("network_time-delta_std_deviation", "network_time-delta_max", "network_time-delta_min"),
    StdRangeConstraint("network_ttl_std_deviation", "network_ttl_max", "network_ttl_min"),
    StdRangeConstraint("network_window-size_std_deviation", "network_window-size_max", "network_window-size_min"),
]

# Bounded packet-header fields: TTL is 1 byte [0,255]; TCP window/MSS are 16-bit
# [0,65535]; IP flags are a 3-bit field [0,7].  All validated 100% on benign.
_CIC_IIOT_2025_BOUNDED_RANGE = [
    BoundedRangeConstraint("network_ttl_avg", 0.0, 255.0),
    BoundedRangeConstraint("network_ttl_max", 0.0, 255.0),
    BoundedRangeConstraint("network_ttl_min", 0.0, 255.0),
    BoundedRangeConstraint("network_window-size_avg", 0.0, 65535.0),
    BoundedRangeConstraint("network_window-size_max", 0.0, 65535.0),
    BoundedRangeConstraint("network_window-size_min", 0.0, 65535.0),
    BoundedRangeConstraint("network_mss_avg", 0.0, 65535.0),
    BoundedRangeConstraint("network_mss_max", 0.0, 65535.0),
    BoundedRangeConstraint("network_mss_min", 0.0, 65535.0),
    BoundedRangeConstraint("network_ip-flags_avg", 0.0, 7.0),
    BoundedRangeConstraint("network_ip-flags_max", 0.0, 7.0),
    BoundedRangeConstraint("network_ip-flags_min", 0.0, 7.0),
    # NOTE: network_fragmentation-score is NOT bounded [0,1]. It reads 0 on all
    # benign traffic but reaches >13 under fragmentation attacks, so a [0,1] bound
    # would be over-fit to benign and would wrongly flag real attack traffic.
]

# M3 co-occurrence (validated on 400,672 real benign CIC-IIoT-2025 windows).
# These per-window aggregates admit two families the CICFlowMeter bulk/
# directional invariants do not map onto:
#   * All-or-nothing for the TCP-only measurement groups (MSS and TCP window
#     size): a window is either all-TCP-quiet (whole stat group ~0) or it saw
#     TCP options (whole group populated).  Kept: MSS 99.5141%, window-size
#     99.6785% (>= 99.5% gate).
#   * Implication: no TCP-flag activity in the window (network_tcp-flags_max==0)
#     => the tcp-flags avg/min/std AND all six per-flag counts are 0 (100.0000%).
#     This is NOT redundant with hierarchical/std (which cover only avg/max/min/
#     std): it additionally ties in the six *_count features.
#
# All-or-nothing groups are the *presence* triple {avg, max, min} ONLY — the
# std_deviation is DELIBERATELY EXCLUDED.  std==0 is a physically valid state
# (a window whose packets all share one value, so max==min) that does NOT mean
# the group is empty; including std made the enforcer collapse such valid
# windows to zero and broke enforce() idempotence (step 6 clamps std->0 when
# max==min, which then re-triggered the all-or-nothing zeroing on the next
# pass).  std is already governed by the std<=range constraint.  Re-measured on
# all 400,672 real benign windows with std excluded:
#   * network_mss {avg,max,min}          = 100.0000%  (a HARD invariant; the
#     0.4859% that failed the 4-tuple were exactly the std~0-with-others>0 rows)
#   * network_window-size {avg,max,min}  =  99.8677%  (marginal statistical
#     prior kept per PI decision; residual 0.1323% are legitimate TCP
#     zero-window / flow-control packets giving min==0 while avg,max>0 — paper
#     discloses this ~0.13% benign false-invalid floor)
# DROPPED (below gate or vacuous) — see the M3 report:
#   * All-or-nothing network_tcp-flags avg/max/min/std: 99.4322% (< 99.5%).
#   * All-or-nothing network_packets / network_protocols src/dst/all: 85.9771%.
#   * All-or-nothing network_ips / _macs / _ports src/dst/all: 100% but VACUOUS
#     (a window always has >= 1 IP/MAC/port, so they are never jointly zero and
#     the constraint can never discriminate) — not shipped.
_CIC_IIOT_2025_ALL_OR_NOTHING = [
    AllOrNothingConstraint((
        "network_mss_avg", "network_mss_max", "network_mss_min",
    )),
    AllOrNothingConstraint((
        "network_window-size_avg", "network_window-size_max", "network_window-size_min",
    )),
]
_CIC_IIOT_2025_IMPLICATION_ZERO = [
    ImplicationZeroConstraint(
        "network_tcp-flags_max",
        ("network_tcp-flags_avg", "network_tcp-flags_min", "network_tcp-flags_std_deviation",
         "network_tcp-flags-ack_count", "network_tcp-flags-fin_count",
         "network_tcp-flags-psh_count", "network_tcp-flags-rst_count",
         "network_tcp-flags-syn_count", "network_tcp-flags-urg_count"),
    ),
]

CIC_IIOT_2025 = DatasetSchema(
    name="CIC-IIoT-2025",
    feature_names=_CIC_IIOT_2025_FEATURES,
    protocol_feature=None,
    non_negative_features=_CIC_IIOT_2025_NON_NEGATIVE,
    tcp_only_features=[],
    discrete_features=_CIC_IIOT_2025_DISCRETE,
    hierarchical_constraints=_CIC_IIOT_2025_HIERARCHICAL,
    protocol_encoding="integer",
    bounded_range_constraints=_CIC_IIOT_2025_BOUNDED_RANGE,
    std_range_constraints=_CIC_IIOT_2025_STD_RANGE,
    all_or_nothing_constraints=_CIC_IIOT_2025_ALL_OR_NOTHING,
    implication_zero_constraints=_CIC_IIOT_2025_IMPLICATION_ZERO,
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

BUILTIN_SCHEMAS: dict[str, DatasetSchema] = {
    CIC_IDS_2017.name: CIC_IDS_2017,
    CSE_CIC_IDS2018.name: CSE_CIC_IDS2018,
    CIC_IIOT_2025.name: CIC_IIOT_2025,
    NSL_KDD.name: NSL_KDD,
    UNSW_NB15_NATIVE.name: UNSW_NB15_NATIVE,
    UNSW_NB15_CIC.name: UNSW_NB15_CIC,
}


def get_schema(name: str) -> DatasetSchema:
    """Look up a built-in schema by name.

    Args:
        name: The schema name (e.g. "CIC-IDS-2017").

    Returns:
        The corresponding DatasetSchema instance.

    Raises:
        KeyError: If the name is not a known built-in schema.
    """
    if name not in BUILTIN_SCHEMAS:
        raise KeyError(
            f"Unknown schema {name!r}. Available schemas: {list(BUILTIN_SCHEMAS.keys())}"
        )
    return BUILTIN_SCHEMAS[name]
