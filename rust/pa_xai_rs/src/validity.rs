//! Validity predicate: the read-only mirror of constraint enforcement.
//!
//! Each check corresponds to one enforcement step but never mutates. Category
//! order and tolerance semantics follow ``pa_xai/core/validity.py`` exactly,
//! including which categories count violations per COLUMN and which count them
//! per constraint INSTANCE — the two produce different violations-per-sample
//! distributions and the parity test compares them exactly.

use crate::schema::{Relation, Schema, COOC_ATOL, DIV_EPS};

/// Category slots, in the order the Python module lists them.
pub const CATEGORIES: [&str; 13] = [
    "non_negativity",
    "bounded_range",
    "discrete",
    "tcp_only_zeroing",
    "udp_only_zeroing",
    "icmp_only_zeroing",
    "connection_only_zeroing",
    "duplicate_equality",
    "cooccurrence_all_or_nothing",
    "cooccurrence_implication",
    "hierarchical_order",
    "std_le_range",
    "cross_feature_arithmetic",
];

pub const N_CATEGORIES: usize = CATEGORIES.len();

#[derive(Clone, Copy)]
pub struct Tolerances {
    pub rtol: f64,
    pub atol: f64,
    pub atol_derived: f64,
    pub discrete_atol: f64,
}

/// ``numpy.isclose(a, b)``: |a - b| <= atol + rtol * |b|. The asymmetry is
/// deliberate and matters — the tolerance scales with the SECOND argument.
#[inline]
fn is_close(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    (a - b).abs() <= atol + rtol * b.abs()
}

/// ``numpy.round(x).astype(numpy.int64)``.
///
/// NumPy casts NaN and both infinities to INT64_MIN (with a RuntimeWarning);
/// Rust's `as i64` saturates instead, sending NaN to 0 and +inf to INT64_MAX.
/// Under a label-encoded protocol column TCP is 0, so the saturating cast would
/// silently classify a NaN-protocol row as TCP.
#[inline]
fn np_to_i64(x: f64) -> i64 {
    let r = x.round_ties_even();
    if r.is_nan() || r.is_infinite() {
        i64::MIN
    } else {
        r as i64
    }
}

/// Resolve the protocol label values the predicate compares against.
///
/// Mirrors ``_proto_label_values``: under string (label-encoded) columns only TCP
/// gating is meaningful, and TCP maps to 0; UDP and ICMP stay at their integer
/// sentinels so gates referencing them never fire spuriously.
pub fn proto_label_values(encoding: &str) -> (i64, i64, i64) {
    if encoding == "string" {
        (0, 17, 1)
    } else {
        (6, 17, 1)
    }
}

/// Resolve an "auto" protocol encoding the way ``_row_protocols`` does: if every
/// observed protocol value rounds into {0, 1, 2} the column is label-encoded.
pub fn resolve_encoding(proto_col: impl Iterator<Item = f64>, declared: &str) -> String {
    if declared != "auto" {
        return declared.to_string();
    }
    let mut all_small = true;
    for v in proto_col {
        let r = np_to_i64(v);
        if !(0..=2).contains(&r) {
            all_small = false;
            break;
        }
    }
    if all_small { "string".into() } else { "integer".into() }
}

/// Per-row validity outcome: one flag per category plus the violation count.
pub struct RowVerdict {
    pub flags: [bool; N_CATEGORIES],
    pub violations: i64,
}

/// Evaluate every applicable constraint for one row.
///
/// `encoding` must already be resolved (never "auto"); the caller does that once
/// over the whole protocol column.
pub fn validity_row(row: &[f64], s: &Schema, t: Tolerances, encoding: &str) -> RowVerdict {
    // Categories 0/2/3/4/5/6 count EACH violating column; the rest count each
    // violating constraint instance. Keeping both in one accumulator avoids the
    // two-mutable-closure borrow dance and keeps the distinction explicit.
    struct Acc {
        flags: [bool; N_CATEGORIES],
        violations: i64,
    }
    impl Acc {
        #[inline]
        fn per_col(&mut self, slot: usize, n: i64) {
            if n > 0 {
                self.flags[slot] = true;
                self.violations += n;
            }
        }
        #[inline]
        fn hit(&mut self, slot: usize) {
            self.flags[slot] = true;
            self.violations += 1;
        }
    }
    let mut acc = Acc {
        flags: [false; N_CATEGORIES],
        violations: 0,
    };

    // Non-negativity (per column).
    let n_neg = s
        .non_negative
        .iter()
        .filter(|&&i| row[i] < -t.atol)
        .count() as i64;
    acc.per_col(0, n_neg);

    // Discreteness (per column).
    let n_disc = s
        .discrete
        .iter()
        .filter(|&&i| (row[i] - row[i].round_ties_even()).abs() > t.discrete_atol)
        .count() as i64;
    acc.per_col(2, n_disc);

    // Protocol-gated zeroing (per column), gated on THIS row's protocol.
    if let Some(pi) = s.protocol_index {
        let (tcp_val, udp_val, icmp_val) = proto_label_values(encoding);
        let p = np_to_i64(row[pi]);
        let is_tcp = p == tcp_val;
        let is_udp = p == udp_val;
        let is_icmp = p == icmp_val;

        if !is_tcp {
            let n = s.tcp_only.iter().filter(|&&i| row[i].abs() > t.atol).count() as i64;
            acc.per_col(3, n);
        }
        if !is_udp {
            let n = s.udp_only.iter().filter(|&&i| row[i].abs() > t.atol).count() as i64;
            acc.per_col(4, n);
        }
        if !is_icmp {
            let n = s.icmp_only.iter().filter(|&&i| row[i].abs() > t.atol).count() as i64;
            acc.per_col(5, n);
        }
        if is_icmp {
            let n = s
                .connection_only
                .iter()
                .filter(|&&i| row[i].abs() > t.atol)
                .count() as i64;
            acc.per_col(6, n);
        }
    }

    // Bounded range (one instance per feature).
    for b in &s.bounded {
        let col = row[b.index];
        let mut viol = col < b.lower - t.atol || col > b.upper + t.atol;
        if viol && b.sentinels.iter().any(|&sv| (col - sv).abs() <= t.atol) {
            viol = false;
        }
        if viol {
            acc.hit(1);
        }
    }

    // Duplicate equality.
    for &(src, dst) in &s.duplicates {
        if !is_close(row[dst], row[src], t.rtol, t.atol_derived) {
            acc.hit(7);
        }
    }

    // Co-occurrence: all-or-nothing groups must be entirely zero or entirely not.
    for group in &s.all_or_nothing {
        let mut any_zero = false;
        let mut any_nonzero = false;
        for &c in group {
            if row[c].abs() <= COOC_ATOL {
                any_zero = true;
            } else {
                any_nonzero = true;
            }
        }
        if any_zero && any_nonzero {
            acc.hit(8);
        }
    }
    // Implications: antecedent ~0 forbids a non-zero consequent.
    for (antecedent, consequents) in &s.implications {
        if row[*antecedent].abs() <= COOC_ATOL
            && consequents.iter().any(|&c| row[c].abs() > COOC_ATOL)
        {
            acc.hit(9);
        }
    }

    // Hierarchical ordering.
    for &(max_i, mean_i, min_i) in &s.hier {
        let lo = row[min_i];
        let mid = row[mean_i];
        let hi = row[max_i];
        if mid < lo - t.atol || hi < mid - t.atol {
            acc.hit(10);
        }
    }

    // Std <= range.
    for &(std_i, max_i, min_i) in &s.std_range {
        let range = row[max_i] - row[min_i];
        let std = row[std_i];
        if std < -t.atol || std > range + t.atol {
            acc.hit(11);
        }
    }

    // Cross-feature arithmetic.
    for cf in &s.cross {
        let expected = match cf.rel {
            Relation::Equal => cf.scale * row[cf.ops[0]],
            Relation::Square => {
                let op = row[cf.ops[0]];
                cf.scale * op * op
            }
            Relation::Ratio => {
                let den = row[cf.ops[1]];
                if den.abs() > DIV_EPS {
                    cf.scale * row[cf.ops[0]] / den
                } else {
                    0.0
                }
            }
            Relation::SumRatio => {
                let den = row[cf.ops[2]];
                if den.abs() > DIV_EPS {
                    cf.scale * (row[cf.ops[0]] + row[cf.ops[1]]) / den
                } else {
                    0.0
                }
            }
        };
        if !is_close(row[cf.derived], expected, t.rtol, t.atol_derived) {
            acc.hit(12);
        }
    }

    RowVerdict {
        flags: acc.flags,
        violations: acc.violations,
    }
}
