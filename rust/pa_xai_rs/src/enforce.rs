//! Constraint enforcement: the eleven steps of ``ConstraintEnforcer.enforce``,
//! fused into a single pass over each row.
//!
//! Every step acts only on values within a single row, so the whole pipeline is
//! row-independent and parallelises over rows. That is also why this is faster
//! than the NumPy original: NumPy makes eleven-plus column-wise passes over the
//! whole matrix, each allocating temporaries, while this touches each row once
//! while it is still in cache.
//!
//! The step ORDER is load-bearing and must not be rearranged. It is chosen so
//! that enforcement is idempotent (discrete rounding and bound clamping run
//! before cross-feature derivation, so derived features are computed from final
//! operands). The reasoning is documented step by step in
//! ``pa_xai/core/constraints.py``; the idempotence test is what guards it.

use crate::schema::{Relation, Schema, COOC_ATOL, DIV_EPS, SENTINEL_ATOL};

/// Round half to even, matching ``numpy.round``. Rust's `f64::round` rounds half
/// away from zero, which differs from NumPy at exact .5 values and would break
/// bit-level parity on discrete features.
#[inline]
fn np_round(x: f64) -> f64 {
    x.round_ties_even()
}

/// Sort three values ascending, matching `numpy.sort`, which orders NaN LAST.
///
/// A plain `<=` network would leave NaN wherever it started, so the NaN ordering
/// is made explicit.
#[inline]
fn sort3(a: f64, b: f64, c: f64) -> (f64, f64, f64) {
    let mut v = [a, b, c];
    // total_cmp orders NaN after every real number, which is numpy's convention.
    v.sort_by(|x, y| x.total_cmp(y));
    (v[0], v[1], v[2])
}

/// `numpy.clip(x, lo, hi)`. NaN propagates: NumPy returns NaN, whereas
/// `f64::max`/`f64::min` would silently substitute a bound.
#[inline]
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x // covers NaN, since both comparisons are false
    }
}

/// `numpy.minimum(a, b)`: NaN propagates rather than being ignored.
#[inline]
fn np_minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else {
        b
    }
}

/// `numpy.maximum(a, b)`: NaN propagates rather than being ignored.
#[inline]
fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

/// Apply every constraint to a single row, in place.
pub fn enforce_row(
    row: &mut [f64],
    s: &Schema,
    protocol_value: Option<f64>,
    tcp_label: f64,
    udp_label: f64,
    icmp_label: f64,
) {
    // 1. Fix protocol column.
    if let (Some(pi), Some(pv)) = (s.protocol_index, protocol_value) {
        row[pi] = pv;
    }

    // 2. Non-negativity.
    for &i in &s.non_negative {
        if row[i] < 0.0 {
            row[i] = 0.0;
        }
    }

    // 3. Discrete rounding (before cross-feature derivation -> idempotent).
    for &i in &s.discrete {
        row[i] = np_round(row[i]);
    }

    // 4. Bounded range clamping, preserving declared sentinels.
    for b in &s.bounded {
        let col = row[b.index];
        let is_sentinel = b
            .sentinels
            .iter()
            .any(|&sv| (col - sv).abs() <= SENTINEL_ATOL);
        if !is_sentinel {
            row[b.index] = np_clip(col, b.lower, b.upper);
        }
    }

    // 5. Hierarchical ordering: sort so min <= mean <= max.
    for &(max_i, mean_i, min_i) in &s.hier {
        let (lo, mid, hi) = sort3(row[min_i], row[mean_i], row[max_i]);
        row[min_i] = lo;
        row[mean_i] = mid;
        row[max_i] = hi;
    }

    // 5b. Re-round discrete columns the sort may have disturbed, then re-clamp
    //     each triple's mean into its re-rounded [min, max].
    if !s.discrete.is_empty() && !s.hier.is_empty() {
        for &i in &s.discrete {
            row[i] = np_round(row[i]);
        }
        for &(max_i, mean_i, min_i) in &s.hier {
            let lo = row[min_i];
            let hi = row[max_i];
            row[mean_i] = np_minimum(np_maximum(row[mean_i], lo), hi);
        }
    }

    // 5c. Co-occurrence: all-or-nothing groups, then antecedent-zero implications.
    for group in &s.all_or_nothing {
        if group.iter().any(|&c| row[c].abs() <= COOC_ATOL) {
            for &c in group {
                row[c] = 0.0;
            }
        }
    }
    for (antecedent, consequents) in &s.implications {
        if row[*antecedent].abs() <= COOC_ATOL {
            for &c in consequents {
                row[c] = 0.0;
            }
        }
    }

    // 6. Std <= range.
    for &(std_i, max_i, min_i) in &s.std_range {
        let range = row[max_i] - row[min_i];
        row[std_i] = np_maximum(np_minimum(row[std_i], range), 0.0);
    }

    // 7. Cross-feature arithmetic.
    for cf in &s.cross {
        let value = match cf.rel {
            Relation::Equal => cf.scale * row[cf.ops[0]],
            Relation::Square => {
                let op = row[cf.ops[0]];
                cf.scale * op * op
            }
            Relation::Ratio => {
                let num = row[cf.ops[0]];
                let den = row[cf.ops[1]];
                if den.abs() > DIV_EPS {
                    cf.scale * num / den
                } else {
                    0.0
                }
            }
            Relation::SumRatio => {
                let a = row[cf.ops[0]];
                let b = row[cf.ops[1]];
                let den = row[cf.ops[2]];
                if den.abs() > DIV_EPS {
                    cf.scale * (a + b) / den
                } else {
                    0.0
                }
            }
        };
        row[cf.derived] = value;
    }

    // 8/9/10/10b. Protocol-gated zeroing.
    //
    // Parity note: Python compares `int(round(protocol_value)) == int(label)`.
    // `round` is banker's rounding, but `int(label)` TRUNCATES toward zero, so
    // the two sides use different conversions and the Rust side must too.
    if let Some(pv) = protocol_value {
        let p = np_round(pv) as i64;
        if !s.tcp_only.is_empty() && p != tcp_label as i64 {
            for &i in &s.tcp_only {
                row[i] = 0.0;
            }
        }
        if !s.udp_only.is_empty() && p != udp_label as i64 {
            for &i in &s.udp_only {
                row[i] = 0.0;
            }
        }
        let is_icmp = p == icmp_label as i64;
        if !s.icmp_only.is_empty() && !is_icmp {
            for &i in &s.icmp_only {
                row[i] = 0.0;
            }
        }
        if !s.connection_only.is_empty() && is_icmp {
            for &i in &s.connection_only {
                row[i] = 0.0;
            }
        }
    }

    // 11. Duplicate feature equality.
    for &(src, dst) in &s.duplicates {
        row[dst] = row[src];
    }
}
