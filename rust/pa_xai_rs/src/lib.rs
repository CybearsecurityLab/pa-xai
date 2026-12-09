//! Compiled hot path for PA-XAI: constraint enforcement, the validity predicate,
//! and neighborhood generation.
//!
//! The NumPy implementations in `pa_xai.core` remain the reference. This crate is
//! a drop-in replacement selected by the `PA_XAI_BACKEND` environment variable,
//! and the parity suite compares the two on every shipped schema. If the two ever
//! disagree, the NumPy side is right by definition.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
            PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

mod enforce;
mod generate;
mod schema;
mod validity;

use enforce::enforce_row;
use schema::Schema;
use generate::MIN_ROWS_PER_TASK;
use validity::{validity_row, Tolerances, CATEGORIES, N_CATEGORIES};

fn require_features(got: usize, want: usize, what: &str) -> PyResult<()> {
    if got != want {
        return Err(PyValueError::new_err(format!(
            "{what}: expected {want} features to match the schema, got {got}"
        )));
    }
    Ok(())
}

/// Enforce every constraint on `x` in place.
///
/// `x` must be a C-contiguous float64 array of shape (n_rows, n_features).
#[pyfunction]
#[pyo3(name = "enforce", signature = (x, schema, protocol_value, tcp_label=6.0, udp_label=17.0, icmp_label=1.0))]
fn py_enforce(
    mut x: PyReadwriteArray2<f64>,
    schema: PyRef<'_, Schema>,
    protocol_value: Option<f64>,
    tcp_label: f64,
    udp_label: f64,
    icmp_label: f64,
) -> PyResult<()> {
    let d = schema.n_features;
    require_features(x.shape()[1], d, "enforce")?;
    let s: &Schema = &schema;
    let py = x.py();
    let slice = x
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("enforce: array must be C-contiguous"))?;
    // MIN_ROWS_PER_TASK matters more than it looks: without a floor, a 2000-row
    // neighborhood becomes 2000 single-row tasks and the scheduler plus the
    // cache lines shared across task boundaries cost more than the kernel. On a
    // 64-core box the unfloored version measured 2.2x slower than an 8-thread run.
    py.allow_threads(|| {
        slice
            .par_chunks_mut(d)
            .with_min_len(MIN_ROWS_PER_TASK)
            .for_each(|row| enforce_row(row, s, protocol_value, tcp_label, udp_label, icmp_label));
    });
    Ok(())
}

/// Evaluate the validity predicate over every row of `x`.
///
/// Returns `(per_row_valid, per_row_violations, per_category_masks, categories)`.
/// The caller assembles these into a `ValidityReport`; keeping the assembly in
/// Python means the report's shape is defined in exactly one place.
#[pyfunction]
#[pyo3(signature = (x, schema, rtol=1e-3, atol=1e-6, atol_derived=1e-6,
                    discrete_atol=1e-3, protocol_encoding=None))]
fn validity_masks<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    schema: PyRef<'_, Schema>,
    rtol: f64,
    atol: f64,
    atol_derived: f64,
    discrete_atol: f64,
    protocol_encoding: Option<String>,
) -> PyResult<(
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<bool>>,
    Vec<String>,
)> {
    let d = schema.n_features;
    require_features(x.shape()[1], d, "validity_masks")?;
    let n = x.shape()[0];
    let s: &Schema = &schema;
    let slice = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("validity_masks: array must be C-contiguous"))?;

    let declared = protocol_encoding.unwrap_or_else(|| s.protocol_encoding.clone());
    let encoding = match s.protocol_index {
        Some(pi) => validity::resolve_encoding((0..n).map(|r| slice[r * d + pi]), &declared),
        None => declared,
    };

    let t = Tolerances {
        rtol,
        atol,
        atol_derived,
        discrete_atol,
    };

    let (valid, violations, flags) = py.allow_threads(|| {
        let verdicts: Vec<validity::RowVerdict> = slice
            .par_chunks(d)
            .with_min_len(MIN_ROWS_PER_TASK)
            .map(|row| validity_row(row, s, t, &encoding))
            .collect();

        let mut valid = Vec::with_capacity(n);
        let mut violations = Vec::with_capacity(n);
        // Category-major, so each category's mask is a CONTIGUOUS row on the
        // Python side. Row-major would hand back 13 strided views, and the
        // rollups over them cost more than this whole scan.
        let mut flags = vec![false; N_CATEGORIES * n];
        for (r, v) in verdicts.iter().enumerate() {
            valid.push(!v.flags.iter().any(|&f| f));
            violations.push(v.violations);
            for (c, &f) in v.flags.iter().enumerate() {
                flags[c * n + r] = f;
            }
        }
        (valid, violations, flags)
    });

    let flags_arr = PyArray1::from_vec(py, flags).reshape([N_CATEGORIES, n])?;
    Ok((
        PyArray1::from_vec(py, valid),
        PyArray1::from_vec(py, violations),
        flags_arr,
        CATEGORIES.iter().map(|s| s.to_string()).collect(),
    ))
}

/// Generate a constrained neighborhood around a single anchor flow.
#[pyfunction]
#[pyo3(signature = (x_row, num_samples, sigma, schema, tables,
                    seed, data_min=None, data_range=None, tcp_label=6.0, udp_label=17.0,
                    icmp_label=1.0, pin_discrete=false))]
#[allow(clippy::too_many_arguments)]
fn generate_neighborhood<'py>(
    py: Python<'py>,
    x_row: PyReadonlyArray1<'py, f64>,
    num_samples: usize,
    sigma: PyReadonlyArray1<'py, f64>,
    schema: PyRef<'_, Schema>,
    tables: PyRef<'_, generate::SamplingTables>,
    seed: u64,
    data_min: Option<PyReadonlyArray1<'py, f64>>,
    data_range: Option<PyReadonlyArray1<'py, f64>>,
    tcp_label: f64,
    udp_label: f64,
    icmp_label: f64,
    pin_discrete: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let d = schema.n_features;
    let x = x_row
        .as_slice()
        .map_err(|_| PyValueError::new_err("x_row must be contiguous"))?;
    require_features(x.len(), d, "generate_neighborhood")?;
    let sig = sigma
        .as_slice()
        .map_err(|_| PyValueError::new_err("sigma must be contiguous"))?;
    require_features(sig.len(), d, "generate_neighborhood sigma")?;
    if let Some(max_feature) = tables.max_feature_index() {
        if max_feature >= d {
            return Err(PyValueError::new_err(format!(
                "sampling tables: feature index {max_feature} out of range for {d} features"
            )));
        }
    }

    let (dmin, drange, dsafe);
    let scaler = match (data_min.as_ref(), data_range.as_ref()) {
        (Some(mn), Some(rg)) => {
            dmin = mn
                .as_slice()
                .map_err(|_| PyValueError::new_err("data_min must be contiguous"))?
                .to_vec();
            drange = rg
                .as_slice()
                .map_err(|_| PyValueError::new_err("data_range must be contiguous"))?
                .to_vec();
            require_features(dmin.len(), d, "data_min")?;
            require_features(drange.len(), d, "data_range")?;
            dsafe = drange
                .iter()
                .map(|&v| if v < 1e-12 { 1.0 } else { v })
                .collect::<Vec<f64>>();
            Some(generate::Scaler {
                data_min: &dmin,
                data_range: &drange,
                data_range_safe: &dsafe,
            })
        }
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "data_min and data_range must be supplied together",
            ))
        }
    };

    let s: &Schema = &schema;
    let out = generate::generate(
        x,
        num_samples,
        sig,
        s,
        &tables,
        scaler.as_ref(),
        seed,
        tcp_label,
        udp_label,
        icmp_label,
        pin_discrete,
    );
    Ok(PyArray1::from_vec(py, out).reshape([num_samples, d])?)
}

#[pymodule]
fn pa_xai_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Schema>()?;
    m.add_class::<generate::SamplingTables>()?;
    m.add_function(wrap_pyfunction!(py_enforce, m)?)?;
    m.add_function(wrap_pyfunction!(validity_masks, m)?)?;
    m.add_function(wrap_pyfunction!(generate_neighborhood, m)?)?;
    m.add("CATEGORIES", CATEGORIES.to_vec())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
