//! Compiled schema: the index-level constraint data, resolved once on the Python
//! side and handed across the FFI boundary as plain ints and floats.
//!
//! Mirrors the ``init=False`` index fields of ``pa_xai.core.schemas.DatasetSchema``.
//! Nothing here re-derives indices from feature names; name resolution and schema
//! alignment stay in Python, which keeps this crate ignorant of column naming and
//! therefore immune to alignment bugs.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Absolute tolerance below which a value counts as "zero" for the co-occurrence
/// constraints. Must stay identical to ``pa_xai.core.schemas.COOC_ATOL`` — the
/// enforcer and the validity predicate agree on zero-ness by sharing it.
pub const COOC_ATOL: f64 = 1e-6;

/// Denominator magnitude at or below which a derived ratio is defined as 0.0.
/// Matches the enforcer's div-by-zero convention.
pub const DIV_EPS: f64 = 1e-10;

/// Tolerance for recognising a declared sentinel during bounded-range clamping.
/// Matches the hardcoded `1e-6` in ``ConstraintEnforcer.enforce`` step 4.
pub const SENTINEL_ATOL: f64 = 1e-6;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Relation {
    Equal,
    Square,
    Ratio,
    SumRatio,
}

impl Relation {
    fn parse(s: &str) -> PyResult<Self> {
        match s {
            "equal" => Ok(Relation::Equal),
            "square" => Ok(Relation::Square),
            "ratio" => Ok(Relation::Ratio),
            "sum_ratio" => Ok(Relation::SumRatio),
            other => Err(PyValueError::new_err(format!(
                "unknown cross-feature relation: {other:?}"
            ))),
        }
    }

    /// Number of operands the relation consumes.
    fn arity(self) -> usize {
        match self {
            Relation::Equal | Relation::Square => 1,
            Relation::Ratio => 2,
            Relation::SumRatio => 3,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CrossFeature {
    pub derived: usize,
    pub ops: Vec<usize>,
    pub rel: Relation,
    pub scale: f64,
}

/// A bounded-range constraint fused with its sentinel values, so the enforcement
/// loop needs one lookup rather than a bounds list plus a sentinel map.
#[derive(Clone, Debug)]
pub struct Bounded {
    pub index: usize,
    pub lower: f64,
    pub upper: f64,
    pub sentinels: Vec<f64>,
}

#[pyclass(module = "pa_xai_rs")]
#[derive(Clone, Debug)]
pub struct Schema {
    pub n_features: usize,
    pub protocol_index: Option<usize>,
    pub non_negative: Vec<usize>,
    pub discrete: Vec<usize>,
    pub bounded: Vec<Bounded>,
    /// (max, mean, min) — the field order of ``hierarchical_index_triples``.
    pub hier: Vec<(usize, usize, usize)>,
    /// (std, max, min) — the field order of ``std_range_index_triples``.
    pub std_range: Vec<(usize, usize, usize)>,
    pub cross: Vec<CrossFeature>,
    pub tcp_only: Vec<usize>,
    pub udp_only: Vec<usize>,
    pub icmp_only: Vec<usize>,
    pub connection_only: Vec<usize>,
    /// (source, target) — target is overwritten with source.
    pub duplicates: Vec<(usize, usize)>,
    pub all_or_nothing: Vec<Vec<usize>>,
    pub implications: Vec<(usize, Vec<usize>)>,
    pub protocol_encoding: String,
}

fn get_indices(d: &Bound<'_, PyDict>, key: &str, n_features: usize) -> PyResult<Vec<usize>> {
    let v: Vec<usize> = match d.get_item(key)? {
        Some(obj) if !obj.is_none() => obj.extract()?,
        _ => Vec::new(),
    };
    for &i in &v {
        if i >= n_features {
            return Err(PyValueError::new_err(format!(
                "{key}: index {i} out of range for {n_features} features"
            )));
        }
    }
    Ok(v)
}

fn check(i: usize, n: usize, what: &str) -> PyResult<()> {
    if i >= n {
        return Err(PyValueError::new_err(format!(
            "{what}: index {i} out of range for {n} features"
        )));
    }
    Ok(())
}

#[pymethods]
impl Schema {
    /// Build from the plain-data dict produced by ``DatasetSchema._index_dict()``.
    #[staticmethod]
    pub fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<Self> {
        let n_features: usize = d
            .get_item("n_features")?
            .ok_or_else(|| PyValueError::new_err("missing 'n_features'"))?
            .extract()?;

        let protocol_index: Option<usize> = match d.get_item("protocol_index")? {
            Some(obj) if !obj.is_none() => {
                let i: usize = obj.extract()?;
                check(i, n_features, "protocol_index")?;
                Some(i)
            }
            _ => None,
        };

        let mut bounded = Vec::new();
        if let Some(obj) = d.get_item("bounded")? {
            if !obj.is_none() {
                let raw: Vec<(usize, f64, f64, Vec<f64>)> = obj.extract()?;
                for (index, lower, upper, sentinels) in raw {
                    check(index, n_features, "bounded")?;
                    bounded.push(Bounded {
                        index,
                        lower,
                        upper,
                        sentinels,
                    });
                }
            }
        }

        let mut hier = Vec::new();
        if let Some(obj) = d.get_item("hier")? {
            if !obj.is_none() {
                let raw: Vec<(usize, usize, usize)> = obj.extract()?;
                for t in &raw {
                    check(t.0, n_features, "hier")?;
                    check(t.1, n_features, "hier")?;
                    check(t.2, n_features, "hier")?;
                }
                hier = raw;
            }
        }

        let mut std_range = Vec::new();
        if let Some(obj) = d.get_item("std_range")? {
            if !obj.is_none() {
                let raw: Vec<(usize, usize, usize)> = obj.extract()?;
                for t in &raw {
                    check(t.0, n_features, "std_range")?;
                    check(t.1, n_features, "std_range")?;
                    check(t.2, n_features, "std_range")?;
                }
                std_range = raw;
            }
        }

        let mut cross = Vec::new();
        if let Some(obj) = d.get_item("cross")? {
            if !obj.is_none() {
                let raw: Vec<(usize, Vec<usize>, String, f64)> = obj.extract()?;
                for (derived, ops, rel, scale) in raw {
                    check(derived, n_features, "cross")?;
                    let rel = Relation::parse(&rel)?;
                    if ops.len() < rel.arity() {
                        return Err(PyValueError::new_err(format!(
                            "cross-feature relation {rel:?} needs {} operands, got {}",
                            rel.arity(),
                            ops.len()
                        )));
                    }
                    for &o in &ops {
                        check(o, n_features, "cross operand")?;
                    }
                    cross.push(CrossFeature {
                        derived,
                        ops,
                        rel,
                        scale,
                    });
                }
            }
        }

        let mut duplicates = Vec::new();
        if let Some(obj) = d.get_item("duplicates")? {
            if !obj.is_none() {
                let raw: Vec<(usize, usize)> = obj.extract()?;
                for t in &raw {
                    check(t.0, n_features, "duplicates")?;
                    check(t.1, n_features, "duplicates")?;
                }
                duplicates = raw;
            }
        }

        let mut all_or_nothing: Vec<Vec<usize>> = Vec::new();
        if let Some(obj) = d.get_item("all_or_nothing")? {
            if !obj.is_none() {
                let raw: Vec<Vec<usize>> = obj.extract()?;
                for g in &raw {
                    for &i in g {
                        check(i, n_features, "all_or_nothing")?;
                    }
                }
                all_or_nothing = raw;
            }
        }

        let mut implications: Vec<(usize, Vec<usize>)> = Vec::new();
        if let Some(obj) = d.get_item("implications")? {
            if !obj.is_none() {
                let raw: Vec<(usize, Vec<usize>)> = obj.extract()?;
                for (a, cons) in &raw {
                    check(*a, n_features, "implications")?;
                    for &c in cons {
                        check(c, n_features, "implications")?;
                    }
                }
                implications = raw;
            }
        }

        let protocol_encoding: String = match d.get_item("protocol_encoding")? {
            Some(obj) if !obj.is_none() => obj.extract()?,
            _ => "integer".to_string(),
        };

        Ok(Schema {
            n_features,
            protocol_index,
            non_negative: get_indices(d, "non_negative", n_features)?,
            discrete: get_indices(d, "discrete", n_features)?,
            bounded,
            hier,
            std_range,
            cross,
            tcp_only: get_indices(d, "tcp_only", n_features)?,
            udp_only: get_indices(d, "udp_only", n_features)?,
            icmp_only: get_indices(d, "icmp_only", n_features)?,
            connection_only: get_indices(d, "connection_only", n_features)?,
            duplicates,
            all_or_nothing,
            implications,
            protocol_encoding,
        })
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.n_features
    }

    fn __repr__(&self) -> String {
        format!(
            "Schema(n_features={}, protocol_index={:?}, cross={}, hier={}, bounded={})",
            self.n_features,
            self.protocol_index,
            self.cross.len(),
            self.hier.len(),
            self.bounded.len()
        )
    }
}
