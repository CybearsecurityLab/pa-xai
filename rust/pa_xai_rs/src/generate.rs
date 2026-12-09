//! Fused neighborhood generation: conditioned marginal sampling plus grouped
//! constraint enforcement in one parallel pass.
//!
//! The Python original loops in the interpreter over (protocol group x discrete
//! feature) issuing one `np.random.choice` per pair, then copies each protocol
//! group out of the matrix and back in for enforcement. Both disappear here: the
//! discrete draws happen inline per row, and enforcement runs on the row in place
//! with no group extraction.
//!
//! Randomness comes from an explicit `seed` rather than global NumPy state, so a
//! neighborhood is reproducible from its recorded seed alone. Each row derives
//! its own stream from that seed, which is what lets the whole pass parallelise
//! while staying deterministic: row `r` produces the same values no matter how
//! the rows are scheduled across threads. The stream differs from NumPy's, so
//! generated neighborhoods are compared distributionally rather than bit-for-bit.

use std::collections::HashMap;

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use rand::distributions::{Distribution, Uniform};
use rand::SeedableRng;
use rand_distr::StandardNormal;
use rand_pcg::Pcg64;
use rayon::prelude::*;

use crate::enforce::enforce_row;
use crate::schema::Schema;

/// Rows below this count are generated serially; the thread hand-off costs more
/// than the work for a small neighborhood.
const PARALLEL_ROW_THRESHOLD: usize = 256;

/// Minimum rows per rayon task. Without a floor, 2000 single-row tasks spend
/// more time in the scheduler than in the kernel, and adjacent rows share cache
/// lines across thread boundaries.
pub const MIN_ROWS_PER_TASK: usize = 128;

/// Odd 64-bit constant (the golden-ratio mix used by SplitMix64) for deriving a
/// distinct, well-separated stream per row from the one user-facing seed.
const STREAM_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;

/// One discrete feature's empirical pool, with its index sampler prebuilt.
struct Pool {
    feature: usize,
    values: Vec<f64>,
    index: Uniform<usize>,
}

/// The sampling pools, built ONCE per fuzzer and held on the Rust side.
///
/// These are large: the protocol column plus every discrete feature's observed
/// values, over the whole training split (millions of f64 for the bigger
/// datasets). Passing them per call would copy all of it across the FFI boundary
/// for every anchor, which costs far more than the sampling itself - measured at
/// roughly 480 ms per neighborhood against 10 ms for the NumPy original.
/// Building them once and borrowing per call is what makes the compiled sampler
/// worth having.
///
/// They are built from NumPy arrays directly rather than Python lists: a
/// `tolist()` round trip on a 500k-row pool allocates millions of boxed Python
/// floats for pyo3 to immediately unbox again, measured at 511 ms per fuzzer.
#[pyclass(module = "pa_xai_rs")]
pub struct SamplingTables {
    protocol_values: Vec<f64>,
    protocol_index: Option<Uniform<usize>>,
    /// protocol key -> position in `groups`.
    lookup: HashMap<i64, usize>,
    groups: Vec<Vec<Pool>>,
}

#[pymethods]
impl SamplingTables {
    #[new]
    #[pyo3(signature = (protocol_values, discrete))]
    fn new(
        protocol_values: PyReadonlyArray1<'_, f64>,
        discrete: Vec<(i64, Vec<(usize, PyReadonlyArray1<'_, f64>)>)>,
    ) -> PyResult<Self> {
        let protocol_values = protocol_values.as_slice()?.to_vec();
        let protocol_index = if protocol_values.is_empty() {
            None
        } else {
            Some(Uniform::new(0usize, protocol_values.len()))
        };

        let mut lookup = HashMap::with_capacity(discrete.len());
        let mut groups = Vec::with_capacity(discrete.len());
        for (key, feats) in discrete {
            let mut pools = Vec::with_capacity(feats.len());
            for (feature, values) in feats {
                let values = values.as_slice()?.to_vec();
                if values.is_empty() {
                    continue;
                }
                let index = Uniform::new(0usize, values.len());
                pools.push(Pool {
                    feature,
                    values,
                    index,
                });
            }
            lookup.insert(key, groups.len());
            groups.push(pools);
        }

        Ok(SamplingTables {
            protocol_values,
            protocol_index,
            lookup,
            groups,
        })
    }

    /// Number of protocol observations backing the categorical draw.
    #[getter]
    fn n_protocol_values(&self) -> usize {
        self.protocol_values.len()
    }

    /// Number of protocol groups with discrete distributions attached.
    #[getter]
    fn n_groups(&self) -> usize {
        self.groups.len()
    }

    /// Highest feature index referenced by any pool, for bounds validation.
    #[getter]
    pub fn max_feature_index(&self) -> Option<usize> {
        self.groups
            .iter()
            .flat_map(|g| g.iter().map(|p| p.feature))
            .max()
    }
}

/// Optional MinMax scaler parameters. When present, the neighborhood is
/// generated in scaled space, enforced in raw physical units, and returned in
/// scaled space, exactly as the deployed pipeline does. Protocol invariants are
/// defined on raw values and MinMax scaling does not commute with them.
pub struct Scaler<'a> {
    pub data_min: &'a [f64],
    pub data_range: &'a [f64],
    /// `data_range` with degenerate entries replaced by 1.0, for safe division.
    pub data_range_safe: &'a [f64],
}

/// Populate and enforce one row. `r == 0` is the anchor, perturbed by nothing.
#[allow(clippy::too_many_arguments)]
fn fill_row(
    row: &mut [f64],
    r: usize,
    x_row: &[f64],
    sigma: &[f64],
    cont: &[usize],
    s: &Schema,
    tables: &SamplingTables,
    scaler: Option<&Scaler>,
    seed: u64,
    tcp_label: f64,
    udp_label: f64,
    icmp_label: f64,
    pin_discrete: bool,
) {
    row.copy_from_slice(x_row);

    if r > 0 {
        let mut rng = Pcg64::seed_from_u64(seed ^ (r as u64).wrapping_mul(STREAM_STRIDE));

        // Continuous features: Gaussian perturbation around the anchor. Sampling
        // the unit normal and scaling avoids rebuilding a Normal per draw.
        for &c in cont {
            let sd = sigma[c];
            if sd > 0.0 {
                let z: f64 = StandardNormal.sample(&mut rng);
                row[c] += z * sd;
            }
        }

        // Projection-only mode keeps protocol and discrete columns at the
        // anchor's values, so the whole cloud lives in one protocol group.
        if !pin_discrete {
            if let (Some(pi), Some(dist)) = (s.protocol_index, tables.protocol_index.as_ref()) {
                row[pi] = tables.protocol_values[dist.sample(&mut rng)];
            }
            // Mirrors the Python key derivation, which TRUNCATES rather than rounds.
            let key = match s.protocol_index {
                Some(pi) => row[pi] as i64,
                None => -1,
            };
            if let Some(&g) = tables.lookup.get(&key) {
                for pool in &tables.groups[g] {
                    row[pool.feature] = pool.values[pool.index.sample(&mut rng)];
                }
            }
        }
    }

    // Enforce in the protocol group this row belongs to. Because enforcement is
    // row-independent, enforcing each row against its own protocol is equivalent
    // to NumPy's group-at-a-time pass and skips the extraction and write-back.
    let proto_raw = s.protocol_index.map(|pi| match scaler {
        Some(sc) => row[pi] * sc.data_range[pi] + sc.data_min[pi],
        None => row[pi],
    });

    match scaler {
        Some(sc) => {
            for i in 0..row.len() {
                row[i] = row[i] * sc.data_range[i] + sc.data_min[i];
            }
            enforce_row(row, s, proto_raw, tcp_label, udp_label, icmp_label);
            for i in 0..row.len() {
                row[i] = (row[i] - sc.data_min[i]) / sc.data_range_safe[i];
            }
        }
        None => enforce_row(row, s, proto_raw, tcp_label, udp_label, icmp_label),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn generate(
    x_row: &[f64],
    num_samples: usize,
    sigma: &[f64],
    s: &Schema,
    tables: &SamplingTables,
    scaler: Option<&Scaler>,
    seed: u64,
    tcp_label: f64,
    udp_label: f64,
    icmp_label: f64,
    pin_discrete: bool,
) -> Vec<f64> {
    let d = x_row.len();
    let mut out = vec![0.0f64; num_samples * d];

    // Continuous columns: everything that is neither discrete nor the protocol.
    let mut reserved = vec![false; d];
    for &i in &s.discrete {
        reserved[i] = true;
    }
    if let Some(pi) = s.protocol_index {
        reserved[pi] = true;
    }
    let cont: Vec<usize> = (0..d).filter(|&i| !reserved[i]).collect();

    let run = |(r, row): (usize, &mut [f64])| {
        fill_row(
            row, r, x_row, sigma, &cont, s, tables, scaler, seed, tcp_label, udp_label,
            icmp_label, pin_discrete,
        )
    };

    if num_samples >= PARALLEL_ROW_THRESHOLD {
        out.par_chunks_mut(d)
            .with_min_len(MIN_ROWS_PER_TASK)
            .enumerate()
            .for_each(run);
    } else {
        out.chunks_mut(d).enumerate().for_each(run);
    }

    out
}
